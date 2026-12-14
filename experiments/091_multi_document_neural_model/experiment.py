"""Experiment 091: shared-embedding neural model on the multi-document corpus."""

import hashlib
import importlib.util
import json
import math
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

from src.embedding import EmbeddingTable
from src.layer import Layer
from src.network import Network
from src.neuron import Neuron

ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = ROOT / "data/processed/standard_ebooks"
COUNT_REPORT_PATH = DATA_ROOT / "count_baseline_report.json"
WEIGHTS_PATH = DATA_ROOT / "experiment_091_model_weights.json"
REPORT_PATH = DATA_ROOT / "experiment_091_report.json"
EXP090_PATH = ROOT / "experiments/090_multi_document_count_baseline/experiment.py"

HIDDEN_SIZE = 24
EMBEDDING_DIM = 24
EPOCHS = 100
VALIDATION_INTERVAL = 5
LEARNING_RATE = 0.5
EMBEDDING_SEED = 9101
NETWORK_SEED = 9102
MIN_HISTORY = 2
UNK_ID = 0


def load_experiment_090():
    spec = importlib.util.spec_from_file_location("experiment_090", EXP090_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load Experiment 090.")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def check(name, condition):
    if not condition:
        raise AssertionError(f"FAILED: {name}")
    print(f"[PASS] {name}")


def softmax(logits):
    """Normalize only over known IDs 1..V-1; reserved UNK ID 0 gets zero."""
    if len(logits) < 2:
        raise ValueError("Softmax requires at least one known output.")
    known = logits[1:]
    maximum = max(known)
    exponentials = [math.exp(value - maximum) for value in known]
    denominator = sum(exponentials)
    if not math.isfinite(denominator) or denominator <= 0:
        raise FloatingPointError("Invalid softmax normalization.")
    return [0.0] + [value / denominator for value in exponentials]


def build_network(input_size, vocabulary_size, seed):
    rng = random.Random(seed)
    hidden_limit = math.sqrt(6.0 / input_size)
    hidden = [
        Neuron(
            [rng.uniform(-hidden_limit, hidden_limit) for _ in range(input_size)],
            0.0,
            activation="relu",
        )
        for _ in range(HIDDEN_SIZE)
    ]
    output_limit = math.sqrt(6.0 / (HIDDEN_SIZE + vocabulary_size))
    output = [
        Neuron(
            [rng.uniform(-output_limit, output_limit) for _ in range(HIDDEN_SIZE)],
            0.0,
            activation="linear",
        )
        for _ in range(vocabulary_size)
    ]
    return Network(layers=[Layer(neurons=hidden), Layer(neurons=output)])


def embedded_inputs(embedding, context):
    if len(context) != 2:
        raise ValueError("Expected a two-character context.")
    return embedding.forward(context[0]) + embedding.forward(context[1])


def parameter_counts(network, embedding):
    network_count = sum(
        len(neuron.weights) + 1
        for layer in network.layers
        for neuron in layer.neurons
    )
    stored = network_count + embedding.vocabulary_size * embedding.embedding_dim
    inactive_unk = embedding.embedding_dim + HIDDEN_SIZE + 1
    return {
        "stored": stored,
        "inactive_unk": inactive_unk,
        "effective": stored - inactive_unk,
    }


def finite_parameters(network, embedding):
    return (
        all(
            math.isfinite(value)
            for layer in network.layers
            for neuron in layer.neurons
            for value in [*neuron.weights, neuron.bias]
        )
        and embedding.parameters_are_finite()
    )


def snapshot(network, embedding):
    return {
        "network": [
            [
                {"weights": list(n.weights), "bias": n.bias}
                for n in layer.neurons
            ]
            for layer in network.layers
        ],
        "embeddings": [list(vector) for vector in embedding.vectors],
    }


def restore(network, embedding, saved):
    if len(saved["network"]) != len(network.layers):
        raise ValueError("Saved network structure does not match.")
    for layer, saved_layer in zip(network.layers, saved["network"]):
        if len(saved_layer) != len(layer.neurons):
            raise ValueError("Saved neuron count does not match.")
        for neuron, values in zip(layer.neurons, saved_layer):
            if len(values["weights"]) != len(neuron.weights):
                raise ValueError("Saved neuron dimensions do not match.")
            neuron.weights = list(values["weights"])
            neuron.bias = values["bias"]
    if len(saved["embeddings"]) != embedding.vocabulary_size:
        raise ValueError("Saved embedding vocabulary does not match.")
    if any(len(v) != embedding.embedding_dim for v in saved["embeddings"]):
        raise ValueError("Saved embedding dimensions do not match.")
    embedding.vectors = [list(v) for v in saved["embeddings"]]


def full_batch_gradient(network, embedding, counts_by_context, total_targets):
    """Compute exact mean cross-entropy gradients from context-frequency counts."""
    if total_targets <= 0:
        raise ValueError("Training target count must be positive.")
    weight_sums = [
        [[0.0] * len(n.weights) for n in layer.neurons]
        for layer in network.layers
    ]
    bias_sums = [[0.0] * len(layer.neurons) for layer in network.layers]
    embedding.zero_gradients()
    total_loss = 0.0

    for context, target_counts in sorted(counts_by_context.items()):
        context_total = sum(target_counts.values())
        probabilities = softmax(network.forward(embedded_inputs(embedding, context)))
        for target, count in target_counts.items():
            if target == UNK_ID:
                raise ValueError("UNK cannot be a training target.")
            total_loss -= count / total_targets * math.log(
                max(probabilities[target], 1e-15)
            )

        output_gradients = [
            (
                probabilities[token] * context_total
                - target_counts.get(token, 0)
            ) / total_targets
            for token in range(len(probabilities))
        ]
        input_gradients = network.backward(output_gradients)
        width = embedding.embedding_dim
        if len(input_gradients) != 2 * width:
            raise RuntimeError("Unexpected network input-gradient dimensions.")
        embedding.backward(context[0], input_gradients[:width])
        embedding.backward(context[1], input_gradients[width:])

        # Neuron.backward replaces gradients, so sum each context's contribution.
        for layer_index, layer in enumerate(network.layers):
            for neuron_index, neuron in enumerate(layer.neurons):
                for weight_index, value in enumerate(neuron.weight_gradients):
                    weight_sums[layer_index][neuron_index][weight_index] += value
                bias_sums[layer_index][neuron_index] += neuron.bias_gradient

    for layer_index, layer in enumerate(network.layers):
        for neuron_index, neuron in enumerate(layer.neurons):
            neuron.weight_gradients = weight_sums[layer_index][neuron_index]
            neuron.bias_gradient = bias_sums[layer_index][neuron_index]
    return total_loss


def evaluate_counts(network, embedding, counts_by_context):
    loss_sum = 0.0
    correct = 0
    total = 0
    for context, targets in sorted(counts_by_context.items()):
        probabilities = softmax(network.forward(embedded_inputs(embedding, context)))
        prediction = max(
            range(1, len(probabilities)),
            key=lambda token: (probabilities[token], -token),
        )
        correct += targets.get(prediction, 0)
        for target, count in targets.items():
            if target == UNK_ID:
                raise ValueError("UNK cannot be an evaluation target.")
            loss_sum -= count * math.log(max(probabilities[target], 1e-15))
        total += sum(targets.values())
    if total <= 0:
        raise ValueError("No usable evaluation windows.")
    return {
        "correct": correct,
        "total": total,
        "accuracy": correct / total,
        "cross_entropy": loss_sum / total,
        "loss_sum": loss_sum,
        "distinct_contexts": len(counts_by_context),
    }


def build_evaluation_counts(records, tokenizer):
    documents = {}
    for record in records:
        document_id = record["document_id"]
        item = documents.setdefault(
            document_id,
            {
                "counts": defaultdict(Counter),
                "stats": {
                    "blocks": 0,
                    "characters": 0,
                    "candidate_windows": 0,
                    "usable_windows": 0,
                    "excluded_windows": 0,
                    "unknown_context_windows": 0,
                    "unknown_target_windows": 0,
                },
            },
        )
        token_ids = tokenizer.encode(record["text"])
        stats = item["stats"]
        stats["blocks"] += 1
        stats["characters"] += len(token_ids)
        stats["candidate_windows"] += max(0, len(token_ids) - MIN_HISTORY)
        for index in range(MIN_HISTORY, len(token_ids)):
            context = (token_ids[index - 2], token_ids[index - 1])
            target = token_ids[index]
            unknown_context = UNK_ID in context
            unknown_target = target == UNK_ID
            stats["unknown_context_windows"] += int(unknown_context)
            stats["unknown_target_windows"] += int(unknown_target)
            if unknown_context or unknown_target:
                continue
            item["counts"][context][target] += 1
            stats["usable_windows"] += 1

    for item in documents.values():
        stats = item["stats"]
        stats["excluded_windows"] = stats["candidate_windows"] - stats["usable_windows"]
        counted = sum(sum(row.values()) for row in item["counts"].values())
        if counted != stats["usable_windows"]:
            raise ValueError("Evaluation counts do not match usable windows.")
    return documents


def validate_window_counts(documents, expected, split):
    fields = (
        "candidate_windows",
        "usable_windows",
        "excluded_windows",
        "unknown_context_windows",
        "unknown_target_windows",
    )
    actual = {
        field: sum(item["stats"][field] for item in documents.values())
        for field in fields
    }
    blocks = sum(item["stats"]["blocks"] for item in documents.values())
    characters = sum(item["stats"]["characters"] for item in documents.values())
    if blocks != expected["block_count"]:
        raise ValueError(f"{split}: block count differs from Experiment 089.")
    if characters != expected["character_count"]:
        raise ValueError(f"{split}: character count differs from Experiment 089.")
    for field in fields:
        if actual[field] != expected[field]:
            raise ValueError(f"{split}: {field} differs from Experiment 089.")
    return actual


def evaluate_split(network, embedding, documents, metadata):
    per_document = {}
    total_correct = 0
    total_targets = 0
    total_loss = 0.0
    accuracies = []
    losses = []
    for document_id in sorted(documents):
        item = documents[document_id]
        metrics = evaluate_counts(network, embedding, item["counts"])
        stats = item["stats"]
        if metrics["total"] != stats["usable_windows"]:
            raise ValueError(f"{document_id}: evaluation window mismatch.")
        per_document[document_id] = {
            "title": metadata[document_id]["title"],
            "author": metadata[document_id]["author"],
            "blocks": stats["blocks"],
            "candidate_windows": stats["candidate_windows"],
            "usable_windows": stats["usable_windows"],
            "excluded_windows": stats["excluded_windows"],
            "unknown_context_windows": stats["unknown_context_windows"],
            "unknown_target_windows": stats["unknown_target_windows"],
            "distinct_contexts": metrics["distinct_contexts"],
            "correct": metrics["correct"],
            "accuracy": metrics["accuracy"],
            "cross_entropy": metrics["cross_entropy"],
        }
        total_correct += metrics["correct"]
        total_targets += metrics["total"]
        total_loss += metrics["loss_sum"]
        accuracies.append(metrics["accuracy"])
        losses.append(metrics["cross_entropy"])
    if not per_document or not total_targets:
        raise ValueError("Evaluation split is empty.")
    return {
        "aggregate": {
            "document_count": len(per_document),
            "usable_windows": total_targets,
            "correct": total_correct,
            "accuracy": total_correct / total_targets,
            "cross_entropy": total_loss / total_targets,
        },
        "document_macro_average": {
            "document_count": len(per_document),
            "accuracy": sum(accuracies) / len(accuracies),
            "cross_entropy": sum(losses) / len(losses),
        },
        "per_document": per_document,
    }


def save_weights(network, embedding, tokenizer, metadata):
    payload = {
        "schema_version": "1.0",
        "experiment": "091",
        "metadata": metadata,
        "output_policy": {
            "unknown_token_id": UNK_ID,
            "unknown_token_masked_before_softmax": True,
            "known_output_id_min": 1,
            "known_output_id_max": tokenizer.vocab_size - 1,
        },
        "vocabulary": [
            {"token_id": token, "character": tokenizer.id_to_char[token]}
            for token in range(tokenizer.vocab_size)
        ],
        "embedding": {
            "vocabulary_size": embedding.vocabulary_size,
            "dimension": embedding.embedding_dim,
            "vectors": embedding.vectors,
        },
        "network": [
            {
                "activation": layer.neurons[0].activation,
                "neurons": [
                    {"weights": neuron.weights, "bias": neuron.bias}
                    for neuron in layer.neurons
                ],
            }
            for layer in network.layers
        ],
    }
    serialized = (
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    ).encode("utf-8")
    WEIGHTS_PATH.write_bytes(serialized)
    return sha256_bytes(serialized)


def main():
    print("EXPERIMENT 091 — MULTI-DOCUMENT NEURAL CHARACTER MODEL")
    print("=" * 72)

    # Guard the output policy, including invariance to an extreme UNK logit.
    masked = softmax([1_000_000.0, 0.0, 0.0, 1.0])
    check("UNK probability is zero", masked[0] == 0.0)
    check("Known probabilities sum to one", math.isclose(sum(masked), 1.0, abs_tol=1e-12))
    check(
        "UNK logit does not affect known-token normalization",
        math.isclose(masked[1], 1.0 / (2.0 + math.e), abs_tol=1e-12),
    )

    exp090 = load_experiment_090()
    catalog, manifest, assignments, catalog_bytes, manifest_bytes = exp090.load_inputs()
    catalog_hash = sha256_bytes(catalog_bytes)
    manifest_hash = sha256_bytes(manifest_bytes)
    if not COUNT_REPORT_PATH.is_file():
        raise FileNotFoundError(f"Experiment 090 report is missing: {COUNT_REPORT_PATH}")
    count_report_bytes = COUNT_REPORT_PATH.read_bytes()
    count_report = json.loads(count_report_bytes)
    if count_report.get("catalog_sha256") != catalog_hash:
        raise ValueError("Experiment 090 report uses a different catalog.")
    if count_report.get("split_manifest_sha256") != manifest_hash:
        raise ValueError("Experiment 090 report uses a different split manifest.")

    tokenizer_module = exp090.load_tokenizer_module()
    training_text = "".join(
        record["text"] for record in exp090.iter_split_records("train", assignments)
    )
    tokenizer = tokenizer_module.CharacterTokenizer(training_text)
    del training_text
    vocabulary_bytes = json.dumps(
        list(tokenizer.char_to_id), ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")
    vocabulary_hash = sha256_bytes(vocabulary_bytes)
    audit = manifest["tokenizer_audit"]
    check("Training vocabulary matches Experiment 089", vocabulary_hash == audit["vocabulary_sha256"])
    check("Vocabulary matches Experiment 090", vocabulary_hash == count_report["vocabulary_sha256"])
    check(
        "Vocabulary size and UNK ID match the manifest",
        tokenizer.vocab_size == audit["vocabulary_size_including_unk"]
        and tokenizer_module.UNK_ID == UNK_ID,
    )

    (
        context1_counts,
        context2_counts,
        global_counts,
        training_targets,
        training_blocks,
    ) = exp090.build_training_counts(
        exp090.iter_split_records("train", assignments), tokenizer, UNK_ID
    )
    expected_training = audit["splits"]["train"]
    if training_targets != expected_training["usable_windows"]:
        raise ValueError("Training targets differ from Experiment 089.")
    if training_targets != count_report["training"]["targets"]:
        raise ValueError("Training targets differ from Experiment 090.")
    if len(context1_counts) != count_report["training"]["distinct_context1"]:
        raise ValueError("Distinct context-1 count differs from Experiment 090.")
    if len(context2_counts) != count_report["training"]["distinct_context2"]:
        raise ValueError("Distinct context-2 count differs from Experiment 090.")
    if UNK_ID in global_counts:
        raise ValueError("UNK unexpectedly occurs as a training target.")

    evaluation_documents = {}
    for split in ("validation", "test"):
        documents = build_evaluation_counts(
            exp090.iter_split_records(split, assignments), tokenizer
        )
        validate_window_counts(documents, audit["splits"][split], split)
        if len(documents) != len(catalog["documents"]):
            raise ValueError(f"{split}: not every source document is represented.")
        evaluation_documents[split] = documents

    document_metadata = {
        row["document_id"]: {"title": row["title"], "author": row["author"]}
        for row in catalog["documents"]
    }
    embedding = EmbeddingTable(tokenizer.vocab_size, EMBEDDING_DIM, seed=EMBEDDING_SEED)
    network = build_network(EMBEDDING_DIM * 2, tokenizer.vocab_size, NETWORK_SEED)
    counts = parameter_counts(network, embedding)
    check(
        "Stored/effective parameter counts are correct",
        counts == {"stored": 13818, "inactive_unk": 49, "effective": 13769},
    )

    initial_training = evaluate_counts(network, embedding, context2_counts)
    initial_validation = evaluate_split(
        network, embedding, evaluation_documents["validation"], document_metadata
    )
    best_validation_loss = initial_validation["aggregate"]["cross_entropy"]
    best_epoch = 0
    best_snapshot = snapshot(network, embedding)
    training_history = []
    validation_history = [{
        "epoch": 0,
        "aggregate_accuracy": initial_validation["aggregate"]["accuracy"],
        "aggregate_cross_entropy": best_validation_loss,
        "document_macro_accuracy": initial_validation["document_macro_average"]["accuracy"],
        "selected_as_best": True,
    }]

    print(f"Training blocks: {training_blocks:,}")
    print(f"Training targets: {training_targets:,}")
    print(f"Distinct context-2 pairs: {len(context2_counts):,}")
    print(f"Stored parameters: {counts['stored']:,}")
    print(f"Inactive UNK parameters: {counts['inactive_unk']:,}")
    print(f"Effective parameters: {counts['effective']:,}")

    optimizer_seconds_total = 0.0
    training_eval_seconds_total = 0.0
    validation_seconds_total = 0.0
    loop_started = time.perf_counter()
    for epoch in range(1, EPOCHS + 1):
        started = time.perf_counter()
        loss_before_update = full_batch_gradient(
            network, embedding, context2_counts, training_targets
        )
        network.update(LEARNING_RATE)
        embedding.update(LEARNING_RATE)
        optimizer_seconds = time.perf_counter() - started
        optimizer_seconds_total += optimizer_seconds
        training_history.append({
            "epoch": epoch,
            "cross_entropy_before_update": loss_before_update,
            "optimizer_seconds": optimizer_seconds,
        })
        if not finite_parameters(network, embedding):
            raise FloatingPointError(f"Non-finite model parameter after epoch {epoch}.")

        if epoch == 1 or epoch % VALIDATION_INTERVAL == 0 or epoch == EPOCHS:
            started = time.perf_counter()
            train_metrics = evaluate_counts(network, embedding, context2_counts)
            training_eval_seconds = time.perf_counter() - started
            training_eval_seconds_total += training_eval_seconds

            started = time.perf_counter()
            validation = evaluate_split(
                network, embedding, evaluation_documents["validation"], document_metadata
            )
            validation_seconds = time.perf_counter() - started
            validation_seconds_total += validation_seconds

            validation_loss = validation["aggregate"]["cross_entropy"]
            improved = validation_loss < best_validation_loss
            if improved:
                for previous in validation_history:
                    previous["selected_as_best"] = False
            validation_history.append({
                "epoch": epoch,
                "aggregate_accuracy": validation["aggregate"]["accuracy"],
                "aggregate_cross_entropy": validation_loss,
                "document_macro_accuracy": validation["document_macro_average"]["accuracy"],
                "training_accuracy": train_metrics["accuracy"],
                "training_cross_entropy": train_metrics["cross_entropy"],
                "selected_as_best": improved,
                "optimizer_seconds": optimizer_seconds,
                "training_evaluation_seconds": training_evaluation_seconds,
                "validation_seconds": validation_seconds,
            })
            if improved:
                best_validation_loss = validation_loss
                best_epoch = epoch
                best_snapshot = snapshot(network, embedding)

            print(
                f"epoch={epoch:03d}/{EPOCHS} "
                f"train_loss={train_metrics['cross_entropy']:.5f} "
                f"train_acc={train_metrics['accuracy']:.3%} "
                f"val_loss={validation_loss:.5f} "
                f"val_acc={validation['aggregate']['accuracy']:.3%} "
                f"val_macro={validation['document_macro_average']['accuracy']:.3%} "
                f"optimizer={optimizer_seconds:.2f}s "
                f"train_eval={training_evaluation_seconds:.2f}s "
                f"val_eval={validation_seconds:.2f}s "
                f"best_epoch={best_epoch:03d}",
                flush=True,
            )

    training_loop_seconds = time.perf_counter() - loop_started
    restore(network, embedding, best_snapshot)
    check("Restored model parameters are finite", finite_parameters(network, embedding))
    final_training = evaluate_counts(network, embedding, context2_counts)
    final_validation = evaluate_split(
        network, embedding, evaluation_documents["validation"], document_metadata
    )
    if not math.isclose(
        final_validation["aggregate"]["cross_entropy"],
        best_validation_loss,
        rel_tol=1e-10,
        abs_tol=1e-10,
    ):
        raise ValueError("Restored checkpoint does not reproduce best validation loss.")

    # Test is evaluated only after validation checkpoint selection is complete.
    print("Evaluating selected checkpoint on the test split...")
    test_metrics = evaluate_split(
        network, embedding, evaluation_documents["test"], document_metadata
    )

    baseline_results = count_report["results"]
    baseline_macros = count_report["document_macro_averages"]
    comparisons = {}
    for split, model_metrics in (
        ("validation", final_validation),
        ("test", test_metrics),
    ):
        baseline_accuracy = baseline_results[split]["context2_accuracy"]
        baseline_macro = baseline_macros[split]["context2_accuracy"]
        comparisons[split] = {
            "count_context2_aggregate_accuracy": baseline_accuracy,
            "neural_aggregate_accuracy": model_metrics["aggregate"]["accuracy"],
            "aggregate_difference_percentage_points": (
                model_metrics["aggregate"]["accuracy"] - baseline_accuracy
            ) * 100.0,
            "count_context2_document_macro_accuracy": baseline_macro,
            "neural_document_macro_accuracy": model_metrics["document_macro_average"]["accuracy"],
            "document_macro_difference_percentage_points": (
                model_metrics["document_macro_average"]["accuracy"] - baseline_macro
            ) * 100.0,
        }

    for document_id, result in test_metrics["per_document"].items():
        baseline_document = count_report["per_document_results"]["test"][document_id]
        result["count_context2_accuracy"] = baseline_document["context2_accuracy"]
        result["difference_from_count_context2_percentage_points"] = (
            result["accuracy"] - baseline_document["context2_accuracy"]
        ) * 100.0

    check(
        "Per-document test windows reconstruct aggregate",
        sum(row["usable_windows"] for row in test_metrics["per_document"].values())
        == test_metrics["aggregate"]["usable_windows"],
    )
    check(
        "Per-document correct predictions reconstruct aggregate",
        sum(row["correct"] for row in test_metrics["per_document"].values())
        == test_metrics["aggregate"]["correct"],
    )
    check(
        "Test evaluation covers every Experiment 089 usable window",
        test_metrics["aggregate"]["usable_windows"] == audit["splits"]["test"]["usable_windows"],
    )

    model_metadata = {
        "catalog_sha256": catalog_hash,
        "split_manifest_sha256": manifest_hash,
        "experiment_090_report_sha256": sha256_bytes(count_report_bytes),
        "vocabulary_sha256": vocabulary_hash,
        "embedding_seed": EMBEDDING_SEED,
        "network_seed": NETWORK_SEED,
        "best_validation_epoch": best_epoch,
        "hidden_size": HIDDEN_SIZE,
        "embedding_dim": EMBEDDING_DIM,
        "learning_rate": LEARNING_RATE,
        "epochs_configured": EPOCHS,
        "stored_parameter_count": counts["stored"],
        "inactive_unk_parameter_count": counts["inactive_unk"],
        "effective_parameter_count": counts["effective"],
        "unk_id": UNK_ID,
        "unk_masked_before_softmax": True,
    }
    weights_hash = save_weights(network, embedding, tokenizer, model_metadata)
    report = {
        "schema_version": "1.0",
        "experiment": "091",
        "name": "Multi-Document Neural Character Model",
        "method": "Shared character embeddings, a 24-neuron ReLU layer, and masked-softmax prediction.",
        "objective": "Exact full-batch mean cross-entropy over training windows, aggregated by two-character context.",
        "sequence_unit": "one extracted JSONL text block",
        "boundary_policy": "Context windows never cross text-block boundaries.",
        "class_policy": "Keep tokenizer IDs 0..257; mask UNK ID 0 before softmax normalization; normalize only over known IDs 1..257.",
        "provenance": {
            "catalog_sha256": catalog_hash,
            "split_manifest_sha256": manifest_hash,
            "vocabulary_sha256": vocabulary_hash,
            "experiment_090_report_sha256": sha256_bytes(count_report_bytes),
        },
        "training": {
            "documents": len(catalog["documents"]),
            "blocks": training_blocks,
            "targets": training_targets,
            "distinct_context1": len(context1_counts),
            "distinct_context2": len(context2_counts),
            "vocabulary_size_including_unk": tokenizer.vocab_size,
            "known_character_count": tokenizer.vocab_size - 1,
            "hidden_size": HIDDEN_SIZE,
            "embedding_dim": EMBEDDING_DIM,
            "stored_parameters": counts["stored"],
            "inactive_unk_parameters": counts["inactive_unk"],
            "effective_parameters": counts["effective"],
            "embedding_seed": EMBEDDING_SEED,
            "network_seed": NETWORK_SEED,
            "learning_rate": LEARNING_RATE,
            "epochs_run": EPOCHS,
            "validation_interval": VALIDATION_INTERVAL,
            "best_validation_epoch": best_epoch,
            "initial_training_cross_entropy": initial_training["cross_entropy"],
            "selected_training_cross_entropy": final_training["cross_entropy"],
            "selected_training_accuracy": final_training["accuracy"],
            "optimizer_seconds": optimizer_seconds_total,
            "training_evaluation_seconds": training_eval_seconds_total,
            "validation_evaluation_seconds": validation_seconds_total,
            "training_loop_wall_seconds": training_loop_seconds,
            "mean_optimizer_epoch_seconds": optimizer_seconds_total / EPOCHS,
        },
        "validation": final_validation,
        "test": test_metrics,
        "comparison_with_count_baseline": comparisons,
        "training_history": training_history,
        "validation_history": validation_history,
        "model_weights": {
            "path": str(WEIGHTS_PATH.relative_to(ROOT)),
            "sha256": weights_hash,
        },
        "limitations": [
            "One deterministic initialization; no multi-seed result.",
            "Next-character prediction does not establish semantic understanding or reasoning.",
            "Validation and test sections come from books also represented in training; unseen-book generalization is untested.",
            "The model uses a fixed two-character context and a small feed-forward architecture.",
        ],
    }
    DATA_ROOT.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    print(f"Selected checkpoint: epoch {best_epoch}")
    for label, metrics in (("VALIDATION", final_validation), ("TEST", test_metrics)):
        baseline = comparisons[label.lower()]
        print(
            f"{label}: neural={metrics['aggregate']['accuracy']:.3%}, "
            f"count-context2={baseline['count_context2_aggregate_accuracy']:.3%}, "
            f"difference={baseline['aggregate_difference_percentage_points']:+.2f} pp"
        )
        print(
            f"  document macro: neural={metrics['document_macro_average']['accuracy']:.3%}, "
            f"count-context2={baseline['count_context2_document_macro_accuracy']:.3%}"
        )
    print(f"Weights saved locally: {WEIGHTS_PATH}")
    print(f"Report saved locally: {REPORT_PATH}")


if __name__ == "__main__":
    main()
