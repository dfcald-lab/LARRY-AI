"""Experiment 092: multi-document three-character count baseline."""

import hashlib
import importlib.util
import json
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = ROOT / "data/processed/standard_ebooks"
REPORT_PATH = DATA_ROOT / "experiment_092_report.json"
COUNT_REPORT_PATH = DATA_ROOT / "count_baseline_report.json"
EXP090_PATH = ROOT / "experiments/090_multi_document_count_baseline/experiment.py"

SPLIT_NAMES = ("train", "validation", "test")
MIN_HISTORY = 2
UNK_ID = 0


def check(name, condition):
    if not condition:
        raise AssertionError(f"FAILED: {name}")
    print(f"[PASS] {name}")


def load_experiment_090():
    spec = importlib.util.spec_from_file_location("experiment_090", EXP090_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load Experiment 090.")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build_training_counts(records, tokenizer, unknown_id):
    """Build suffix-context counts using training records only.

    Context-1 and context-2 counts include every Exp090 training target.
    Context-3 counts require one additional preceding character, but that
    does not remove any target from evaluation; unavailable contexts back off.
    """
    context1_counts = defaultdict(Counter)
    context2_counts = defaultdict(Counter)
    context3_counts = defaultdict(Counter)
    global_counts = Counter()

    total_targets = 0
    total_context3_targets = 0
    total_blocks = 0

    for record in records:
        token_ids = tokenizer.encode(record["text"])
        total_blocks += 1

        if unknown_id in token_ids:
            raise ValueError(
                "Training data unexpectedly contains an unknown character."
            )

        for index in range(MIN_HISTORY, len(token_ids)):
            previous = token_ids[index - 1]
            context2 = (token_ids[index - 2], previous)
            target = token_ids[index]

            context1_counts[previous][target] += 1
            context2_counts[context2][target] += 1
            global_counts[target] += 1
            total_targets += 1

            if index >= 3:
                context3 = (
                    token_ids[index - 3],
                    token_ids[index - 2],
                    previous,
                )
                context3_counts[context3][target] += 1
                total_context3_targets += 1

    if not global_counts:
        raise ValueError("No training transitions were counted.")

    return (
        context1_counts,
        context2_counts,
        context3_counts,
        global_counts,
        total_targets,
        total_context3_targets,
        total_blocks,
    )


def most_common(counter):
    """Match Exp090 tie-breaking: choose the lowest token ID on ties."""
    return max(counter, key=lambda token: (counter[token], -token))


def choose_context3_prediction(
    context3,
    context2,
    previous,
    context3_predictions,
    context2_predictions,
    context1_predictions,
    global_prediction,
    has_context3_history,
):
    """Choose a prediction and identify the context level that supplied it."""
    if has_context3_history and context3 in context3_predictions:
        return context3_predictions[context3], "context3"
    if context2 in context2_predictions:
        return context2_predictions[context2], "context2"
    if previous in context1_predictions:
        return context1_predictions[previous], "context1"
    return global_prediction, "global"


def evaluate(
    records,
    tokenizer,
    context1_predictions,
    context2_predictions,
    context3_predictions,
    global_prediction,
    unknown_id,
):
    """Evaluate on Exp090's two-character usable-window definition."""
    stats = {
        "blocks": 0,
        "characters": 0,
        "candidate_windows": 0,
        "usable_windows": 0,
        "excluded_windows": 0,
        "unknown_context_windows": 0,
        "unknown_target_windows": 0,
        "global_correct": 0,
        "context1_correct": 0,
        "context2_correct": 0,
        "context3_correct": 0,
        "context1_exact_contexts": 0,
        "context1_global_fallbacks": 0,
        "context2_exact_contexts": 0,
        "context2_context1_backoffs": 0,
        "context2_global_fallbacks": 0,
        "context3_exact_contexts": 0,
        "context3_context2_backoffs": 0,
        "context3_context1_backoffs": 0,
        "context3_global_backoffs": 0,
        "context3_missing_history_windows": 0,
        "context3_unseen_history_windows": 0,
    }

    for record in records:
        token_ids = tokenizer.encode(record["text"])
        stats["blocks"] += 1
        stats["characters"] += len(token_ids)
        stats["candidate_windows"] += max(0, len(token_ids) - MIN_HISTORY)

        for index in range(MIN_HISTORY, len(token_ids)):
            previous = token_ids[index - 1]
            context2 = (token_ids[index - 2], previous)
            target = token_ids[index]

            unknown_context = unknown_id in context2
            unknown_target = target == unknown_id
            if unknown_context:
                stats["unknown_context_windows"] += 1
            if unknown_target:
                stats["unknown_target_windows"] += 1
            if unknown_context or unknown_target:
                continue

            stats["usable_windows"] += 1
            stats["global_correct"] += global_prediction == target

            if previous in context1_predictions:
                prediction1 = context1_predictions[previous]
                stats["context1_exact_contexts"] += 1
            else:
                prediction1 = global_prediction
                stats["context1_global_fallbacks"] += 1
            stats["context1_correct"] += prediction1 == target

            if context2 in context2_predictions:
                prediction2 = context2_predictions[context2]
                stats["context2_exact_contexts"] += 1
            elif previous in context1_predictions:
                prediction2 = prediction1
                stats["context2_context1_backoffs"] += 1
            else:
                prediction2 = global_prediction
                stats["context2_global_fallbacks"] += 1
            stats["context2_correct"] += prediction2 == target

            has_context3_history = (
                index >= 3 and unknown_id not in token_ids[index - 3:index]
            )
            if has_context3_history:
                context3 = tuple(token_ids[index - 3:index])
                if context3 not in context3_predictions:
                    stats["context3_unseen_history_windows"] += 1
            else:
                context3 = None
                stats["context3_missing_history_windows"] += 1

            prediction3, source = choose_context3_prediction(
                context3,
                context2,
                previous,
                context3_predictions,
                context2_predictions,
                context1_predictions,
                global_prediction,
                has_context3_history,
            )
            stats["context3_correct"] += prediction3 == target
            if source == "context3":
                stats["context3_exact_contexts"] += 1
            elif source == "context2":
                stats["context3_context2_backoffs"] += 1
            elif source == "context1":
                stats["context3_context1_backoffs"] += 1
            else:
                stats["context3_global_backoffs"] += 1

    stats["excluded_windows"] = (
        stats["candidate_windows"] - stats["usable_windows"]
    )

    route_total = sum(
        stats[field]
        for field in (
            "context3_exact_contexts",
            "context3_context2_backoffs",
            "context3_context1_backoffs",
            "context3_global_backoffs",
        )
    )
    if route_total != stats["usable_windows"]:
        raise ValueError("Context-3 backoff routes do not reconstruct usable windows.")

    for field in (
        "global_correct",
        "context1_correct",
        "context2_correct",
        "context3_correct",
    ):
        if stats[field] > stats["usable_windows"]:
            raise ValueError(f"{field} exceeds the evaluation total.")

    return stats


def accuracy(correct, total):
    return correct / total if total else 0.0


def prediction_maps(context1_counts, context2_counts, context3_counts):
    return (
        {key: most_common(values) for key, values in context1_counts.items()},
        {key: most_common(values) for key, values in context2_counts.items()},
        {key: most_common(values) for key, values in context3_counts.items()},
    )


def run_synthetic_checks():
    """Verify every backoff path independently of the corpus."""
    context3 = (1, 2, 3)
    context2 = (2, 3)
    previous = 3
    p3 = {context3: 9}
    p2 = {context2: 8}
    p1 = {previous: 7}
    global_prediction = 6

    prediction, source = choose_context3_prediction(
        context3, context2, previous, p3, p2, p1,
        global_prediction, True,
    )
    check("Observed three-character context takes priority", prediction == 9 and source == "context3")

    prediction, source = choose_context3_prediction(
        (4, 2, 3), context2, previous, p3, p2, p1,
        global_prediction, True,
    )
    check("Unseen three-character context backs off to two", prediction == 8 and source == "context2")

    prediction, source = choose_context3_prediction(
        (4, 5, 3), (5, 3), previous, p3, {}, p1,
        global_prediction, True,
    )
    check("Unseen two-character context backs off to one", prediction == 7 and source == "context1")

    prediction, source = choose_context3_prediction(
        (4, 5, 6), (5, 6), 6, {}, {}, {},
        global_prediction, True,
    )
    check("Unseen one-character context backs off globally", prediction == 6 and source == "global")

    prediction, source = choose_context3_prediction(
        context3, context2, previous, p3, p2, p1,
        global_prediction, False,
    )
    check("Missing third history backs off to two", prediction == 8 and source == "context2")

    check(
        "Tie-breaking matches Experiment 090",
        most_common(Counter({3: 4, 2: 4})) == 2,
    )


def main():
    print("EXPERIMENT 092 — THREE-CHARACTER COUNT BASELINE")
    print("=" * 72)
    run_synthetic_checks()

    exp090 = load_experiment_090()
    catalog, manifest, assignments, catalog_bytes, manifest_bytes = exp090.load_inputs()
    tokenizer_module = exp090.load_tokenizer_module()

    training_text = "".join(
        record["text"]
        for record in exp090.iter_split_records("train", assignments)
    )
    tokenizer = tokenizer_module.CharacterTokenizer(training_text)
    del training_text

    vocabulary_bytes = json.dumps(
        list(tokenizer.char_to_id),
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    vocabulary_hash = hashlib.sha256(vocabulary_bytes).hexdigest()
    audit = manifest["tokenizer_audit"]
    check(
        "Training vocabulary matches Experiment 089",
        vocabulary_hash == audit["vocabulary_sha256"],
    )

    if not COUNT_REPORT_PATH.is_file():
        raise FileNotFoundError(
            f"Experiment 090 report is missing: {COUNT_REPORT_PATH}"
        )
    count_report_bytes = COUNT_REPORT_PATH.read_bytes()
    count_report = json.loads(count_report_bytes)
    catalog_hash = hashlib.sha256(catalog_bytes).hexdigest()
    manifest_hash = hashlib.sha256(manifest_bytes).hexdigest()
    check("Experiment 090 report schema is recognized", count_report.get("experiment") == "090")
    check("Experiment 090 catalog hash matches", count_report.get("catalog_sha256") == catalog_hash)
    check("Experiment 090 split-manifest hash matches", count_report.get("split_manifest_sha256") == manifest_hash)
    check("Experiment 090 vocabulary hash matches", count_report.get("vocabulary_sha256") == vocabulary_hash)

    print(f"\nDocuments: {len(catalog['documents'])}")
    print(f"Training vocabulary: {tokenizer.vocab_size} IDs including UNK")
    print("\nBuilding context-1, context-2, and context-3 training counts...")

    (
        context1_counts,
        context2_counts,
        context3_counts,
        global_counts,
        training_targets,
        training_context3_targets,
        training_blocks,
    ) = build_training_counts(
        exp090.iter_split_records("train", assignments),
        tokenizer,
        tokenizer_module.UNK_ID,
    )

    expected_training = audit["splits"]["train"]
    check(
        "Training targets match Experiment 089/090",
        training_targets == expected_training["usable_windows"],
    )
    check("Training targets match Experiment 090 report", training_targets == count_report["training"]["targets"])

    context1_predictions, context2_predictions, context3_predictions = prediction_maps(
        context1_counts, context2_counts, context3_counts
    )
    global_prediction = most_common(global_counts)

    print(f"Training blocks: {training_blocks:,}")
    print(f"Training targets scored by Exp090: {training_targets:,}")
    print(f"Training targets with three-character history: {training_context3_targets:,}")
    print(f"Distinct context-1 values: {len(context1_counts):,}")
    print(f"Distinct context-2 values: {len(context2_counts):,}")
    print(f"Distinct context-3 values: {len(context3_counts):,}")

    results = {}
    for split in ("validation", "test"):
        print(f"\nEvaluating {split}...")
        stats = evaluate(
            exp090.iter_split_records(split, assignments),
            tokenizer,
            context1_predictions,
            context2_predictions,
            context3_predictions,
            global_prediction,
            tokenizer_module.UNK_ID,
        )

        expected = audit["splits"][split]
        for field in (
            "candidate_windows",
            "usable_windows",
            "excluded_windows",
            "unknown_context_windows",
            "unknown_target_windows",
        ):
            if stats[field] != expected[field]:
                raise ValueError(f"{split}: {field} differs from Experiment 089.")

        baseline_stats = count_report["results"][split]
        for field in (
            "usable_windows",
            "global_correct",
            "context1_correct",
            "context2_correct",
            "context1_exact_contexts",
            "context1_global_fallbacks",
            "context2_exact_contexts",
            "context2_context1_backoffs",
            "context2_global_fallbacks",
        ):
            if stats[field] != baseline_stats[field]:
                raise ValueError(
                    f"{split}: recreated {field} does not match Experiment 090."
                )
        print(f"[PASS] {split.title()} context-1/context-2 results exactly match Experiment 090")
        results[split] = stats

    report = {
        "schema_version": "1.0",
        "experiment": "092",
        "name": "Three-Character Count Baseline",
        "method": "Maximum-frequency character transition counts with suffix backoff.",
        "context_policy": (
            "Use an observed three-character context when all three history "
            "characters are known. Otherwise back off to the final two "
            "characters, then the final one character, then the global "
            "most-common character. Ties are broken by the lowest token ID."
        ),
        "sequence_unit": "one extracted JSONL text block",
        "evaluation_policy": (
            "Use exactly the same two-character usable-window definition as "
            "Experiment 090. A missing, unknown, or unseen third history "
            "context causes suffix backoff; it does not exclude a usable window."
        ),
        "provenance": {
            "catalog_sha256": catalog_hash,
            "split_manifest_sha256": manifest_hash,
            "vocabulary_sha256": vocabulary_hash,
            "experiment_090_report_sha256": hashlib.sha256(count_report_bytes).hexdigest(),
        },
        "training": {
            "blocks": training_blocks,
            "targets": training_targets,
            "targets_with_three_character_history": training_context3_targets,
            "distinct_context1": len(context1_counts),
            "distinct_context2": len(context2_counts),
            "distinct_context3": len(context3_counts),
            "vocabulary_size_including_unk": tokenizer.vocab_size,
        },
        "global_most_common_token": global_prediction,
        "results": {},
        "per_document_results": {split: {} for split in ("validation", "test")},
        "document_macro_averages": {},
    }

    for split, stats in results.items():
        total = stats["usable_windows"]
        report["results"][split] = {
            **stats,
            "global_accuracy": accuracy(stats["global_correct"], total),
            "context1_accuracy": accuracy(stats["context1_correct"], total),
            "context2_accuracy": accuracy(stats["context2_correct"], total),
            "context3_accuracy": accuracy(stats["context3_correct"], total),
            "context3_improvement_over_context2_percentage_points": (
                accuracy(stats["context3_correct"], total)
                - accuracy(stats["context2_correct"], total)
            ) * 100,
        }

    # Evaluate each book independently and ensure its baseline scores reproduce Exp090.
    for document in catalog["documents"]:
        document_id = document["document_id"]
        for split in ("validation", "test"):
            records = (
                record
                for record in exp090.iter_split_records(split, assignments)
                if record["document_id"] == document_id
            )
            stats = evaluate(
                records,
                tokenizer,
                context1_predictions,
                context2_predictions,
                context3_predictions,
                global_prediction,
                tokenizer_module.UNK_ID,
            )
            total = stats["usable_windows"]
            if total == 0:
                raise ValueError(f"{document_id}: no usable {split} windows.")

            baseline_document = count_report["per_document_results"][split][document_id]
            for field in ("usable_windows", "context1_correct", "context2_correct"):
                if stats[field] != baseline_document[field]:
                    raise ValueError(
                        f"{split}/{document_id}: {field} differs from Experiment 090."
                    )

            report["per_document_results"][split][document_id] = {
                "title": document["title"],
                "author": document["author"],
                "usable_windows": total,
                "context1_correct": stats["context1_correct"],
                "context2_correct": stats["context2_correct"],
                "context3_correct": stats["context3_correct"],
                "context1_accuracy": accuracy(stats["context1_correct"], total),
                "context2_accuracy": accuracy(stats["context2_correct"], total),
                "context3_accuracy": accuracy(stats["context3_correct"], total),
                "context3_improvement_over_context2_percentage_points": (
                    accuracy(stats["context3_correct"], total)
                    - accuracy(stats["context2_correct"], total)
                ) * 100,
                "context3_exact_contexts": stats["context3_exact_contexts"],
                "context3_context2_backoffs": stats["context3_context2_backoffs"],
                "context3_context1_backoffs": stats["context3_context1_backoffs"],
                "context3_global_backoffs": stats["context3_global_backoffs"],
                "context3_missing_history_windows": stats["context3_missing_history_windows"],
                "context3_unseen_history_windows": stats["context3_unseen_history_windows"],
            }

    for split in ("validation", "test"):
        per_book = report["per_document_results"][split]
        aggregate = report["results"][split]
        for field in (
            "usable_windows",
            "context1_correct",
            "context2_correct",
            "context3_correct",
        ):
            total_from_books = sum(item[field] for item in per_book.values())
            if total_from_books != aggregate[field]:
                raise ValueError(
                    f"{split}: per-document {field} does not reconstruct aggregate."
                )

        report["document_macro_averages"][split] = {
            "document_count": len(per_book),
            "context1_accuracy": sum(item["context1_accuracy"] for item in per_book.values()) / len(per_book),
            "context2_accuracy": sum(item["context2_accuracy"] for item in per_book.values()) / len(per_book),
            "context3_accuracy": sum(item["context3_accuracy"] for item in per_book.values()) / len(per_book),
            "context3_improvement_over_context2_percentage_points": sum(
                item["context3_improvement_over_context2_percentage_points"]
                for item in per_book.values()
            ) / len(per_book),
        }

    DATA_ROOT.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    print("\n===== RESULTS =====")
    for split, stats in report["results"].items():
        print(f"\n{split.upper()}: {stats['usable_windows']:,} usable windows")
        print(f"Global:   {stats['global_accuracy']:.3%}")
        print(f"Context-1:{stats['context1_accuracy']:.3%}")
        print(f"Context-2:{stats['context2_accuracy']:.3%}")
        print(
            f"Context-3:{stats['context3_accuracy']:.3%} "
            f"({stats['context3_improvement_over_context2_percentage_points']:+.2f} pp vs context-2)"
        )
        print(
            "Context-3 routes: "
            f"exact={stats['context3_exact_contexts']:,}, "
            f"context-2={stats['context3_context2_backoffs']:,}, "
            f"context-1={stats['context3_context1_backoffs']:,}, "
            f"global={stats['context3_global_backoffs']:,}"
        )
        print(
            "Context-3 history availability: "
            f"missing/unknown={stats['context3_missing_history_windows']:,}, "
            f"known but unseen={stats['context3_unseen_history_windows']:,}"
        )

    print("\n===== PER-DOCUMENT TEST RESULTS =====")
    for document_id, item in report["per_document_results"]["test"].items():
        print(
            f"{item['title']}: context-2={item['context2_accuracy']:.2%}, "
            f"context-3={item['context3_accuracy']:.2%}, "
            f"difference={item['context3_improvement_over_context2_percentage_points']:+.2f} pp"
        )

    print("\n===== UNWEIGHTED DOCUMENT AVERAGES =====")
    for split, item in report["document_macro_averages"].items():
        print(
            f"{split}: context-2={item['context2_accuracy']:.2%}, "
            f"context-3={item['context3_accuracy']:.2%}, "
            f"difference={item['context3_improvement_over_context2_percentage_points']:+.2f} pp"
        )

    print("\n[PASS] Training counts use training sections only.")
    print("[PASS] Evaluation uses validation and test sections only.")
    print("[PASS] Usable evaluation windows match Experiment 089/090.")
    print("[PASS] Recreated context-1/context-2 results match Experiment 090 exactly.")
    print("[PASS] Per-document results reconstruct aggregate counts.")
    print("[PASS] Text blocks are evaluated independently.")
    print("[PASS] Results are tied to catalog, manifest, vocabulary, and Exp090 report hashes.")
    print(f"\nReport saved locally: {REPORT_PATH}")


if __name__ == "__main__":
    main()
