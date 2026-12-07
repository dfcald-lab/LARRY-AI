"""Experiment 090: multi-document count-based language-model baseline."""

import hashlib
import importlib.util
import json
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = ROOT / "data/processed/standard_ebooks"
DOCUMENTS_ROOT = DATA_ROOT / "documents"
CATALOG_PATH = DATA_ROOT / "catalog.json"
MANIFEST_PATH = DATA_ROOT / "section_split_manifest.json"
REPORT_PATH = DATA_ROOT / "count_baseline_report.json"

TOKENIZER_PATH = (
    ROOT / "experiments/078_character_tokenization/experiment.py"
)

SPLIT_NAMES = ("train", "validation", "test")
MIN_HISTORY = 2


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def load_tokenizer_module():
    spec = importlib.util.spec_from_file_location(
        "experiment_078_tokenizer", TOKENIZER_PATH
    )
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load Experiment 078 tokenizer.")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_inputs():
    catalog_bytes = CATALOG_PATH.read_bytes()
    manifest_bytes = MANIFEST_PATH.read_bytes()

    catalog = json.loads(catalog_bytes)
    manifest = json.loads(manifest_bytes)

    if catalog.get("schema_version") != "1.1":
        raise ValueError("Unexpected corpus catalog schema.")

    if manifest.get("schema_version") != "1.1":
        raise ValueError("Unexpected split manifest schema.")

    if sha256_bytes(catalog_bytes) != manifest["catalog_sha256"]:
        raise ValueError("Split manifest does not match the current catalog.")

    assignments = {}
    for document in manifest["documents"]:
        for section in document["sections"]:
            key = (document["document_id"], section["section_number"])
            if key in assignments:
                raise ValueError(f"Duplicate split assignment: {key}")
            assignments[key] = section["split"]

    return catalog, manifest, assignments, catalog_bytes, manifest_bytes


def iter_split_records(split, assignments):
    """Yield records without joining separate text blocks."""

    for path in sorted(DOCUMENTS_ROOT.glob("*.jsonl")):
        with path.open(encoding="utf-8") as source:
            for line_number, line in enumerate(source, start=1):
                if not line.strip():
                    continue

                record = json.loads(line)
                key = (
                    record["document_id"],
                    record["section_number"],
                )

                if key not in assignments:
                    raise ValueError(
                        f"Missing section assignment: {key}"
                    )

                if assignments[key] == split:
                    if record["document_id"] != path.stem:
                        raise ValueError(
                            f"Document ID mismatch in {path}, line {line_number}"
                        )
                    yield record


def most_common(counter):
    """Choose the most frequent token, breaking ties by lowest token ID."""

    return max(counter, key=lambda token: (counter[token], -token))


def build_training_counts(records, tokenizer, unknown_id):
    context1_counts = defaultdict(Counter)
    context2_counts = defaultdict(Counter)
    global_counts = Counter()

    total_targets = 0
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

    if not global_counts:
        raise ValueError("No training transitions were counted.")

    return (
        context1_counts,
        context2_counts,
        global_counts,
        total_targets,
        total_blocks,
    )


def evaluate(records, tokenizer, context1_counts,
             context2_counts, global_counts, unknown_id):
    global_prediction = most_common(global_counts)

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
        "context1_exact_contexts": 0,
        "context1_global_fallbacks": 0,
        "context2_exact_contexts": 0,
        "context2_context1_backoffs": 0,
        "context2_global_fallbacks": 0,
    }

    for record in records:
        token_ids = tokenizer.encode(record["text"])
        stats["blocks"] += 1
        stats["characters"] += len(token_ids)

        stats["candidate_windows"] += max(
            0, len(token_ids) - MIN_HISTORY
        )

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

            counts1 = context1_counts.get(previous)
            if counts1:
                prediction1 = most_common(counts1)
                stats["context1_exact_contexts"] += 1
            else:
                prediction1 = global_prediction
                stats["context1_global_fallbacks"] += 1

            stats["context1_correct"] += prediction1 == target

            counts2 = context2_counts.get(context2)
            if counts2:
                prediction2 = most_common(counts2)
                stats["context2_exact_contexts"] += 1
            elif counts1:
                prediction2 = most_common(counts1)
                stats["context2_context1_backoffs"] += 1
            else:
                prediction2 = global_prediction
                stats["context2_global_fallbacks"] += 1

            stats["context2_correct"] += prediction2 == target

    stats["excluded_windows"] = (
        stats["candidate_windows"] - stats["usable_windows"]
    )

    if (
        stats["global_correct"] > stats["usable_windows"]
        or stats["context1_correct"] > stats["usable_windows"]
        or stats["context2_correct"] > stats["usable_windows"]
    ):
        raise ValueError("Prediction count exceeds evaluation total.")

    return stats


def accuracy(correct, total):
    return correct / total if total else 0.0


def main():
    print("EXPERIMENT 090 — MULTI-DOCUMENT COUNT BASELINE")
    print("=" * 72)

    catalog, manifest, assignments, catalog_bytes, manifest_bytes = (
        load_inputs()
    )

    tokenizer_module = load_tokenizer_module()

    training_text = "".join(
        record["text"]
        for record in iter_split_records("train", assignments)
    )
    tokenizer = tokenizer_module.CharacterTokenizer(training_text)

    vocabulary_bytes = json.dumps(
        list(tokenizer.char_to_id),
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    vocabulary_hash = sha256_bytes(vocabulary_bytes)

    expected_vocabulary = manifest["tokenizer_audit"]
    if vocabulary_hash != expected_vocabulary["vocabulary_sha256"]:
        raise ValueError("Training vocabulary differs from Experiment 089.")

    print(f"Documents: {len(catalog['documents'])}")
    print(f"Training vocabulary: {tokenizer.vocab_size} IDs including UNK")
    print("\nBuilding training transition counts...")

    (
        context1_counts,
        context2_counts,
        global_counts,
        training_targets,
        training_blocks,
    ) = build_training_counts(
        iter_split_records("train", assignments),
        tokenizer,
        tokenizer_module.UNK_ID,
    )

    expected_training = expected_vocabulary["splits"]["train"]
    if training_targets != expected_training["usable_windows"]:
        raise ValueError("Training target count differs from Experiment 089.")

    print(f"Training blocks: {training_blocks:,}")
    print(f"Training targets: {training_targets:,}")
    print(f"Distinct one-character contexts: {len(context1_counts):,}")
    print(f"Distinct two-character contexts: {len(context2_counts):,}")

    results = {}

    for split in ("validation", "test"):
        print(f"\nEvaluating {split}...")
        stats = evaluate(
            iter_split_records(split, assignments),
            tokenizer,
            context1_counts,
            context2_counts,
            global_counts,
            tokenizer_module.UNK_ID,
        )

        expected = expected_vocabulary["splits"][split]

        for field in (
            "candidate_windows",
            "usable_windows",
            "excluded_windows",
            "unknown_context_windows",
            "unknown_target_windows",
        ):
            if stats[field] != expected[field]:
                raise ValueError(
                    f"{split}: {field} differs from Experiment 089."
                )

        results[split] = stats

    report = {
        "schema_version": "1.0",
        "experiment": "090",
        "method": "maximum-frequency character transition counts",
        "context_policy": (
            "Context length 1 uses the previous character. "
            "Context length 2 backs off to context length 1, "
            "then to the global most-common character."
        ),
        "sequence_unit": "one extracted JSONL text block",
        "evaluation_policy": (
            "Only windows with known context characters and known target "
            "characters are scored."
        ),
        "catalog_sha256": sha256_bytes(catalog_bytes),
        "split_manifest_sha256": sha256_bytes(manifest_bytes),
        "vocabulary_sha256": vocabulary_hash,
        "training": {
            "blocks": training_blocks,
            "targets": training_targets,
            "distinct_context1": len(context1_counts),
            "distinct_context2": len(context2_counts),
        },
        "global_most_common_token": global_prediction
        if (global_prediction := most_common(global_counts)) is not None
        else None,
        "results": {},
    }

    for split, stats in results.items():
        total = stats["usable_windows"]
        report["results"][split] = {
            **stats,
            "global_accuracy": accuracy(stats["global_correct"], total),
            "context1_accuracy": accuracy(stats["context1_correct"], total),
            "context2_accuracy": accuracy(stats["context2_correct"], total),
        }

    # Evaluate every document separately using the same training counts.
    per_document_results = {
        split: {} for split in ("validation", "test")
    }

    for document in catalog["documents"]:
        document_id = document["document_id"]

        for split in ("validation", "test"):
            records = (
                record
                for record in iter_split_records(split, assignments)
                if record["document_id"] == document_id
            )

            stats = evaluate(
                records,
                tokenizer,
                context1_counts,
                context2_counts,
                global_counts,
                tokenizer_module.UNK_ID,
            )

            total = stats["usable_windows"]
            if total == 0:
                raise ValueError(
                    f"{document_id}: no usable {split} windows."
                )

            per_document_results[split][document_id] = {
                "title": document["title"],
                "author": document["author"],
                "usable_windows": total,
                "context1_correct": stats["context1_correct"],
                "context2_correct": stats["context2_correct"],
                "context1_accuracy": accuracy(
                    stats["context1_correct"], total
                ),
                "context2_accuracy": accuracy(
                    stats["context2_correct"], total
                ),
                "improvement_percentage_points": (
                    accuracy(stats["context2_correct"], total)
                    - accuracy(stats["context1_correct"], total)
                ) * 100,
            }

    document_macro_averages = {}

    for split in ("validation", "test"):
        per_book = per_document_results[split]
        aggregate = results[split]

        # Per-book counts must reconstruct the combined result exactly.
        for field in (
            "usable_windows",
            "context1_correct",
            "context2_correct",
        ):
            total_from_books = sum(
                item[field] for item in per_book.values()
            )
            if total_from_books != aggregate[field]:
                raise ValueError(
                    f"{split}: per-document {field} does not match "
                    "the combined result."
                )

        document_macro_averages[split] = {
            "document_count": len(per_book),
            "context1_accuracy": sum(
                item["context1_accuracy"] for item in per_book.values()
            ) / len(per_book),
            "context2_accuracy": sum(
                item["context2_accuracy"] for item in per_book.values()
            ) / len(per_book),
            "improvement_percentage_points": sum(
                item["improvement_percentage_points"]
                for item in per_book.values()
            ) / len(per_book),
        }

    report["per_document_results"] = per_document_results
    report["document_macro_averages"] = document_macro_averages

    REPORT_PATH.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print("\n===== RESULTS =====")
    for split, stats in report["results"].items():
        print(f"\n{split.upper()}: {stats['usable_windows']:,} usable windows")
        print(
            f"Global most-common character: "
            f"{stats['global_correct']:,} "
            f"({stats['global_accuracy']:.3%})"
        )
        print(
            f"Context-1: {stats['context1_correct']:,} "
            f"({stats['context1_accuracy']:.3%})"
        )
        print(
            f"Context-2 with backoff: {stats['context2_correct']:,} "
            f"({stats['context2_accuracy']:.3%})"
        )
        print(
            "Context-2 fallback windows: "
            f"context-1={stats['context2_context1_backoffs']:,}, "
            f"global={stats['context2_global_fallbacks']:,}"
        )

    print("\n===== PER-DOCUMENT RESULTS =====")
    for document_id, item in report["per_document_results"]["test"].items():
        print(
            f"{item['title']}: "
            f"context-1={item['context1_accuracy']:.2%}, "
            f"context-2={item['context2_accuracy']:.2%}, "
            f"improvement={item['improvement_percentage_points']:+.2f} pp"
        )

    print("\n===== UNWEIGHTED DOCUMENT AVERAGES =====")
    for split, item in report["document_macro_averages"].items():
        print(
            f"{split}: context-1={item['context1_accuracy']:.2%}, "
            f"context-2={item['context2_accuracy']:.2%}, "
            f"improvement={item['improvement_percentage_points']:+.2f} pp"
        )

    print("\n[PASS] Training counts use training sections only.")
    print("[PASS] Evaluation uses validation and test sections only.")
    print("[PASS] Unknown-character windows match Experiment 089.")
    print("[PASS] Text blocks are evaluated independently.")
    print("[PASS] Results are tied to catalog, manifest, and vocabulary hashes.")
    print(f"\nReport saved locally: {REPORT_PATH}")


if __name__ == "__main__":
    main()
