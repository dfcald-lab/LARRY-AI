"""Experiment 089: deterministic, section-aware corpus splitting."""

import hashlib
import importlib.util
import json
import random
import unicodedata
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
OUTPUT_ROOT = ROOT / "data/processed/standard_ebooks"
DOCUMENTS_ROOT = OUTPUT_ROOT / "documents"
CATALOG_PATH = OUTPUT_ROOT / "catalog.json"
MANIFEST_PATH = OUTPUT_ROOT / "section_split_manifest.json"
TOKENIZER_PATH = ROOT / "experiments/078_character_tokenization/experiment.py"

SPLIT_NAMES = ("train", "validation", "test")
TARGETS = (0.80, 0.10, 0.10)
RANDOM_SEED = 8901
TRIALS_PER_DOCUMENT = 100_000


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def load_document_sections(document):
    """Read records and verify that complete source sections are intact."""

    document_id = document["document_id"]
    path = DOCUMENTS_ROOT / f"{document_id}.jsonl"

    if not path.is_file():
        raise FileNotFoundError(path)

    grouped = defaultdict(list)

    for line_number, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not line.strip():
            continue

        record = json.loads(line)

        if record.get("document_id") != document_id:
            raise ValueError(
                f"{document_id}: incorrect document ID on line {line_number}"
            )

        grouped[record["section_number"]].append(record)

    expected_sections = document["sections"]

    if len(grouped) != len(expected_sections):
        raise ValueError(f"{document_id}: section count mismatch")

    sections = []

    for section_number, expected in enumerate(expected_sections, start=1):
        records = grouped.get(section_number)

        if not records:
            raise ValueError(
                f"{document_id}: missing section {section_number}"
            )

        records.sort(key=lambda record: record["block_number"])

        block_numbers = [
            record["block_number"] for record in records
        ]
        if block_numbers != list(range(1, len(records) + 1)):
            raise ValueError(
                f"{document_id}: invalid block sequence "
                f"in section {section_number}"
            )

        word_count = 0

        for record in records:
            if record["section_title"] != expected["section_title"]:
                raise ValueError(
                    f"{document_id}: section title mismatch"
                )

            if record["section_id"] != expected["section_id"]:
                raise ValueError(
                    f"{document_id}: section ID mismatch"
                )

            if record["section_type"] != expected["section_type"]:
                raise ValueError(
                    f"{document_id}: section type mismatch"
                )

            if record["source_file"] != expected["href"]:
                raise ValueError(
                    f"{document_id}: source filename mismatch"
                )

            if record["source_file_sha256"] != expected["source_sha256"]:
                raise ValueError(
                    f"{document_id}: source hash mismatch"
                )

            text = record.get("text")
            if not isinstance(text, str) or not text.strip():
                raise ValueError(
                    f"{document_id}: empty or invalid text block"
                )

            word_count += len(text.split())

        if len(records) != expected["block_count"]:
            raise ValueError(
                f"{document_id}: block count mismatch "
                f"in section {section_number}"
            )

        sections.append({
            "section_number": section_number,
            "section_id": expected["section_id"],
            "section_title": expected["section_title"],
            "section_type": expected["section_type"],
            "source_file": expected["href"],
            "source_sha256": expected["source_sha256"],
            "block_count": len(records),
            "word_count": word_count,
        })

    if sum(section["word_count"] for section in sections) != document["word_count"]:
        raise ValueError(f"{document_id}: document word count mismatch")

    return sections


def assign_sections(sections, rng):
    """Find a seeded section assignment closest to the target proportions."""

    if len(sections) < 3:
        raise ValueError("Every document needs at least three sections.")

    word_counts = [section["word_count"] for section in sections]
    total_words = sum(word_counts)

    best_score = float("inf")
    best_assignment = None

    for _ in range(TRIALS_PER_DOCUMENT):
        assignment = rng.choices(
            (0, 1, 2),
            weights=TARGETS,
            k=len(sections),
        )

        if len(set(assignment)) != 3:
            continue

        split_words = [0, 0, 0]

        for label, words in zip(assignment, word_counts):
            split_words[label] += words

        score = sum(
            (
                (split_words[index] / total_words - TARGETS[index])
                / TARGETS[index]
            ) ** 2
            for index in range(3)
        )

        if score < best_score:
            best_score = score
            best_assignment = assignment

    if best_assignment is None:
        raise RuntimeError("Could not produce a valid three-way assignment.")

    return best_assignment, best_score


def validate_manifest(manifest):
    """Verify complete, exclusive section assignment after serialization."""

    expected = set()
    assigned = {name: set() for name in SPLIT_NAMES}
    totals = {
        name: {"section_count": 0, "word_count": 0, "document_count": 0}
        for name in SPLIT_NAMES
    }

    for document in manifest["documents"]:
        document_id = document["document_id"]
        document_splits = set()

        for section in document["sections"]:
            key = (document_id, section["section_number"])

            if key in expected:
                raise ValueError(f"Duplicate source section: {key}")
            expected.add(key)

            split = section["split"]
            if split not in assigned:
                raise ValueError(f"Unknown split: {split}")

            if key in assigned[split]:
                raise ValueError(f"Duplicate section assignment: {key}")

            assigned[split].add(key)
            document_splits.add(split)
            totals[split]["section_count"] += 1
            totals[split]["word_count"] += section["word_count"]

        if document_splits != set(SPLIT_NAMES):
            raise ValueError(
                f"{document_id}: not represented in all three splits"
            )

        for name in document_splits:
            totals[name]["document_count"] += 1

    if sum(len(values) for values in assigned.values()) != len(expected):
        raise ValueError("A section was assigned more than once.")

    for index, first in enumerate(SPLIT_NAMES):
        for second in SPLIT_NAMES[index + 1:]:
            if assigned[first] & assigned[second]:
                raise ValueError(f"Section leakage: {first} / {second}")

    summary = manifest["summary"]

    if sum(item["section_count"] for item in totals.values()) != summary["section_count"]:
        raise ValueError("Manifest section total mismatch.")

    if sum(item["word_count"] for item in totals.values()) != summary["word_count"]:
        raise ValueError("Manifest word total mismatch.")

    for name in SPLIT_NAMES:
        if totals[name] != summary["splits"][name]:
            raise ValueError(f"{name}: saved split summary mismatch.")

    return totals



def build_tokenizer_audit(manifest_documents):
    """Measure vocabulary coverage and valid context-2 windows."""

    if not TOKENIZER_PATH.is_file():
        raise FileNotFoundError(TOKENIZER_PATH)

    spec = importlib.util.spec_from_file_location(
        "experiment_078_tokenizer",
        TOKENIZER_PATH,
    )
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load the Experiment 078 tokenizer.")

    tokenizer_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tokenizer_module)

    assignments = {}
    for document in manifest_documents:
        for section in document["sections"]:
            key = (document["document_id"], section["section_number"])
            assignments[key] = section["split"]

    records_by_split = {name: [] for name in SPLIT_NAMES}

    for path in sorted(DOCUMENTS_ROOT.glob("*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue

            record = json.loads(line)
            key = (record["document_id"], record["section_number"])

            if key not in assignments:
                raise ValueError(f"Missing split assignment: {key}")

            records_by_split[assignments[key]].append(record)

    training_text = "".join(
        record["text"] for record in records_by_split["train"]
    )
    if not training_text:
        raise ValueError("Training text cannot be empty.")

    tokenizer = tokenizer_module.CharacterTokenizer(training_text)
    unknown_id = tokenizer_module.UNK_ID

    vocabulary_bytes = json.dumps(
        list(tokenizer.char_to_id),
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")

    split_results = {}

    for split in SPLIT_NAMES:
        records = records_by_split[split]

        stats = {
            "block_count": len(records),
            "character_count": 0,
            "candidate_windows": 0,
            "usable_windows": 0,
            "excluded_windows": 0,
            "unknown_context_windows": 0,
            "unknown_target_windows": 0,
            "short_blocks": 0,
        }

        unknown_characters = defaultdict(int)
        block_types = defaultdict(lambda: {
            "block_count": 0,
            "candidate_windows": 0,
            "usable_windows": 0,
        })

        for record in records:
            text = record["text"]
            token_ids = tokenizer.encode(text)
            block_type = record["block_type"]
            type_stats = block_types[block_type]

            stats["character_count"] += len(text)
            type_stats["block_count"] += 1

            for character in text:
                if character not in tokenizer.char_to_id:
                    unknown_characters[character] += 1

            if len(token_ids) < 3:
                stats["short_blocks"] += 1
                continue

            candidate_count = len(token_ids) - 2
            stats["candidate_windows"] += candidate_count
            type_stats["candidate_windows"] += candidate_count

            for index in range(2, len(token_ids)):
                context = token_ids[index - 2:index]
                target = token_ids[index]

                context_unknown = unknown_id in context
                target_unknown = target == unknown_id

                if context_unknown:
                    stats["unknown_context_windows"] += 1

                if target_unknown:
                    stats["unknown_target_windows"] += 1

                if not context_unknown and not target_unknown:
                    stats["usable_windows"] += 1
                    type_stats["usable_windows"] += 1

        stats["excluded_windows"] = (
            stats["candidate_windows"] - stats["usable_windows"]
        )

        if (
            stats["usable_windows"] + stats["excluded_windows"]
            != stats["candidate_windows"]
        ):
            raise ValueError(f"{split}: window accounting mismatch.")

        if stats["character_count"] == 0:
            raise ValueError(f"{split}: empty character collection.")

        unknown_total = sum(unknown_characters.values())
        stats["unknown_character_count"] = unknown_total
        stats["character_coverage"] = (
            1.0 - unknown_total / stats["character_count"]
        )

        stats["unknown_characters"] = [
            {
                "character": character,
                "codepoint": f"U+{ord(character):04X}",
                "unicode_name": unicodedata.name(
                    character, "UNNAMED"
                ),
                "count": count,
            }
            for character, count in sorted(unknown_characters.items())
        ]

        stats["block_types"] = {
            name: block_types[name]
            for name in sorted(block_types)
        }

        split_results[split] = stats

    training = split_results["train"]
    if training["unknown_character_count"] != 0:
        raise ValueError("Training vocabulary contains unknown characters.")

    return {
        "tokenizer": "Experiment 078 CharacterTokenizer",
        "vocabulary_size_including_unk": tokenizer.vocab_size,
        "known_character_count": len(tokenizer.char_to_id),
        "unknown_token_id": unknown_id,
        "vocabulary_sha256": sha256_bytes(vocabulary_bytes),
        "context_length": 2,
        "sequence_unit": "one extracted JSONL text block",
        "boundary_policy": (
            "Context windows never cross text-block boundaries."
        ),
        "evaluation_policy": (
            "Exclude windows containing UNK in either context position "
            "or the target from primary accuracy and loss measurements. "
            "Preserve all original text."
        ),
        "splits": split_results,
    }


def main():
    print("EXPERIMENT 089 — DOCUMENT-AWARE CORPUS SPLITS")
    print("=" * 72)

    catalog_bytes = CATALOG_PATH.read_bytes()
    catalog = json.loads(catalog_bytes)

    if catalog.get("schema_version") != "1.1":
        raise ValueError("Expected corpus catalog schema version 1.1.")

    rng = random.Random(RANDOM_SEED)
    manifest_documents = []

    totals = {
        name: {"section_count": 0, "word_count": 0, "document_count": 0}
        for name in SPLIT_NAMES
    }

    documents = sorted(
        catalog["documents"],
        key=lambda item: item["document_id"],
    )

    for document in documents:
        sections = load_document_sections(document)
        assignment, score = assign_sections(sections, rng)

        split_summary = {
            name: {"section_count": 0, "word_count": 0}
            for name in SPLIT_NAMES
        }

        manifest_sections = []

        for section, label in zip(sections, assignment):
            split = SPLIT_NAMES[label]
            manifest_sections.append({
                **section,
                "split": split,
            })

            split_summary[split]["section_count"] += 1
            split_summary[split]["word_count"] += section["word_count"]

            totals[split]["section_count"] += 1
            totals[split]["word_count"] += section["word_count"]

        for name in SPLIT_NAMES:
            totals[name]["document_count"] += 1

        manifest_documents.append({
            "document_id": document["document_id"],
            "title": document["title"],
            "author": document["author"],
            "source_commit": document["source_commit"],
            "source_content_sha256": document["source_content_sha256"],
            "processed_text_sha256": document["processed_text_sha256"],
            "relative_squared_error_score": score,
            "splits": split_summary,
            "sections": manifest_sections,
        })

    total_words = sum(
        item["word_count"] for item in totals.values()
    )
    total_sections = sum(
        item["section_count"] for item in totals.values()
    )

    tokenizer_audit = build_tokenizer_audit(manifest_documents)

    manifest = {
        "schema_version": "1.1",
        "split_strategy": "section_stratified_per_document",
        "grouping_unit": "complete EPUB section",
        "random_seed": RANDOM_SEED,
        "trials_per_document": TRIALS_PER_DOCUMENT,
        "target_proportions": {
            name: TARGETS[index]
            for index, name in enumerate(SPLIT_NAMES)
        },
        "assignment_method": (
            "For each document independently, search seeded random "
            "section assignments and retain the assignment minimizing "
            "the sum of squared relative errors from the target word "
            "proportions. Every document must appear in all three splits."
        ),
        "evaluation_scope": (
            "Measures performance on held-out sections from works also "
            "represented in training. It does not measure generalization "
            "to completely unseen books or authors."
        ),
        "catalog_sha256": sha256_bytes(catalog_bytes),
        "tokenizer_audit": tokenizer_audit,
        "summary": {
            "document_count": len(documents),
            "section_count": total_sections,
            "word_count": total_words,
            "splits": totals,
        },
        "documents": manifest_documents,
    }

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    saved = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    verified_totals = validate_manifest(saved)

    if saved["catalog_sha256"] != sha256_bytes(CATALOG_PATH.read_bytes()):
        raise ValueError("Catalog changed during split generation.")

    print("\n===== PER-DOCUMENT SPLITS =====")

    for document in saved["documents"]:
        parts = []

        for name in SPLIT_NAMES:
            stats = document["splits"][name]
            parts.append(
                f"{name}={stats['word_count']:,} words/"
                f"{stats['section_count']} sections"
            )

        print(f"{document['document_id']}: " + " | ".join(parts))

    print("\n===== COMBINED SPLITS =====")

    for name in SPLIT_NAMES:
        words = verified_totals[name]["word_count"]
        sections = verified_totals[name]["section_count"]
        proportion = words / total_words

        print(
            f"{name.upper()}: {words:,} words "
            f"({proportion:.2%}), {sections} sections"
        )

    print(f"TOTAL: {total_words:,} words, {total_sections} sections")

    print("\n===== TOKENIZER COVERAGE AND WINDOWS =====")
    print(
        f"Vocabulary: {tokenizer_audit['vocabulary_size_including_unk']} "
        "IDs including UNK"
    )
    for name in SPLIT_NAMES:
        stats = tokenizer_audit["splits"][name]
        print(
            f"{name.upper()}: "
            f"{stats['usable_windows']:,} usable / "
            f"{stats['candidate_windows']:,} candidate windows; "
            f"{stats['character_coverage']:.5%} character coverage"
        )

    print("\n[PASS] All source sections and block records verified.")
    print("[PASS] Each section assigned exactly once.")
    print("[PASS] No section appears in multiple splits.")
    print("[PASS] Every document represented in train, validation, and test.")
    print("[PASS] Split totals match the saved manifest.")
    print("[PASS] Manifest is tied to the exact catalog hash.")
    print("[PASS] Vocabulary built from training text only.")
    print("[PASS] Context windows remain inside individual text blocks.")
    print("[PASS] Unknown-character windows are accounted for.")
    print(f"\nManifest saved locally: {MANIFEST_PATH}")


if __name__ == "__main__":
    main()
