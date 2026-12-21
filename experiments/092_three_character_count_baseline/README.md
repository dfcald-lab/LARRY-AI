# Experiment 092 — Three-Character Count Baseline

## Question

Does adding a third preceding character improve the multi-document count-based next-character predictor, while keeping the same evaluation population as Experiment 090?

## Method

Experiment 092 reuses the Experiment 089 corpus catalog, section split, and training-only character vocabulary, together with the Experiment 090 count-baseline pipeline.

For a target following history `a b c`, prediction uses the most frequent next character from the longest observed context:

1. Three-character context `(a, b, c)`.
2. Two-character context `(b, c)` if the three-character context is unseen or unavailable.
3. One-character context `(c)` if the two-character context is also unseen.
4. Global most frequent training character if no shorter context is available.

Ties are broken by lowest token ID, matching Experiment 090. Counts are built from training sections only. Contexts never cross text-block boundaries.

The scoring policy is intentionally unchanged: only windows with known two-character context and known target are scored. A missing or unknown third history character triggers backoff rather than excluding a window. This preserves the same usable validation and test windows as Experiment 090.

## Training coverage

| Measurement | Value |
|---|---:|
| Documents | 9 |
| Training blocks | 17,832 |
| Training targets | 8,081,362 |
| Targets with three-character history | 8,063,598 |
| Vocabulary IDs including UNK | 258 |
| Distinct context-1 values | 257 |
| Distinct context-2 values | 3,417 |
| Distinct context-3 values | 21,467 |

## Results

| Split / metric | Global | Context-1 | Context-2 | Context-3 |
|---|---:|---:|---:|---:|
| Validation accuracy | 17.541% | 29.736% | 41.832% | **53.018%** |
| Test accuracy | 17.625% | 29.731% | 41.937% | **52.904%** |
| Test document-macro accuracy | — | 29.496% | 40.804% | **51.184%** |

Context-3 improved over context-2 by 11.186 percentage points on validation, 10.967 percentage points on combined test accuracy, and 10.380 percentage points on the unweighted document-macro test average.

The test set contained 1,038,801 usable windows. Context-3 made 549,570 correct predictions (52.904%), compared with 435,641 correct predictions for context-2.

### Test results by document

| Document | Context-2 | Context-3 | Gain |
|---|---:|---:|---:|
| The Autobiography of Benjamin Franklin | 39.765% | 49.224% | +9.460 pp |
| Meditations | 44.219% | 53.813% | +9.593 pp |
| Narrative of the Life of Frederick Douglass | 39.809% | 48.813% | +9.004 pp |
| On Liberty | 40.391% | 52.413% | +12.022 pp |
| Dialogues | 43.291% | 54.458% | +11.167 pp |
| The Origin of Species by Means of Natural Selection, or the Preservation of Favoured Races in the Struggle for Life | 39.262% | 51.646% | +12.385 pp |
| The Prince | 41.712% | 51.547% | +9.835 pp |
| The Souls of Black Folk: Essays and Sketches | 39.706% | 50.267% | +10.561 pp |
| The Voyage of the Beagle | 39.082% | 48.476% | +9.394 pp |

All nine books improved.

### Test backoff routes

| Route | Windows |
|---|---:|
| Exact three-character context | 1,035,666 |
| Backoff to context-2 | 3,046 |
| Backoff to context-1 | 89 |
| Backoff to global | 0 |

The exact three-character context handled approximately 99.70% of usable test windows. The report records 2,517 windows with missing or unknown third-character history and 618 windows with known but unseen three-character history.

## Verification

The complete run passed:

- Synthetic checks for exact context-3 lookup, every backoff level, missing third history, and Experiment 090 tie-breaking.
- Experiment 089 vocabulary and split-audit checks.
- Catalog, split-manifest, vocabulary, and Experiment 090 report hash checks.
- Exact reproduction of Experiment 090 context-1 and context-2 validation and test results.
- Validation and test usable-window checks.
- Per-document-to-aggregate reconstruction checks.
- Independent text-block evaluation and training-only count construction.

## Provenance

| Input | SHA-256 |
|---|---|
| Corpus catalog | `9f42879e5413cc3b08c840b254b9424ecbf6223c4528eb184c705d7cf0f42444` |
| Section split manifest | `3f8b4456abf1aa28a7e8d0f8f6b369aed820856fa1bfd885ef91be37ccfa565f` |
| Vocabulary | `8f6dbb8ae62c527673121380b31fdc64bd7de08164f87440747c741ee160c6c2` |
| Experiment 090 report | `fc5a2611d50dc89d2b1e0c0c374fd919f5ee07c6bd559d4599010d589f574118` |

## Running

Run from the repository root after the local Standard Ebooks corpus and Experiment 090 report have been generated:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python3 experiments/092_three_character_count_baseline/experiment.py
```

The detailed JSON report is written to `data/processed/standard_ebooks/experiment_092_report.json`. It is local and ignored by Git. Do not commit the raw corpus or generated report.

## Limitations

- Evaluation uses held-out sections from books represented in training; unseen-book and unseen-author generalization have not been tested.
- This is next-character prediction, not semantic understanding or reasoning.
- The predictor is a maximum-frequency count model with hierarchical backoff, not a neural model.
- The corpus contains nine works and is unevenly weighted by document size; document-macro accuracy is reported alongside combined accuracy.

## Conclusion

Three-character context substantially improved the count-based predictor on this corpus, raising held-out test accuracy from 41.937% to 52.904% and improving all nine books. Because context-1 and context-2 results were reproduced exactly and the same test windows were scored, Experiment 092 establishes a stronger count-based reference for future neural sequence experiments.
