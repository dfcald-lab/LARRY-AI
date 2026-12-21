# Experiment 091 — Multi-Document Neural Character Model

## Question

Can the shared-character-embedding model from Experiment 087 learn useful next-character patterns from the nine-document corpus, and how does it compare with the Experiment 090 context-2 count baseline?

## Model

- Two-character context.
- Shared character embeddings: 24 dimensions per character.
- Concatenated input: 48 values.
- Hidden layer: 24 ReLU neurons.
- Output layer: 258 aligned tokenizer IDs.
- Masked softmax: normalize only over known IDs 1–257; reserved UNK ID 0 receives probability zero.
- Learning rate: 0.5.
- Seeds: embedding 9101; network 9102.
- Training schedule: 100 epochs, validation every five epochs.
- Training objective: exact full-batch mean cross-entropy, aggregated by context frequency.

The model stores 13,818 parameters. The 24-value UNK embedding and the 25 parameters in the UNK output neuron are inactive, leaving 13,769 effective parameters.

## Validation pilot

The 100-epoch pilot used the Experiment 089/090 training and validation data. It did not evaluate the test split and did not save model weights or a report.

| Checkpoint | Validation loss | Validation accuracy | Document-macro accuracy |
|---:|---:|---:|---:|
| Initial | 5.549550 | 0.357% | 0.341% |
| 50 | 2.884760 | 26.389% | 26.338% |
| 90 | 2.620840 | 29.890% | 29.578% |
| 95 | **2.619652** | 29.311% | 29.067% |
| 100 | 2.625560 | 29.495% | 29.156% |

Epoch 95 had the lowest validation cross-entropy and is therefore the validation-selected checkpoint from the pilot. Epoch 90 had the highest observed validation accuracy. The global unigram validation loss was 2.992292 and its accuracy was 17.541%. The Experiment 090 context-2 count baseline reached 41.832% validation accuracy.

The pilot showed an early collapse to predicting the space character, followed by gradual recovery. By epoch 95, ten different characters were selected as the top prediction across validation contexts. The run remained numerically finite.

Timing for the initial validation-only pilot: optimizer 504.06 seconds; training evaluation 28.93 seconds; validation evaluation 57.62 seconds. The final complete run is timed separately below.

## Verification

The following synthetic checks were run during development:

- Masked softmax gives UNK probability zero, known probabilities sum to one, and an extreme UNK logit does not affect known-token probabilities.
- Aggregated-context and per-example gradients matched for both network and embedding parameters; maximum absolute difference was 2.776e-17 in the final verification of the committed implementation.
- Finite differences checked 68 network and embedding parameters with ReLU activations away from zero; maximum absolute gradient difference was 1.904e-11.

## Running the complete experiment

Run from the repository root:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python3 experiments/091_multi_document_neural_model/experiment.py
```

The script rebuilds training counts from training sections, selects a checkpoint using validation loss, then evaluates the selected checkpoint on test data. It saves the model weights and JSON report under `data/processed/standard_ebooks/`.

The corpus, generated model weights, and report are local and ignored by Git. Do not add the corpus or generated model files to the repository.

## Final test evaluation

The complete 100-epoch run finished successfully. The checkpoint was selected using validation cross-entropy, and the held-out test split was evaluated only after that selection.

| Measurement | Neural model | Experiment 090 context-2 |
|---|---:|---:|
| Validation accuracy | 29.311% | 41.832% |
| Validation document-macro accuracy | 29.067% | 40.766% |
| Test accuracy | **29.419%** | **41.937%** |
| Test document-macro accuracy | 29.128% | 40.804% |

The selected checkpoint was epoch 95, with validation cross-entropy 2.619652. Its test cross-entropy was 2.612059. It made 305,600 correct predictions across 1,038,801 usable test windows.

### Test results by document

| Document | Neural | Count context-2 | Difference |
|---|---:|---:|---:|
| The Autobiography of Benjamin Franklin | 27.407% | 39.765% | -12.36 pp |
| Meditations | 31.015% | 44.219% | -13.20 pp |
| Narrative of the Life of Frederick Douglass | 28.305% | 39.809% | -11.50 pp |
| On Liberty | 29.081% | 40.391% | -11.31 pp |
| Dialogues | 29.928% | 43.291% | -13.36 pp |
| The Origin of Species | 27.302% | 39.262% | -11.96 pp |
| The Prince | 30.771% | 41.712% | -10.94 pp |
| The Souls of Black Folk | 29.145% | 39.706% | -10.56 pp |
| The Voyage of the Beagle | 29.197% | 39.082% | -9.89 pp |

The count context-2 model outperformed the neural model on all nine documents. The aggregate test difference was -12.52 percentage points; the document-macro difference was -11.68 percentage points.

### Final run timing

| Measurement | Time |
|---|---:|
| Optimizer across 100 epochs | 798.38 seconds |
| Training evaluation | 49.47 seconds |
| Validation evaluation | 96.03 seconds |
| Training-loop wall time | 943.98 seconds |

The final report records the exact catalog, split-manifest, vocabulary, and Experiment 090 report hashes. The selected weights' SHA-256 is:

`ae089debecd2ce3814a436751c3ec1c22703a942db2a59fc7dc47aeb2934eccd`

The report and model weights were parsed and verified locally. All nine test documents were represented, and per-document counts reconstructed the aggregate results.

## Limitations

- One deterministic initialization; multi-seed stability has not been measured.
- This is next-character prediction, not semantic understanding or reasoning.
- The evaluation holds out sections from books represented in training; it does not test unseen books or authors.
- The architecture has a fixed two-character context and a small feed-forward network.
