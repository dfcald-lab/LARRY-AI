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

Timing for the 100-epoch pilot: optimizer 504.06 seconds; training evaluation 28.93 seconds; validation evaluation 57.62 seconds.

## Verification

The following synthetic checks were run during development:

- Masked softmax gives UNK probability zero, known probabilities sum to one, and an extreme UNK logit does not affect known-token probabilities.
- Aggregated-context and per-example gradients matched for both network and embedding parameters; maximum absolute difference was 1.110e-16.
- Finite differences checked 68 network and embedding parameters with ReLU activations away from zero; maximum absolute gradient difference was 1.904e-11.

## Running the complete experiment

Run from the repository root:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python3 experiments/091_multi_document_neural_model/experiment.py
```

The script rebuilds training counts from training sections, selects a checkpoint using validation loss, then evaluates the selected checkpoint on test data. It saves the model weights and JSON report under `data/processed/standard_ebooks/`.

The corpus, generated model weights, and report are local and ignored by Git. Do not add the corpus or generated model files to the repository.

## Current evidence boundary

The validation pilot is complete. Its test split was deliberately not evaluated during pilot work. The final held-out test metrics and generated model/report are therefore not included in this commit. The complete script performs that final evaluation when run against the local corpus.

## Limitations

- One deterministic initialization; multi-seed stability has not been measured.
- This is next-character prediction, not semantic understanding or reasoning.
- The evaluation holds out sections from books represented in training; it does not test unseen books or authors.
- The architecture has a fixed two-character context and a small feed-forward network.
