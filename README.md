# LARRY-AI

LARRY-AI is my personal project to build AI from the ground up and understand how its components work.

My long-term goal is to develop Larry: a locally operated AI system that can learn, remember experiences, reason across different perspectives, develop a recognizable personality, and become more capable over time.

I learn by implementing systems, running experiments, investigating failures, and documenting results. I want to understand the technology deeply enough to maintain, improve, and take ownership of the system.

## Approach

**Understand → Implement → Test → Investigate → Improve → Document**

I aim to keep experiments understandable and base conclusions on evidence, including failed results.

## Long-Term Direction

The project extends beyond language generation.

I want to develop interconnected systems for:

- Language learning and understanding.
- Memory and accumulated experiences.
- Knowledge and evidence-based beliefs.
- Reasoning and understanding different perspectives.
- Personality and individual characteristics that develop over time.
- Reflection and a model of Larry's own capabilities and limitations.
- Goals, planning, and controlled use of tools.

These are long-term development goals, not claims that the system will become conscious.

## Repository Guide

- `AI_PROJECT_PLAN.md` — long-term vision and development roadmap
- `docs/PROJECT_JOURNAL.md` — detailed research history and results
- `docs/EXPERIMENT_INDEX.md` — index of all 88 experiments
- `src/` — reusable neural-network components
- `experiments/` — numbered experiments and research scripts
- `data/` — local datasets and processed training material

## Current Research

Experiments 001–077 investigate neural-network foundations, representation, optimization, gradients, and training dynamics.

Experiments 078–088 begin the language-learning work:

- Character tokenization and vocabulary.
- Count-based character language models.
- Neural character language models.
- Context length and training duration.
- Shared learned character embeddings.
- Multi-document text extraction, structured attribution, licensing, and source provenance.

Experiment 087 compared shared learned character embeddings against two-character one-hot inputs across five initializations per architecture. The embedding approach averaged 34.29% held-out accuracy versus 31.09% for one-hot inputs, with approximately 10.3% fewer parameters.

Experiment 088 established a local multi-document corpus pipeline. It extracted nine works into 148 sections and 1,816,319 words while preserving source provenance, licensing, document structure, and contributor attribution. The corpus passed extraction and independent integrity checks. The raw and processed data remain local; no model training has occurred yet.

The next step is to design document-aware training, validation, and test splits, investigate corpus balance, and prepare a controlled training dataset before training on the new material.

## Development

Run commands from the repository root. Use `PYTHONPATH=.` when an experiment needs imports from the local `src` package. Inspect a script before running it because some experiments launch full sweeps.

Start with the [project plan](AI_PROJECT_PLAN.md) and [project journal](docs/PROJECT_JOURNAL.md). Use the [experiment index](docs/EXPERIMENT_INDEX.md) to navigate the research history.
