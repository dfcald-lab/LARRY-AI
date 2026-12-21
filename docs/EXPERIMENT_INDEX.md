# Experiment Index

This index links to the numbered experiments in LARRY-AI. The sequence records the development of the project, from basic neural-network components to experiments on representation and optimization.

For detailed methods, results, limitations, and conclusions, see the [Project Journal](PROJECT_JOURNAL.md).

**Total: 91 numbered experiments.**

## Phase 1 — Neural-Network Foundations

Build the basic neurons, layers, networks, training methods, activation functions, and initialization experiments.

- [001 — First Learning System](../experiments/001_first_learning_system/)
- [002 — Tiny Neuron](../experiments/002_tiny_neuron/)
- [003 — Gradient Descent](../experiments/003_gradient_descent/)
- [004 — Learning Rate](../experiments/004_learning_rate/)
- [005 — Multiple Inputs](../experiments/005_multiple_inputs/)
- [006 — Two Neuron Layer](../experiments/006_two_neuron_layer/)
- [007 — Activation Function](../experiments/007_activation_function/)
- [008 — Trainable ReLU](../experiments/008_trainable_relu/)
- [009 — ReLU Gradient](../experiments/009_relu_gradient/)
- [010 — First Multilayer Network](../experiments/010_first_multilayer_network/)
- [011 — Reusable Neuron](../experiments/011_reusable_neuron/)
- [012 — Reusable Layer](../experiments/012_reusable_layer/)
- [013 — Automatic Layer](../experiments/013_automatic_layer/)
- [014 — Training Loop](../experiments/014_training_loop/)
- [015 — Trainable Layer](../experiments/015_trainable_layer/)
- [016 — Multilayer Network](../experiments/016_multilayer_network/)
- [017 — Reusable Network](../experiments/017_reusable_network/)
- [018 — Automatic Network](../experiments/018_automatic_network/)
- [019 — Initialization Test](../experiments/019_initialization_test/)
- [020 — Initialization Scale](../experiments/020_initialization_scale/)
- [021 — He Initialization](../experiments/021_he_initialization/)
- [022 — Activation Gradient Measurements](../experiments/022_activation_gradient_measurements/)

## Phase 2 — Representation and Training Dynamics

Investigate activation patterns, representation geometry, training order, learning-rate stability, gradient conflict, and hidden-neuron death.

- [023 — Training Activation Checkpoints](../experiments/023_training_activation_checkpoints/)
- [024 — Neuron Lifetime](../experiments/024_neuron_lifetime/)
- [025 — Hidden Representation](../experiments/025_hidden_representation/)
- [026 — Representation Geometry](../experiments/026_representation_geometry/)
- [027 — Separability Transitions](../experiments/027_separability_transitions/)
- [028 — Transition Microscope](../experiments/028_transition_microscope/)
- [029 — Gradient Geometry](../experiments/029_gradient_geometry/)
- [030 — Training Order](../experiments/030_training_order/)
- [031 — Online vs. Batch](../experiments/031_online_vs_batch/)
- [032 — Batch Gradient Scaling](../experiments/032_batch_gradient_scaling/)
- [033 — Learning Rate Sweep](../experiments/033_learning_rate_sweep/)
- [034 — Early Trajectory Discriminator](../experiments/034_early_trajectory_discriminator/)
- [035 — Hidden Neuron Death Guard](../experiments/035_hidden_neuron_death_guard/)
- [036 — Gradient Conflict](../experiments/036_gradient_conflict/)
- [037 — Gradient Floor Rescue](../experiments/037_gradient_floor_rescue/)

## Phase 3 — Hidden Capacity and Rescue Features

Study hidden capacity, feature injection, rescue initialization, and how new features contribute to task outputs.

- [038 — Hidden Capacity Sweep](../experiments/038_hidden_capacity_sweep/)
- [039 — Effective Capacity Pruning](../experiments/039_effective_capacity_pruning/)
- [040 — Late Capacity Injection](../experiments/040_late_capacity_injection/)
- [041 — Minimum Rescue Capacity](../experiments/041_minimum_rescue_capacity/)
- [042 — Capacity Injection Timing](../experiments/042_capacity_injection_timing/)
- [043 — Rescue Initialization Sensitivity](../experiments/043_rescue_initialization_sensitivity/)
- [044 — Rescue Activation Coverage](../experiments/044_rescue_activation_coverage/)
- [045 — Rescue Pattern Analysis](../experiments/045_rescue_pattern_analysis/)
- [046 — Rescue Early Dynamics](../experiments/046_rescue_early_dynamics/)
- [047 — Nonzero Rescue Output Weights](../experiments/047_nonzero_rescue_output_weights/)
- [048 — Signed Rescue Output Weights](../experiments/048_signed_rescue_output_weights/)
- [049 — Balanced Rescue Output Weights](../experiments/049_balanced_rescue_output_weights/)
- [050 — Learned Rescue Contributions](../experiments/050_learned_rescue_contributions/)
- [051 — Rescue Contribution Cap](../experiments/051_rescue_contribution_cap/)
- [052 — Task Contribution Cap](../experiments/052_task_contribution_cap/)
- [053 — Rescue Contribution Boost](../experiments/053_rescue_contribution_boost/)

## Phase 4 — Feature Structure and Learning

Investigate feature update scaling and direction, task alignment, complementarity, overlap, feature strength, and training budgets.

- [054 — Hidden Feature Update Scaling](../experiments/054_hidden_feature_update_scaling/)
- [055 — Hidden Feature Direction](../experiments/055_hidden_feature_direction/)
- [056 — Task Aligned Features](../experiments/056_task_aligned_features/)
- [057 — Hidden Feature Complementarity](../experiments/057_hidden_feature_complementarity/)
- [058 — Complementary Initialization](../experiments/058_complementary_initialization/)
- [059 — Input Space Complementarity](../experiments/059_input_space_complementarity/)
- [060 — Complementarity Generalization](../experiments/060_complementarity_generalization/)
- [061 — Feature Overlap Sweep](../experiments/061_feature_overlap_sweep/)
- [062 — Task Coverage Matrix](../experiments/062_task_coverage_matrix/)
- [063 — Feature Strength Sweep](../experiments/063_feature_strength_sweep/)
- [064 — Feature Strength Convergence](../experiments/064_feature_strength_convergence/)
- [065 — Strength Training Budget](../experiments/065_strength_training_budget/)
- [066 — Structure Strength Budget](../experiments/066_structure_strength_budget/)

## Phase 5 — Representation, Optimization, and Gradients

Examine representation stability, output initialization and coupling, hidden-layer gradients, gradient decomposition, and training trajectories.

- [067 — Representation vs. Optimization](../experiments/067_representation_vs_optimization/)
- [068 — Representation Trajectory](../experiments/068_representation_trajectory/)
- [069 — Frozen Representation](../experiments/069_frozen_representation/)
- [070 — Representation Stability](../experiments/070_representation_stability/)
- [071 — Output Initialization](../experiments/071_output_initialization/)
- [072 — New Feature Output Coupling](../experiments/072_new_feature_output_coupling/)
- [073 — Gradient Direction](../experiments/073_gradient_direction/)
- [074 — Hidden Gradient Measurement](../experiments/074_hidden_gradient_measurement/)
- [075 — Gradient Decomposition](../experiments/075_gradient_decomposition/)
- [076 — Gradient To Trajectory](../experiments/076_gradient_to_trajectory/)
- [077 — Early Warning Signals](../experiments/077_early_warning_signals/) — Tests whether early loss changes, parameter movement, and ReLU activation patterns are associated with later instability across 320 runs. The relationships vary by output coupling; no universal predictor was established.

## Language Model Foundations

Begin building the components Larry needs to learn from text.

- [078 — Character Tokenization](../experiments/078_character_tokenization/) — Converts characters into deterministic integer IDs, reconstructs known text, and handles unknown characters. All five tests passed.
- [079 — Character Bigram Model](../experiments/079_character_bigram_model/) — Learns next-character probabilities from adjacent-character counts. Achieved 49.5% training accuracy versus 13.3% for the most-common-character baseline; generalization remains untested.
- [080 — Context Length Comparison](../experiments/080_context_length_comparison/) — Compares character contexts of lengths 1, 2, and 3 on held-out text. The three-character model reached 83.0% accuracy on this small test set.
- [081 — Larger Text Corpus](../experiments/081_larger_text_corpus/) — Compares character contexts 1, 2, and 3 on 572 held-out targets. Context 3 achieved 56.6% accuracy; broader generalization remains untested.
- [082 — Public-Domain Text](../experiments/082_public_domain_text/) — Evaluates character contexts 1, 2, and 3 on later chapters of Alice's Adventures in Wonderland. Context 3 achieved 53.11% accuracy across 44,362 held-out targets. Input text is kept local.
- [083 — Neural Character Language Model](../experiments/083_neural_character_model/) — Trains a 24-neuron ReLU network with softmax, cross-entropy, backpropagation, and gradient descent. Reached 26.98% held-out accuracy versus 30.64% for the count-based context-1 model. Gradient check passed.
- [084 — Neural Training Duration](../experiments/084_neural_training_duration/) — Compares neural-model performance at 200, 400, 600, and 800 epochs. Held-out accuracy rose from 26.98% to 29.49%; the count-based context-1 model remained ahead at 30.64%.
- [085 — Neural Two-Character Context](../experiments/085_neural_two_character_context/) — Compares neural next-character models using one- and two-character inputs. Neural context 2 reached 31.70% held-out accuracy, beating count-based context 1 (30.65%) but trailing count-based context 2 (44.18%).
- [086 — Neural Two-Character Training Duration](../experiments/086_neural_two_character_training_duration/) — Extends the neural two-character model from 200 to 800 epochs. Held-out accuracy improved from 31.70% to 36.06%; the count-based context-2 model remained ahead at 44.18%.
- [087 — Shared Character Embeddings](../experiments/087_shared_character_embeddings/) — Compares shared learned character embeddings with two-character one-hot inputs across five initializations per architecture. Shared embeddings averaged 34.29% held-out accuracy versus 31.09% for one-hot inputs, using approximately 10.3% fewer parameters.
- [088 — Multi-Document Corpus](../experiments/088_multi_document_corpus/) — Extracts nine Standard Ebooks works into 148 sections and 24,304 structured text blocks (1,816,319 words). Preserves dialogue speakers, contributor roles, source commits, licensing, and hashes. Extraction and independent integrity checks passed. Corpus data remains local; training splits and model training have not yet been performed.
- [089 — Document-Aware Corpus Splits](../experiments/089_document_aware_splits/) — Assigns complete sections from nine works to reproducible 80/10/10 training, validation, and test splits. Reuses the Experiment 078 character tokenizer, records Unicode coverage, and audits more than 10.1 million two-character prediction windows. No model training performed.
- [090 — Multi-Document Count Baseline](../experiments/090_multi_document_count_baseline/) — Establishes global, context-1, and context-2 character prediction references using training data only. Context-2 with backoff achieved 41.937% combined test accuracy and 40.80% unweighted average accuracy across nine books, outperforming context-1 on every book.
- [091 — Multi-Document Neural Character Model](../experiments/091_multi_document_neural_model/) — Trains a shared-embedding neural model on the Experiment 089 multi-document split. Validation selected epoch 95 (cross-entropy 2.619652). Held-out test accuracy was 29.419%, below the Experiment 090 context-2 count baseline at 41.937%. Synthetic gradient checks passed; model weights remain local.
- [092 — Three-Character Count Baseline](../experiments/092_three_character_count_baseline/) — Extends the multi-document count model to three-character contexts with hierarchical backoff. Achieved 52.904% combined test accuracy and 51.184% document-macro accuracy, improving on context-2 by 10.97 and 10.38 percentage points. Improved on all nine books and reproduced Experiment 090's context-1/context-2 results exactly.

## How to Use This Index

Open an experiment folder to inspect its script and any supporting files. Read the corresponding journal section for the research question, experimental setup, results, and interpretation.

The folder names provide the experiment sequence. The journal provides the detailed record of what was tested and what the evidence supports.
