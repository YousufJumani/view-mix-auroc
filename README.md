# View composition and AUROC

Reproducibility archive for the research analysis **"View mix and AUROC after adaptive batch normalization — a worked example in cardiomegaly classification."** It examines how view composition affects aggregate discrimination metrics using exports from a chest X-ray classifier evaluation.

- **Contents:** Python analysis, aggregate CSV results, figures and reproducibility checks.
- **Start here:** [Version 1.0.0 research artifact](https://github.com/YousufJumani/view-mix-auroc/releases/tag/v1.0.0).
- **Scope:** This archive supports an aggregate-data audit. It is not a clinical decision tool, an external validation of the classifier, or a claim of peer-reviewed publication. Original inference cannot be reproduced without authorized inputs and checkpoints.

## Quick start

Extract this folder intact. Use Python 3 with numpy, pandas, matplotlib and scikit-learn. Run the following from the extracted folder.

    python -m pip install numpy pandas matplotlib scikit-learn
    python verify.py

This script reruns rebuild.py and sensitivity.py, regenerates all three paper figures, and tests the scoring and resampling routines extracted from Analysis.ipynb. It uses simulated scores with ties and compares against direct pair enumeration, replicated patient rows and scikit-learn. verification.txt records the checks run during preparation. Original inputs in data/ are unmodified exports. No patient identifiers, images, splits, individual predictions or checkpoints are supplied. The notebook and scripts were prepared with ChatGPT assistance.

## Traceability

- Table 1 uses data/cohorts.csv and data/views.csv. The archive count and original selection policy come from project records.
- Table 2 uses data/paired/paired_views.csv. This is the shared patient bootstrap (2,000 draws, seed 20261222). The copied run.json describes the original audit (seed 20261218 plus cohort offsets). Use the paired export for overlapping cohorts.
- Table 3 and Figure 1 use four_pair_contributions.csv and the corresponding paired intervals. The first view identifies the positive image. Contributions are signed changes multiplied by pair fractions. Ties receive half credit.
- Table 4 uses rank_controls.csv. The fixed-order transformation preserves both within-view rankings. The cross terms become 1 and 0 and their changes are both zero. This is a diagnostic calculation from existing scores.
- Figure 2 uses mix.csv. The plotted line holds the lateral fraction among negative images at 487/1685. The crossing and error decomposition have no bootstrap intervals.
- Table 5 uses errors.csv, data/reliability.csv and paired metrics. The error variance is the Brier score minus squared mean error. References to a constant use the target test fraction and are descriptive.
- The wider original audit includes other pipelines and threshold tables. They are retained for provenance. No comparative CORAL conclusion is supported without a matched control.

## Repeating the 20 adaptation runs with authorized data

Run Analysis.ipynb in Colab with your authorized copies of the datasets, split files and trusted project checkpoints. This is the extended original audit. Original analysis sections include results beyond the focused manuscript. For the optional follow-up, point CHEX_FOLDER to a full extracted CheXpert folder containing train/. The test-only ZIP restoration path is insufficient for adaptation.

After the scoring cells, paste Repeat_AdaBN.py into a fresh cell. It checks the required files before starting. Each seed 42–46 samples 2,500 images in each target subset, mixed or frontal. For each sample it uses the same shuffled order twice, either keeping the first 2,496 images or all 2,500. The comparison changes the final four images as well as batch count. It cannot isolate weighting alone. Each run starts from an independent copy of the original source model and scores the same target test set. No original checkpoint is overwritten. Only aggregate results are exported. The paper includes all 20 runs. The returned results are in data/repeat/results.csv. Adaptation variability is distinct from training a new source model and from external validation.

## Table 6, Figure 3 and Appendix A

controls.py verifies the full factorial grid and checks each reported change against the baseline. It verifies the repeated paired-analysis files against the earlier export. It regenerates the plot, the per-condition means and ranges, and the matched differences between configurations. The view-mix effect (stored under the original CSV field `contrast`) is the change on the full test sample minus the change on frontal test images. The range across runs is descriptive. The controls share test patients, a source model and overlapping samples. No inference on new patients is implied. The run.json file records the original audit, not hashes for the 20 temporary models.

## Supplement S1, version 1.0.0

Yousaf Nasurullah. View mix and AUROC after adaptive batch normalization — a worked example in cardiomegaly classification.

The eligible training pools in adaptation_pools.csv are derived from data/views.csv by pools.py. Counts in the sampled subsets were not logged. The file lateral_counts.csv instead refers to threshold decisions in the test set. The exploratory CORAL and CLAHE metrics in data/metrics.csv are archived for transparency and do not enter the view decomposition.

The aggregate verification runs on CPU. It cannot reproduce inference, regenerate patient bootstrap draws from raw predictions or independently verify the original split without additional restricted inputs.
