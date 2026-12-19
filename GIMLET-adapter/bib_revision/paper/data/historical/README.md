# Supplementary score tables

The per-seed and Tox21 files transcribe the displayed values from the five-seed experiment. Scores and paired differences have four decimal places. The original summaries were computed before rounding. In 15 of the 60 paired comparisons, subtracting the displayed scores differs from the displayed difference by 0.0001.

## per-seed.csv

Each of the 30 rows gives three GIMLET test scores for one dataset and seed. Every configuration uses six encoder adapters and a tied prediction head.

- `adapter` blocks graph queries from attending to text keys in all six layers.
- `adapter_progressive` lifts this restriction in layers 5 and 6.
- `adapter_gem_progressive` uses the same late mask and the graph expert implementation.
- `delta_mask` equals the progressive score minus the adapter score.
- `delta_gem` equals the graph expert plus progressive score minus the progressive score.

Positive differences favor the added modification for ROC-AUC and macro ROC-AUC. Negative differences favor it for the sample standard deviation of test residuals. The latter measures dispersion after centering the errors. All seeds use the same scaffold partition within each dataset.

## tox21-properties.csv

Each of the 180 rows gives the test ROC-AUC and validation-selected epoch for one configuration, seed and property. The zero-based property ID indexes the processed label matrix. The raw assay and instruction topic preserve the mapping used in training. Eight of the twelve topics differ from the associated assay. Within a configuration and seed, the Tox21 score gives equal weight to all twelve property AUCs. The selected epoch is the earliest maximizer of validation AUC among epochs 19, 39 and 59.

## ablation.csv

The 18 means and sample SDs in Table 3 come from the revised classification and regression summaries before rounding of the underlying scores. The best mean is selected separately within each dataset, maximizing ROC-AUC or minimizing residual SD. Table S1 preserves all 90 displayed scores from per-seed.csv.

## tox21-summary.csv

Table S2 aggregates the 180 property scores into 36 assay-by-variant means and sample SDs. Each has five observations. The inputs are the four-decimal scores in tox21-properties.csv and the results are rounded half up to three decimal places. Equal displayed maxima share boldface. Use the source CSV for the original property order, seed-specific measurements and selected epochs.

## sensitivity.csv

Each row omits the specified seed and averages the other four paired changes for that dataset. The 30 rows retain both contrasts. These summaries use the independently rounded difference columns of per-seed.csv. The ranges describe sensitivity to the choice of runs on a fixed split.

## Supplementary calculations

Run python3 data/check_scores.py from the project root to check the main and supplementary data. The script uses the Python standard library. It verifies the 15 Tox21 macro-averages, ablation and assay results, and sensitivity records. It prints paired mean differences and the ranges of the four-seed means.

## few-shot.csv

Tables 1 and 2 contain 26 mean and SD pairs for the 128-shot setting. The scores for KVPLM, MoMu and GIMLET come from the earlier GIFT evaluation in the authors’ manuscript, Tables 1 and 2. The model citations identify the architectures. The authors evaluated these models separately from the current adapter study, with a different implementation. The original five-seed summaries are preserved, including the reported SD for the four-task average. The GIFT row uses the revised study with adapters, progressive masking and GEM.

The differences between GIFT and GIMLET use the displayed classification means. They do not enter the paired analysis. The previous evaluation labelled the regression scores as RMSE. The implementation used for the three current adapter configurations measures residual SD. The legacy predictions are unavailable to check centering, so the paper does not rank GIFT against those results on ESOL or FreeSolv. MoMu lacks regression results here.

## full-data-references.csv

These are external benchmarks, with separate identifiers for each score source and table. No full-data model was retrained. The first five models are from [Wang et al., Tables 1 and 2](https://arxiv.org/pdf/2102.10056#page=4), including the row for Hu et al. The MolCA results are from [Liu et al., Table 5(b)](https://aclanthology.org/2023.emnlp-main.966.pdf#page=8), using both 1D SMILES and a 2D graph. Classification means and SDs were divided by 100. The four-task mean uses the displayed task means and is rounded half up to three decimal places. MolCA has no reported HIV value and is excluded from that average. Its six-task average in the source uses other datasets. Published ESOL and FreeSolv results retain the original RMSE precision. A reported SD of 0.00 is a rounded value. The reference models are not paired with the three adapter configurations.
