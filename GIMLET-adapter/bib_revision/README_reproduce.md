# Reproducing the GIFT revision

> **已归档，2026-12-13。** 主实验和补充实验均已完成。下文为原始训练步骤，直接运行批次脚本可能导致重复训练。请先阅读[归档与复核说明](../GIFT-BiB-final/README_zh.md)，从研究归档恢复预测或查看[实验汇总](../GIFT-BiB-final/results/run_inventory.csv)。

Run commands from the GIMLET-adapter directory. The base checkpoint, six raw datasets and PyG graphs, and t5-small tokenizer are reused. The five-seed archive and Standard LaTeX source are immutable historical inputs. New results use a separate opt-in mode of downstream_test.py.

```bash
export BIB_PYTHON=/root/.cache/gift-study/venv/bin/python
export DATA_ROOT=/root/.cache/gift-study/property_data
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export OUTDATED_IGNORE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1
python3 bib_revision/analysis/history.py
unzip -nq GIFT-BiB-Standard-LaTeX.zip -d /tmp/gift-bib-standard
(cd /tmp/gift-bib-standard && python3 data/check_scores.py)
"$BIB_PYTHON" -m bib_revision.preflight
"$BIB_PYTHON" -m bib_revision.check_regression
"$BIB_PYTHON" -m bib_revision.tasks
"$BIB_PYTHON" -m bib_revision.check_training
"$BIB_PYTHON" -m bib_revision.prepare
"$BIB_PYTHON" -m bib_revision.check_paths
"$BIB_PYTHON" -m bib_revision.matrix manifest
bash bib_revision/run_batches.sh
```

Each fit trains one endpoint on one support. A single fitting command on GPU 0 follows. Omit `--test` during development. For a new clean run use a fresh directory. The pilot and formal batches have distinct result roots.

```bash
"$BIB_PYTHON" downstream_test.py --bib-study --task freesolv --arm B --split 101 --seed 5 --budget 128 --epochs 60 --out /tmp/gift-freesolv-clean
"$BIB_PYTHON" -m bib_revision.analysis.check_saved /tmp/gift-freesolv-clean
```

The installed runtime is Python 3.9.7, Torch 2.0.0+cu117 and Transformers 4.28.1. Use the package versions in manifests/environment.txt on a compatible Linux CUDA machine. Run with the pretrained `haitengzhao/gimlet` and `t5-small` local Hugging Face snapshots, or populate that cache once. Expected checkpoint SHA-256 is d7e081be25379599645d22843caee9d717bdd2c762f7b604218278c61547ab68. MoleculeDatasetSplitLabel reads six existing MoleculeNet CSVs and the compatible rich_data_ogb_encoding.pt caches. Source filenames and SHA-256 hashes are in manifests/data_versions.json. For portability on a new system set DATA_ROOT and BIB_PYTHON, and optionally BIB_CHECKPOINT_DIR. Recompute manifests with the same data files and RDKit version. A missing pretraining corpus does not prevent downstream training.

The pinned protocol, named prompts, molecular IDs, supports, split and run indices are under manifests. A budget in a classifier run name is per class. A regression budget counts all support molecules. All arms receive the same labels. The invalid numeric fallback is the unrounded support mean; the CSV includes strings, parse status, true values and final scored values. Training and eval share the native GIMLET encoder, graph loader/transform, collator, adapter and generation code. bib_revision/training.py settles accumulated gradients within each epoch. The historical training loop is archived in research-results/five-seed-study-archive.zip.

Resume a completed or interrupted batch with the same command. The runner skips finished run IDs; incomplete individual fits restart from base initialization. At stage boundaries it refreshes manifests/runs.csv and appends to ../PROGRESS.md. Per-fit result.json is the completion marker. Raw epoch logs, validation candidates and selected-checkpoint test predictions are in results/formal. The selected pilot and Tox21 B/E checkpoints needed for reuse/intervention are indexed by path and SHA in result.json; unneeded weights are discarded after evaluation.

After building the named-assay mapping, run `python3 bib_revision/analysis/standard_tables.py` to cross-check the rendered historical S1/S2 cells against the archived selected scores. The resulting `manifests/tox21_reviewed_mapping.csv` distinguishes the historical text's documented topic (sometimes only a receptor family) from the fully specified endpoint substituted in the matched-style intervention. Check progress with `python3 bib_revision/analysis/status.py`.

After the formal queue finishes, use the following commands from GIMLET-adapter. The table builder recomputes the candidate validation scores, epoch selection and frozen test metrics from the compressed molecule files. Figure generation expects the full paired layer and budget grids.

```bash
"$BIB_PYTHON" -m bib_revision.analysis.tables
"$BIB_PYTHON" -m bib_revision.analysis.semantics
"$BIB_PYTHON" -m bib_revision.analysis.property_errors
"$BIB_PYTHON" -m bib_revision.analysis.representations
"$BIB_PYTHON" -m bib_revision.analysis.benchmark
"$BIB_PYTHON" -m bib_revision.analysis.plots
"$BIB_PYTHON" -m bib_revision.analysis.publish
bash bib_revision/analysis/texcheck.sh
"$BIB_PYTHON" -m bib_revision.analysis.reproduce_one
```

The public pretraining audit uses the authors' ChEMBL pretraining partition, pinned to dataset revision aad5c75. Install pyarrow 14.0.2, then run `"$BIB_PYTHON" -m bib_revision.analysis.upstream` followed by `"$BIB_PYTHON" -m bib_revision.analysis.overlap_sensitivity`. This checks overlap with the public corpus. Direct proof of the exact examples consumed in training this binary would require the original pretraining run manifest.

The reference source snapshot is manifests/training-source.json. After 381 completed formal fits, the bounded path reconstruction used for the remaining fits was accelerated in Cython. The second snapshot is manifests/training-source-fastpaths.json. The two versions produced the same complete edge tensors on all 54,280 source graphs. Recheck with `"$BIB_PYTHON" -m bib_revision.analysis.graph_cache_audit`. The original transform is preserved in results/pilot/source/graphormer_transform_v1.py. Each later fit records its source identifier in implementation.json; runs.csv resolves it for reused rows. The timing extrapolation in results/logs/resource-estimate.txt is based on the initial implementation with two GPU workers and excludes the fixed-weight interventions.

For the final numerical and publication checks run `bash bib_revision/analysis/finalize.sh` after the training and fixed-weight batches finish. `python3 bib_revision/analysis/status.py` reads the completion markers while the batches are running. The three independent fresh-directory fits and subsequent second reconstruction of all numerical main tables are recorded in results/reproduction.

Versioned numerical libraries, CUDA build, XeLaTeX version and the SHA-256 of each processed graph cache are recorded in manifests/runtime.json. Install PyTorch Geometric and its extensions for the recorded PyTorch and Python ABI. In this run the graph-preparation extensions were CPU builds and the neural network ran on CUDA. XeLaTeX, BibTeX, pdfinfo and pdftotext are needed for the paper build. Upstream task cross-referencing uses the NCATS PubChem AIDs and the PubChem source identifier in the ChEMBL API. After the corpus scan execute `"$BIB_PYTHON" -m bib_revision.analysis.pretraining_tasks` to regenerate the endpoint crosswalk.

The summary CSVs in analysis/tables tie estimates to individual run IDs and identify overlap and missing pairs. For a quick validation of the depth-selection rule, `"$BIB_PYTHON" -m bib_revision.analysis.check_stats` uses a constructed case with opposing validation and test rankings. Its output is separate from the empirical tables.

The serial batch driver finishes each numerical acceptance before advancing to the next batch. The directory `results/stages` holds the 6.1 factorial and interaction tables, the 6.2 eight-arm and matched-size contrasts, the 6.3 layer figure and validation selections, and the 6.4 budget curves. To repeat one acceptance use `"$BIB_PYTHON" -m bib_revision.analysis.stage 6.1` (or 6.2, 6.3 or 6.4 after its inputs are complete).

The default after batch 6.1 is three CUDA workers on this RTX 4090. During 6.2 a timed comparison on 18 scheduled A/F/G fits gave an estimated 1.42 times as many completed fits per unit time as two workers for this task mix. Peak device use, timing windows and support seeds are in results/logs/three-worker-benchmark.json. Set BIB_WORKERS for other machines.

The 6.3 runner finishes scaffold split 101 before starting the two remaining predefined splits. Its validation-only grid and selected depths are under results/stages/6.3-dev. The final stage recomputes those choices independently along with the selected procedure’s test scores.
