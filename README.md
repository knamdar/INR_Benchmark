# INR-BenchMed

## A Comprehensive Framework for Developing and Evaluating Implicit Neural Representations Across Medical Imaging Modalities

**Amir Deghatipour; Keith R. Brunt; Khashayar Namdar**

Accepted at **CVIS 2026 — 12th Annual Conference on Vision and Intelligent Systems**, December 9–10, 2026.

INR-BenchMed provides code and example data for developing and evaluating implicit neural representations across 2D images, 3D volumes, video, spectra, and tabular data. The benchmark compares FFN, SIREN, and WIRE through hyperparameter tuning, training, reconstruction, and evaluation.

![Reference images and FFN, SIREN, and WIRE reconstructions across imaging modalities](results/readme_comparison.png)

**Qualitative comparison.** Each row shows one modality and channel configuration. Columns, from left to right: **Reference, FFN, SIREN, WIRE**. The 3D examples are slices and video examples are frames, as exported in `results/`. The 3D rows are rotated 90° clockwise for display. Images are displayed from the supplied exports without additional intensity normalization. Spectral and tabular results are available in their respective directories; they are not represented in this image grid.

## Repository contents

| Directory | Contents |
| --- | --- |
| `2D/` | Single-channel and multi-channel image experiments |
| `3D/` | Single-channel and multi-channel volume experiments |
| `Video/` | Single-channel and multi-channel video experiments |
| `Spectrum/` | Spectral experiments |
| `Tabular/` | Tabular and radiomics experiments |
| `Preprocessing/` | Data preprocessing utilities |
| `results/` | Exported comparison images and metric plots |
| `num_results/` | Consolidated numerical results |
| `scripts/` | README figure generation |

Experiment directories include the available `code/`, `data/`, `models/`, `outputs/`, and `reconstructed_images/` folders. The release preserves the supplied checkpoints, tuning databases, example data, reconstructions, and numerical results. Python bytecode caches are excluded.

## Download and installation

Large binary artifacts are stored with **Git LFS**. Install Git LFS before cloning so the actual data and model files are downloaded:

```bash
git lfs install
git clone https://github.com/knamdar/INR_Benchmark.git INR_Benchmark_github
cd INR_Benchmark_github
git lfs pull
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

`requirements.txt` lists dependencies inferred from the source code; it is not a pinned record of the original training environment. Select a PyTorch installation appropriate for your hardware if needed.

## Run an experiment

Run the comparison script for the desired experiment. For example:

```bash
bash 2D/Single_Channel/run_compare_models.sh
```

The script tunes, trains, reconstructs, and evaluates FFN, SIREN, and WIRE. It writes checkpoints to `models/`, tuning and metric records to `outputs/`, and reconstructions to `reconstructed_images/` within the experiment directory.

For a short smoke run:

```bash
TUNE_TRIALS=1 TUNE_EPOCHS=1 EPOCHS=1 \
  bash 2D/Single_Channel/run_compare_models.sh
```

Equivalent comparison scripts are provided in `2D/Multi_Channel`, `3D/Single_Channel`, `3D/Multi_Channel`, `Video/Single_Channel`, `Video/Multi_Channel`, `Spectrum`, and `Tabular`. Settings such as `DATA_DIR`, `BATCH_SIZE`, `SEED`, `EPOCHS`, `TUNE_TRIALS`, and `TUNE_EPOCHS` can be supplied as environment variables. Existing outputs may be updated when rerunning experiments; keep a separate copy if you need the archived results unchanged.

The original `test_*.py` and `test_run.sh` files are research diagnostics. Some retain paths and environment activation commands from the development machine and require adjustment before use elsewhere. Use `run_compare_models.sh` as the primary entry point.

## Figures and results

Regenerate the README comparison from the existing exported images:

```bash
python scripts/make_readme_figure.py
```

The exported comparison images and archived metric plots are included in `results/`.

## Data and reuse

The `data/` directories contain the supplied experiment inputs. Dataset filenames and preprocessing utilities are retained to help trace provenance. This repository does not establish new redistribution or reuse rights for third-party datasets; consult their original terms. No software license has been selected for this release.

## Citation

```bibtex
@inproceedings{deghatipour2026inrbenchmed,
  title = {INR-BenchMed: A Comprehensive Framework for Developing and Evaluating Implicit Neural Representations Across Medical Imaging Modalities},
  author = {Deghatipour, Amir and Brunt, Keith R. and Namdar, Khashayar},
  booktitle = {12th Annual Conference on Vision and Intelligent Systems (CVIS)},
  year = {2026},
  note = {Accepted},
  url = {https://github.com/knamdar/INR_Benchmark}
}
```
