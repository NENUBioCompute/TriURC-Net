# TriURC-Net

**Tri-Semantic Hypergraph Learning with Uncertainty-Aware Regional Completion**

TriURC-Net combines structural MRI, FDG-PET and clinical variables to classify Alzheimer's disease and mild cognitive impairment when some measurements are missing. The model estimates missing regional features and uses their predicted uncertainty to weight the evidence for each classification task.

The [synthetic demo](#synthetic-demo) runs the complete five-fold pipeline on a CPU without downloading any study data. It covers encoder pretraining, joint training, seven input combinations, evaluation and report generation.

[Architecture](#architecture) · [Source code](#source-code) · [Synthetic demo](#synthetic-demo) · [ADNI access](#adni-access) · [Study results](#study-results) · [Data preparation](#data-preparation) · [Outputs](#outputs)

## Architecture

<!-- Replace assets/architecture.svg with the final figure, or update the path below for another file format. -->
![TriURC-Net model architecture](assets/TriURC-Net_Schematic.png)

The [network](triurc/model/network.py) uses a shared encoder and four task outputs. It handles missing scans at two levels. Virtual nodes provide latent representations for hypergraph learning. A separate branch estimates regional feature values and their uncertainty.

| Component | Role |
| --- | --- |
| [CTHG](triurc/model/cthg.py) | Aggregates clinical, within-modality and cross-modality information over the hypergraph. |
| [RPVC](triurc/model/rpvc.py) | Uses regional prompts, clinical context and training references to generate virtual nodes for missing scans. |
| [DMRR](triurc/model/dmrr.py) | Learns regional representations at multiple anatomical scales for each task. |
| [RUCC](triurc/model/rucc.py) | Estimates missing regional features and uncertainty using cross-modal mappings and [donor residuals](triurc/model/residual.py). |
| [Evidence fusion](triurc/model/fusion.py) | Combines imaging, clinical and graph evidence to produce four scores. |

## Code and data availability

### Source code

```bash
git clone https://github.com/NENUBioCompute/TriURC-Net.git
cd TriURC-Net
```

### Synthetic demo

Run the following commands from the repository root on Linux with Bash, Python 3.9–3.11, `venv` and `pip`. Python 3.11 is recommended.

```bash
DEVICE=cpu bash setup.sh
source .venv/bin/activate
python run.py demo --device cpu
```

The [setup script](setup.sh) installs PyTorch 2.5.1 and the [dependencies](requirements.txt) in `.venv`, then runs the tests. The [generator](main_experiment/synthetic.py) uses a fixed random seed to create 125 visits for 100 fictional participants, including repeated visits, single scans, paired scans and missing clinical values. It uses no ADNI records, fitted distributions or pretrained weights.

The default demo trains all five folds for **one epoch per stage**. It evaluates the four tasks under all seven input combinations. Check the following files after it finishes.

| File | What to inspect |
| --- | --- |
| `runs/demo/synthetic/cohort.npz` | Example feature arrays, missingness masks, labels and participant-level splits |
| `runs/demo/report/TriURC-Net.xlsx` | Task metrics, fold summaries and validation cutoffs |
| `runs/demo/report/figures/` | Eight figures, each saved as a PNG and a vector PDF |

**Synthetic scores only test the software.** They do not estimate clinical performance or reproduce the ADNI results.

<details>
<summary>Full training schedule, GPU setup and verification</summary>

Run the full training schedule on the same synthetic cohort, or verify the short run again.

```bash
python run.py demo --full --device cpu
python run.py verify --output runs/demo
python run.py verify --output runs/demo_full
```

For a CUDA 12.1 installation, run the following in a fresh environment.

```bash
DEVICE=cuda bash setup.sh
source .venv/bin/activate
python run.py demo --device cuda --output runs/demo_gpu
```

Use `PYTHON=/path/to/python3.11` when running `setup.sh` to select an interpreter for a new virtual environment. Run `python run.py test` to repeat the unit tests. The demo ignores `DATA_DIR` and uses its own generated data. Keep runs with different settings in separate output directories.

</details>

### ADNI access

The study used data from the **Alzheimer's Disease Neuroimaging Initiative (ADNI)**. Researchers must obtain approval from ADNI before downloading the study data.

1. Review the [ADNI data access instructions, Data Use Agreement and publication policies](https://adni.loni.usc.edu/data-samples/adni-data/#AccessData).
2. [Apply for access through IDA](https://ida.loni.usc.edu/collaboration/access/appApply.jsp?project=ADNI). Accept the agreement and provide your institutional affiliation and proposed research use.
3. After approval, sign in to the [LONI Image and Data Archive](https://ida.loni.usc.edu/login.jsp?project=ADNI&page=HOME). Download the T1-weighted MRI and FDG-PET scans, acquisition metadata, longitudinal diagnoses, demographics and APOE information covered by your approval. Record the download dates and file versions.

ADNI provides the source data. The research team created `cohort.npz`, the fold assignments, checkpoints and reference predictions for this experiment. **These files are not ADNI downloads.** Keep participant-level data and derived records in an authorized environment and follow the ADNI agreement when sharing results.

The repository excludes all participant-level study data, including processed features, individual predictions and split assignments. The original checkpoints are also excluded. The scripts for raw scan preprocessing, visit selection and feature extraction are outside this release.


## Data preparation

For an independent study, prepare a local NumPy archive named `cohort.npz` from your authorized data. The [demo generator](main_experiment/synthetic.py) provides a working example of the array layout. The loader cannot read DICOM, NIfTI or clinical tables directly.

<details>
<summary>How the study cohort and regional features were prepared</summary>

1. **Match visits.** Pair MRI and FDG-PET scans from the same participant and ADNI phase within 30 days. Retain eligible single-scan visits. Use the later scan date for a pair or the sole scan date otherwise. Match a diagnosis in `DXSUM` within 30 days on either side of that date. Keep one row per diagnostic visit, preferring a pair and then the smallest absolute date difference.
2. **Assign labels and clinical fields.** Use longitudinal diagnoses for the MCI subtypes. PMCI requires progression to AD dementia within 36 calendar months of the MCI baseline. SMCI requires no dementia in that window and an MCI record at or after its end. Retain unclassified MCI for the broader diagnostic tasks. The study used `ADNIMERGE2` for age, sex, education and APOE ε4 count.
3. **Align and normalize scans.** Register MRI and FDG-PET independently to their respective T1 and FDG templates in MNI152NLin2009cAsym space. Resample to a common 2 mm grid and crop to 96 × 112 × 96 voxels. Standardize MRI intensity within the brain mask and divide PET uptake by the mean in cerebellar gray matter. Check that each image and its mask share the same grid and affine.
4. **Extract AAL-90 features.** Resample the atlas with nearest-neighbor interpolation. Use the same 90 non-cerebellar regions in the same order for both modalities. Clip normalized MRI values to [−4, 4] and PET values to [0, 4]. For each region, compute the mean, population standard deviation, valid voxel fraction and eight equal-width normalized histogram bins.
5. **Extract spatial features.** Split each region at its median voxel coordinate along each of the three axes. For each half, compute mean intensity, valid voxel fraction and mean local roughness. Roughness is the mean absolute intensity difference from valid face-adjacent voxels. Flatten in axis, statistic, region, half order to obtain 1,620 values per scan.
6. **Create five participant-level folds.** Keep every visit from one participant in a single partition within a fold. Each fold must partition all rows into training, validation and test sets. Across folds, each row must appear in a test set exactly once. The model fits feature scaling and reference banks on training data within each fold.

</details>

<details>
<summary>Required arrays, data types and missing values in cohort.npz</summary>

Use one row per visit, with the same row order across all visit arrays. The two imaging channels are MRI followed by FDG-PET. Save numeric arrays with `numpy.savez_compressed` and use zero-based row indices. The [cohort loader](triurc/data/cohort.py) disables pickle loading.

| Key | Shape | Type | Encoding |
| --- | --- | --- | --- |
| `image` | N × 2 × 90 × 11 | `float32` | Regional features in the order above |
| `fine` | N × 2 × 1,620 | `float32` | Spatial features |
| `available` | N × 2 | `bool` | True for an observed scan. Zero-fill both feature arrays for a missing scan |
| `clinical` | N × 4 | `float32` | Age in years, sex (female 0, male 1), years of education, APOE ε4 count (0, 1 or 2). Use `NaN` for missing values |
| `subject` | N | `int64` | Local participant code shared across that participant's visits |
| `diagnosis` | N | `int64` | 0 CN, 1 SMCI, 2 PMCI, 3 unclassified MCI, 4 AD |
| `membership` | 90 × 7 | `float32` | One-hot anatomical assignment in frontal, sensorimotor, limbic, visual, parietal, subcortical and lateral temporal order |
| `train_i`, `validation_i`, `test_i` | Three 1D arrays per fold | `int64` | Replace `i` with 1 through 5, giving 15 arrays such as `train_1` and `test_5` |

Each study visit has at least one measured scan and one observed clinical value. Only `clinical` may contain missing values. Each partition must include all five diagnosis codes. Each training set needs at least four distinct participants with paired scans and at least one observed value for each clinical field.

Once you have prepared the arrays, save them together. In this example, `splits[i]` contains the training, validation and test row indices for fold `i`, in that order. Use a new output directory for each cohort.

```python
from pathlib import Path
import numpy as np

folder = Path("private/independent")
folder.mkdir(parents=True, exist_ok=True)
indices = {}
for i in range(1, 6):
    train, validation, test = splits[i]
    indices[f"train_{i}"] = np.asarray(train, dtype=np.int64)
    indices[f"validation_{i}"] = np.asarray(validation, dtype=np.int64)
    indices[f"test_{i}"] = np.asarray(test, dtype=np.int64)

np.savez_compressed(
    folder / "cohort.npz",
    image=np.asarray(image, dtype=np.float32),
    fine=np.asarray(fine, dtype=np.float32),
    available=np.asarray(available, dtype=bool),
    clinical=np.asarray(clinical, dtype=np.float32),
    subject=np.asarray(subject, dtype=np.int64),
    diagnosis=np.asarray(diagnosis, dtype=np.int64),
    membership=np.asarray(membership, dtype=np.float32),
    **indices,
)
```

</details>

### Working with an independently prepared cohort

The [main launcher](run.py) checks the exact SHA-256 digest of the original cohort against [reference/inputs.json](reference/inputs.json). A newly prepared archive will have a different digest even if it follows the same schema. Use the [module entry point](triurc/__main__.py) for a separate experiment. Keep the original reference checksums unchanged.

```bash
DATA_DIR=private/independent
OUT=runs/independent
python -m triurc check --data "$DATA_DIR"
python -m triurc pretrain --data "$DATA_DIR" --out "$OUT"
python -m triurc train --data "$DATA_DIR" --weights "$OUT" --out "$OUT"
python -m triurc evaluate --data "$DATA_DIR" --weights "$OUT" --out "$OUT/evaluation"
```

Point `DATA_DIR` to the directory containing your own `cohort.npz`. The module uses CUDA when available. Pass `--device cpu` to each command to force CPU execution. Evaluation writes metrics and predictions for observed inputs and for paired visits with either scan withheld. This workflow evaluates a new cohort separately from the seven-condition reference report.

<details>
<summary>Optional commands for the original study export</summary>

These commands require the exact study files listed in [reference/inputs.json](reference/inputs.json). Set `DATA_DIR` to the directory that contains the original `cohort.npz`. Replay also requires `manifest.json`, `reference.csv` and `fold_1/model.pt` through `fold_5/model.pt`.

```bash
export DATA_DIR=/path/to/original/export
python run.py check
python -u run.py train
python run.py replay
```

`train` fits the models from scratch. `replay` loads the original weights and verifies 7,611 predictions. It stops if any classification changes or the maximum absolute probability difference exceeds `1e-5`. For a short test of training on the original data, use `python run.py smoke`.

</details>

## Evaluation protocol

The [training configuration](triurc/runner.py) sets the encoder batch size to 64 and the joint training batch size to 96. The seeds are 2026 and 2213 respectively, each plus the fold number. The [training loop](triurc/training/finetune.py) selects checkpoints using mean validation AUC and sets a separate decision threshold for each task.

The [inference code](main_experiment/infer.py) varies the inputs visible at test time while keeping each fold's model, training references and thresholds fixed. It masks withheld features before normalization and neighbor selection.

- **M**, **P** and **C** denote MRI, FDG-PET and clinical variables. The seven conditions are M, P, C, MP, MC, PC and MPC.
- **Complete cases** use the same visits for all seven conditions within a task. In the natural cohort, eligibility varies with scan availability.
- **Clinical-only inference** is exploratory. It removes observed imaging context from the test visit while retaining imaging references from training.

The [analysis](main_experiment/analysis.py) uses 2,000 participant-level bootstrap samples for AUC intervals in the natural and complete cohorts. Paired AUC differences use the same resampled participants across conditions. The intervals hold model weights fixed.

## Outputs

The default experiment directories are `runs/demo/`, `runs/demo_full/`, `runs/train/` and `runs/replay/`. Open the **Overview** worksheet for the four-task averages and the **Results** worksheet for individual tasks.

| Path within an experiment | Contents |
| --- | --- |
| `run/fold_*/` | Encoder and joint model checkpoints, training histories and metadata for retrained models |
| `run/predictions.csv.gz`, `run/audit.json` | Visit-level predictions and provenance |
| `report/metrics.csv`, `report/macro.csv` | Pooled task metrics and macro averages |
| `report/folds.csv`, `report/fold_stats.csv` | Individual fold metrics, means and sample standard deviations |
| `report/differences.csv`, `report/thresholds.csv` | Paired comparisons and validation thresholds |
| `report/TriURC-Net.xlsx` | Eight worksheets with summary statistics and task results |
| `report/figures/` | Eight figures, each saved as a PNG and a vector PDF |
| `report/tables.json` | Aggregate statistics and run metadata used to rebuild the workbook and figures |

Keep the private export, trained models and visit-level outputs in an authorized environment. The [verification script](main_experiment/verify.py) checks coverage, participant separation, thresholds, metrics, workbook cells and report files.

To rebuild the report from saved predictions, use `python run.py report --output runs/demo`. To refresh only the Excel workbook, use `python main_experiment/refresh.py runs/demo/report`. Substitute the appropriate experiment directory for other runs.
