# From Pixels to Language - Milestone 1

CSE 485 / CSE 488, Ain Shams University. Team 27.

| Member | Student ID |
|---|---|
| Omar Tarek Mosaad | 23p0278 |
| Hesham Mohamed | 23p0259 |
| Ahmed Mohammed | 23p0035 |
| Aly Attia | 23p0078 |

This milestone covers CUB-200-2011 data analysis, classification, encoder training,
hyperparameter search and Grad-CAM. Colorization and caption generation are for
Milestone 2.

## Setup and run

The tested environment is Python 3.13 on Windows with an RTX 4050.

```powershell
python -m venv .venv
.venv/Scripts/python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu126
.venv/Scripts/python -m pip install -r requirements.txt
.venv/Scripts/python download_data.py
.venv/Scripts/python -u run_milestone1.py
```

Run from the repository root. The runner performs EDA, cleaning, training, Grid
Search, Random Search, test evaluation and report generation. Completed stages
are reused; use a new `--output-dir` when changing settings. Downloads and
pretrained weights are cached. CPU is supported but training will be slower.

## CLI

Run EDA before standalone training to create the duplicate-removal manifest:

```powershell
.venv/Scripts/python -m src.cli eda --output-dir outputs/eda
.venv/Scripts/python -m src.cli train --config configs/milestone1.yaml --output-dir outputs/scratch
.venv/Scripts/python -m src.cli train --config configs/cls_transfer.yaml --output-dir outputs/transfer
.venv/Scripts/python -m src.cli tune --config configs/milestone1.yaml --method both --output-dir outputs/tuning
.venv/Scripts/python -m src.cli evaluate --checkpoint outputs/milestone1/transfer/best_model.pt --output-dir outputs/test
.venv/Scripts/python -m src.cli gradcam --checkpoint outputs/milestone1/transfer/best_model.pt --output-dir outputs/cam
.venv/Scripts/python -m src.cli predict --checkpoint outputs/milestone1/transfer/best_model.pt --image path/to/bird.jpg
```

To use the saved models, extract `submission/Models_for_Drive.zip` into the project
root. This restores the checkpoint paths above.

## Results

All 200 species are included. One duplicate training image was removed before
splitting: 4,800 training, 1,193 validation and 5,794 official test images (seed 42).
Captions are split on newlines and whitespace is cleaned. Images use RGB conversion,
aspect-preserving resizing, mild training augmentation and ImageNet normalization.

| Model | Validation accuracy | Test accuracy | Test macro F1 |
|---|---:|---:|---:|
| Scratch CNN | 2.01% | 1.93% | 0.44% |
| Pretrained ResNet-18 | 46.44% | 44.10% | 43.05% |
| Tuned scratch CNN | 2.43% | 2.47% | 0.85% |

Each main model trained for five epochs at 128px resolution. ResNet-18 was selected
using validation accuracy. The scratch losses were still falling after five epochs.
Each search method ran two one-epoch trials, so tuning conclusions are limited.

`src/` separates data, models, training, evaluation and visualization. `configs/`
contains run settings; `tests/` checks data splits, encoders, checkpoints and Grad-CAM.
Run checks with `.venv/Scripts/python -m unittest discover -s tests -v`.

Full results and tracking exports are in `outputs/milestone1/`. To view MLflow,
run `.venv/Scripts/mlflow ui --backend-store-uri sqlite:///outputs/mlflow.db`.

## Submission files

`submission/` contains `Team27.zip`, the report, the finished demo, the model-upload
bundle and `Links.txt`. The archive excludes the dataset, environment, caches and
model weights. Upload the model bundle to Google Drive and add its shared URL to
`Links.txt`; the GitHub link must also point to the committed implementation.
