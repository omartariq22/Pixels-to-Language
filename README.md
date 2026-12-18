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

## Preparing data for all three tasks

Both configs now use 224 x 224 images. To inspect a batch in the Python
console from the repository root, use the following example.

```python
import yaml
from src.data.dataset import load_splits
from src.data.tasks import make_task_loaders

with open("configs/milestone1.yaml") as file:
    config = yaml.safe_load(file)
config["data"]["num_workers"] = 0  # For an interactive Windows session
train, test = load_splits("data")
loaders, species, vocabulary = make_task_loaders(train, test, config)
for task, splits in loaders.items():
    images, targets = next(iter(splits["train"]))
    print(task, images.shape, targets.shape)
```

Use `train`, `val` or `test` to select the same image groups across tasks.
Classification pairs normalized RGB images with species IDs. Colorization
pairs three identical grayscale channels with the matching RGB crop, both
in the range [0, 1]. Captioning pairs normalized RGB images with word IDs.
It samples one caption per training image and uses the first caption for
validation and test batches. All original captions remain available.
Only training captions contribute to the vocabulary. Each sequence has
start and end markers, and shorter sequences use padding to fit the batch.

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

To reproduce the residual scratch run, use the training command above with
`--output-dir outputs/scratch100`. Evaluate `outputs/scratch100/best_model.pt`
with the evaluation command and `--output-dir outputs/scratch100/evaluation`.

## Results

### Official test comparison

Both checkpoints used the same 5,794 images, species IDs, 224 x 224 center
crops and ImageNet normalization. Precision, recall and F1 give equal weight
to each of the 200 species.

| Model | Best epoch | Validation | Correct | Test accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Scratch CNN with MixUp and CutMix | 75 | 30.68% | 1,746 | 30.13% | 30.53% | 30.50% | 29.35% |
| Fine-tuned ResNet-18 | 19 | 74.02% | 4,178 | 72.11% | 73.67% | 72.31% | 72.15% |

To regenerate the metrics, predictions and confusion plots from the local checkpoints, run

```powershell
.venv/Scripts/python -m src.cli evaluate --checkpoint outputs/mix001/best_model.pt --output-dir outputs/mix001/evaluation
.venv/Scripts/python -m src.cli evaluate --checkpoint outputs/resnet18_50/best_model.pt --output-dir outputs/resnet18_50/evaluation
```

### Earlier experiments

All 200 species are included. One duplicate training image was removed before
splitting: 4,800 training, 1,193 validation and 5,794 official test images (seed 42).
Captions are split on newlines and whitespace is cleaned. Images use RGB conversion,
aspect-preserving resizing, mild training augmentation and ImageNet normalization.

| Model | Validation accuracy | Test accuracy | Test macro F1 |
|---|---:|---:|---:|
| Scratch CNN | 2.01% | 1.93% | 0.44% |
| Pretrained ResNet-18 | 46.44% | 44.10% | 43.05% |
| Tuned scratch CNN | 2.43% | 2.47% | 0.85% |
| Residual scratch CNN (epoch 85 of 100) | 30.09% | 31.33% | 30.82% |

### Regularization experiment

Run `.venv/Scripts/python -m src.cli train --config configs/scratch_mix.yaml --output-dir outputs/mix001`.
For the second run, change only `training.weight_decay` to 0.01 in a config copy
and use `outputs/mix01`. Both runs used the same 1,193 validation images as
the residual baseline and stopped after 90 epochs. Only the higher-scoring
regularization run was selected for the official comparison above.

| AdamW weight decay | Best validation accuracy | Best epoch |
|---|---:|---:|
| 0.001 | 30.68% | 75 |
| 0.01 | 30.01% | 75 |

Both used 0.1 label smoothing and gentler training crops. Each training batch
had a 25% chance of MixUp (alpha 0.2), 25% chance of CutMix (alpha 1.0)
and 50% chance of neither. Mixed training examples get fractional accuracy
credit. Validation uses original labels. The best run classified seven more
validation images correctly than the baseline. These single-seed runs cannot
separate the effects of the individual augmentations.

### Baseline settings

The residual CNN trained from random weights at 224 x 224 using AdamW, an
initial learning rate of 0.0005, cosine decay and 20% dropout. Each of its
five blocks uses two 3 x 3 convolutions and a projected skip connection.
Validation accuracy peaked at epoch 85. The official test metrics use that
checkpoint. The new search budget is 10 epochs per trial, but this run
used fixed settings without a new search.

The first three models trained for five epochs at 128px resolution. ResNet-18 was selected
using validation accuracy. The scratch losses were still falling after five epochs.
Each search method ran two one-epoch trials, so tuning conclusions are limited.

`src/` separates data, models, training, evaluation and visualization. `configs/`
contains run settings; `tests/` checks data splits, encoders, checkpoints and Grad-CAM.
Run checks with `.venv/Scripts/python -m unittest discover -s tests -v`.

The local `outputs/scratch100/` folder contains the best model, exported
encoder, training curves and evaluation results. These files are excluded from Git.
