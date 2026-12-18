# Pixels to Language

**CSE 485 / CSE 488 · Ain Shams University · Team 27**

One bird photograph supports three tasks. The classifier predicts a species, the colorizer reconstructs RGB from grayscale, and the captioner describes the bird in words. All three use PyTorch and the CUB-200-2011 dataset.

| Team member | Student ID |
|---|---|
| Omar Tarek Mosaad | 23p0278 |
| Hesham Mohamed | 23p0259 |
| Ahmed Mohammed | 23p0035 |
| Aly Attia | 23p0078 |

## Run the trained models

Run the PowerShell commands below **from the repository root**, the folder containing `src`, `configs` and `requirements.txt`. If you opened the parent folder in VS Code, enter `cd .\Pixels-to-Language` first. The commands assume the [environment and checkpoints](#setup) are already in place.

```powershell
# Classify a bird and print the five most likely species
.\.venv\Scripts\python.exe -m src.cli predict --task classification --checkpoint outputs/resnet18_50/best_model.pt --image bird_images/bird1.jpg

# Colorize a grayscale image or a photo converted to grayscale automatically
.\.venv\Scripts\python.exe -m src.cli predict --task colorization --image bird_images/bird1.jpg

# Generate two descriptions with the same trained decoder
.\.venv\Scripts\python.exe -m src.cli predict --task caption --image bird_images/bird1.jpg
```

| Task | Default result |
|---|---|
| Classification | `outputs/predict/prediction.json` with species and probabilities |
| Colorization | `outputs/colorization/predictions/bird1_colorized.png` at the original image dimensions |
| Captioning | `outputs/captioning/prediction.json` with greedy and beam captions |

Replace `bird1.jpg` with `bird2.jpg` through `bird5.jpg`, or supply a quoted local path. Use `--output-dir` to keep separate runs. Repeating a command with the same output name replaces the previous prediction. Captioning accepts `--method greedy`, `--method beam` or `--method both` (default), `--beam-size 5` and `--max-length 30`.

## Setup

The recorded runs used Windows, Python 3.13, PyTorch 2.7.1 with CUDA 12.6 and an NVIDIA RTX 4050 Laptop GPU. Training and inference fall back to CPU when CUDA is unavailable. Caption scoring requires Java on PATH (tested with Java 23).

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu126
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
java -version
```

For CPU-only use, replace `cu126` with `cpu` in the PyTorch install command. Skip environment creation and installation if the working virtual environment is already present.

### Checkpoints

Git excludes `outputs/`. For a fresh clone, restore the trained files from the team's model bundle at the paths below. Single-image prediction needs only the files for the chosen task. The CUB dataset is needed for training, evaluation and benchmarking.

| Required file | Used for |
|---|---|
| `outputs/resnet18_50/best_model.pt` | Selected species classifier |
| `outputs/mix001/best_model.pt` | Scratch classifier comparison |
| `outputs/resnet18_50/encoder.pt` | Shared encoder required by both colorization and captioning |
| `outputs/colorization/decoder/best_model.pt` | Frozen-encoder comparison and starting point for fine-tuning |
| `outputs/colorization/finetune/best_model.pt` | Default colorization prediction |
| `outputs/captioning/best_model.pt` | Caption decoder and training vocabulary |

Keep the original encoder with its matching checkpoints. `src/models/shared_encoder.py` verifies the SHA-256 of the selected epoch-19 export. A newly trained export may have a different hash. For an independent retraining run, use a separate checkout, verify the newly selected ResNet-18 export with `Get-FileHash outputs/resnet18_50/encoder.pt -Algorithm SHA256`, and set `SHA256` there to the lowercase digest **before** training both downstream models. Keep the original pin for the supplied models. Fine-tuning also checks `outputs/colorization/decoder/splits.json`, written during decoder training.

## Dataset and preprocessing

```powershell
.\.venv\Scripts\python.exe download_data.py
.\.venv\Scripts\python.exe -m src.cli eda --output-dir outputs/eda
```

The downloader saves [CUB train](https://huggingface.co/datasets/Multimodal-Fatima/CUB_train) and [CUB test](https://huggingface.co/datasets/Multimodal-Fatima/CUB_test) to `data/cub_train` and `data/cub_test`. It reuses both saved splits when available. EDA checks image quality, duplicates, class balance, dimensions and captions. It writes figures under `outputs/eda/` and the exclusion manifest to `data/cleaning.json`. Run it before training.

One duplicate among 5,994 training images was excluded. A stratified split with seed 42 gives **4,800 training, 1,193 validation and 5,794 official test images** across 200 species. The official test split stays unchanged.

| Task | Inputs and targets |
|---|---|
| Classification | ImageNet-normalized RGB crops and species IDs. Training uses crop, flip, rotation and color jitter. |
| Colorization | Three identical grayscale channels paired with the matching RGB crop in [0, 1]. The CLI pads and unpads the full photo. Evaluation uses a 224 × 224 center crop. |
| Captioning | Normalized RGB center crops and token IDs. The vocabulary uses training captions only. Training samples one reference per image each epoch, validation loss uses the first, and scoring uses all ten. |

## Training

These commands describe a **fresh run**. Keep existing results separate. Classification and search jobs can overwrite files in their target directories. Colorization and caption training refuse to overwrite an existing best checkpoint.

### 1. Classification and encoder selection

```powershell
.\.venv\Scripts\python.exe -m src.cli train --task classification --config configs/scratch_mix.yaml --output-dir outputs/mix001
.\.venv\Scripts\python.exe -m src.cli train --task classification --config configs/cls_transfer.yaml --output-dir outputs/resnet18_50
```

The scratch CNN uses five residual blocks, MixUp, CutMix and label smoothing. ResNet-18 starts from ImageNet weights and is fine-tuned for 200 species. The maximum schedules are 100 and 50 epochs respectively. `configs/milestone1.yaml` retains the earlier residual baseline without mixed batches.

Run the searches separately so `run_tuned.py` can find both result sets. Each search uses four ten-epoch trials per architecture.

```powershell
foreach ($method in 'grid','random') {
    .\.venv\Scripts\python.exe -m src.cli tune --config configs/scratch_mix.yaml --method $method --output-dir "outputs/${method}_search/scratch"
    .\.venv\Scripts\python.exe -m src.cli tune --config configs/cls_transfer.yaml --method $method --output-dir "outputs/${method}_search/resnet18"
}
.\.venv\Scripts\python.exe run_tuned.py
```

The runner compares search results, retrains the winning configurations, selects by validation accuracy and evaluates each selected classifier on the test set. It reuses matching completed full runs. Random search led both short searches, but neither retrained candidate beat its original full run. The selected checkpoints are recorded in `outputs/tuned/selection.json`. The downstream tasks use the ResNet-18 export described above.

### 2. Colorization

```powershell
.\.venv\Scripts\python.exe -m src.cli train --task colorization --config configs/colorization.yaml --output-dir outputs/colorization/decoder
.\.venv\Scripts\python.exe -m src.cli train --task colorization --config configs/colorization_finetune.yaml --output-dir outputs/colorization/finetune
```

First train a five-stage RGB upsampling decoder with skip connections and a frozen encoder. Then fine-tune the decoder and ResNet stages 3 and 4 from the best decoder checkpoint. The loss is `0.8 × MAE + 0.2 × (1 − SSIM)`. The original shared encoder file stays unchanged.

### 3. Captioning

```powershell
.\.venv\Scripts\python.exe -m src.cli train --task caption --config configs/captioning.yaml --output-dir outputs/captioning
```

The frozen encoder produces 49 spatial regions with 512 features each. Bahdanau attention combines them at each word. The decoder uses 256-dimensional word embeddings and a 512-unit LSTM. Training uses teacher forcing and cross-entropy excluding padding. The best validation loss was 2.404 at epoch 50.

## Evaluation and benchmarking

Run the following after training or restoring the needed files. The first two commands evaluate the recorded winners directly. The combined Grad-CAM and classifier benchmark scripts also need the selection, split and run records produced by the classification workflow.

```powershell
.\.venv\Scripts\python.exe -m src.cli evaluate --checkpoint outputs/mix001/best_model.pt --output-dir outputs/tuned/scratch/selected_evaluation
.\.venv\Scripts\python.exe -m src.cli evaluate --checkpoint outputs/resnet18_50/best_model.pt --output-dir outputs/tuned/resnet18/selected_evaluation
.\.venv\Scripts\python.exe -m src.visualization.compare_gradcam
.\.venv\Scripts\python.exe -m src.evaluation.benchmark

.\.venv\Scripts\python.exe -m src.evaluation.colorization
.\.venv\Scripts\python.exe -m src.visualization.compare_colorization
.\.venv\Scripts\python.exe -m src.evaluation.benchmark_colorization

.\.venv\Scripts\python.exe -m src.cli evaluate --task caption
.\.venv\Scripts\python.exe -m src.evaluation.benchmark_captioning
```

The caption benchmark checks the saved beam predictions against test filenames and references. Run caption evaluation first. The colorization and caption benchmarks download external weights on first use and reuse `.cache/`. Each task writes `comparison.csv` and a figure under its benchmarking directory.

## Results on the official test split

### Classification

| Model | Validation accuracy | Test accuracy | Macro precision | Macro recall | Macro F1 |
|---|---:|---:|---:|---:|---:|
| Scratch CNN | 30.68% | 30.13% | 30.53% | 30.50% | 29.35% |
| ResNet-18 | 74.02% | 72.11% | 73.67% | 72.31% | 72.15% |

ResNet-18 classified 4,178 of 5,794 images correctly. [Cao and Wu, Table 9](https://www.lamda.nju.edu.cn/caoyh/files/S3L.pdf#page=8) report 72.1% for a randomly initialized ResNet-18 and 76.2% with supervised ImageNet initialization. Their training split, schedules and scratch architecture differ. See `benchmarks/references.json` for comparison details.

### Colorization

| Model | MAE ↓ | PSNR (dB) ↑ | SSIM ↑ |
|---|---:|---:|---:|
| Grayscale | 0.05786 | 22.95 | 0.93214 |
| Frozen encoder | 0.04962 | 23.85 | 0.91983 |
| Fine-tuned | 0.04916 | 23.90 | 0.92017 |
| ECCV16 | 0.05891 | 22.03 | 0.92455 |
| SIGGRAPH17 | 0.04806 | 23.92 | 0.93557 |

Fine-tuning improved all three scores over the frozen version. Bright plumage often appears muted. Both [Zhang et al. models](https://github.com/richzhang/colorization) ran locally without color hints.

### Captioning

| Model | BLEU-1 | BLEU-4 | ROUGE-L | METEOR | CIDEr | Distinct captions |
|---|---:|---:|---:|---:|---:|---:|
| LSTM greedy | 0.913 | 0.508 | 0.625 | 0.322 | 0.462 | 1,037 |
| LSTM beam | 0.919 | 0.667 | 0.751 | 0.398 | 0.782 | 116 |
| BLIP base | 0.296 | 0.059 | 0.311 | 0.123 | 0.059 | 716 |
| ViT-GPT2 | 0.459 | 0.076 | 0.328 | 0.142 | 0.033 | 961 |

The beam comparison uses five beams. Our LSTM learned the CUB description style. [BLIP](https://huggingface.co/Salesforce/blip-image-captioning-base) and [ViT-GPT2](https://huggingface.co/nlpconnect/vit-gpt2-image-captioning) ran without additional CUB training. Higher reference overlap can coexist with repetition. The LSTM beam decoder used its most frequent caption for 1,489 images.

## Repository map and checks

| Path | Contents |
|---|---|
| `bird_images/` | Five local examples for prediction |
| `configs/` and `benchmarks/` | Training settings and published classification references |
| `src/data/` and `src/models/` | Dataset preparation, transforms and architectures |
| `src/training/` | Training loops, losses and search |
| `src/evaluation/` and `src/visualization/` | Metrics, benchmarks, prediction grids and heatmaps |
| `src/cli.py` and `src/generate_captions.py` | Command line and caption decoding |
| `outputs/tuned/`, `outputs/gradcam/` and `outputs/benchmarking/` | Selected classifier results, explanations and comparison |
| `outputs/colorization/` and `outputs/captioning/` | Checkpoints, histories, evaluations, predictions and benchmarks |
| `outputs/mlflow.db` and `mlruns/` | Local experiment records and artifacts |
| `tests/` | Data, model, training, evaluation and inference checks |

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\mlflow.exe ui --backend-store-uri sqlite:///outputs/mlflow.db
```

Open [the local MLflow UI](http://127.0.0.1:5000) while the second command is running. Keep the run directories alongside the database because checkpoint tags point to files on disk.
