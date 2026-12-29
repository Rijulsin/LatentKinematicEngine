# Latent Kinematic Engine (LKE)

The Latent Kinematic Engine (LKE) is a query-addressed associative memory architecture for temporal grounding and moment retrieval in untrimmed video. Given a natural-language query, it localises the matching moment in a video clip.

This repository contains the training, evaluation and demo code developed for the MSc dissertation *Token-VLM: Latent Kinematic Grounding and Disentanglement for Video Retrieval* (University of Liverpool, 2026). The model moves beyond action-centric classification to an episodic retrieval framework: noun and verb components of the query are disentangled with spaCy, encoded separately with a frozen CLIP text encoder, and used to gate a temporal transformer with an associative memory module.

## Results

On Charades-STA moment retrieval, Token-VLM (LKE) achieves **45.30% R@1 at IoU 0.5**, with under 30 million trainable parameters.

## Features

- **Kinematic grounding:** 1D and spatial-temporal LKE architectures for precise event localisation
- **Associative memory:** episodic memory retrieval with cross-event contextualisation and orthogonal latent disentanglement
- **Zero-shot transfer:** built-in evaluation pipelines for ActivityNet Captions and MSR-VTT
- **Interactive UI:** a Flask web app (`UI/app.py`) for real-time inference and visualisation of temporal grounding predictions
- **Centralised configuration:** a YAML-based configuration system (`config.yaml`) for datasets, checkpoints and extracted features

## Repository structure

```
.
├── config.yaml            # Centralised configuration for data, features and model paths
├── src/                   # Core architecture modules
│   ├── model_lke_assoc.py     # LKE with associative gating and episodic memory
│   ├── model_spatial_lke.py   # Spatial-temporal LKE variant
│   ├── model_sta.py           # Spatial-temporal attention baselines
│   └── data_loader_*.py       # Dataset loaders (Charades-STA, ActivityNet, spatial)
├── scripts/
│   ├── training/          # Training scripts (Charades-STA, ActivityNet, MSR-VTT, sweep)
│   └── evaluation/        # Evaluation: benchmark, zero-shot and interactive scripts
├── UI/                    # Web interface for interactive grounding
│   ├── app.py
│   ├── templates/
│   └── static/
├── data/                  # Placeholder for dataset annotations (.csv, .txt, .json)
├── features/              # Placeholder for extracted video/text features (CLIP)
└── checkpoints/           # Directory for saved PyTorch model weights (.pt)
```

## Installation

1. Clone the repository:
```bash
git clone https://github.com/Rijulsin/LatentKinematicEngine.git
cd LatentKinematicEngine
```

2. Install the required dependencies (also listed in `requirements.txt`):
```bash
pip install -r requirements.txt
```

3. Download the spaCy language model used for kinematic disentanglement:
```bash
python -m spacy download en_core_web_sm
```

## Configuration

Paths to datasets, features and checkpoints are managed through `config.yaml`. Before running training or evaluation, place the data in the corresponding directories or update `config.yaml` to point to your paths.

Example:
```yaml
paths:
  train_txt: "./data/charades_sta/charades_sta_train.txt"
  test_txt: "./data/charades_sta/charades_sta_test.txt"
  feat_dir_32f: "./features/clip_features_32f_db"
  model_lke_assoc: "./checkpoints/best_charades_sta_lke_assoc_model.pt"
  save_dir: "./checkpoints"
```

## Usage

### Training

Train the associative LKE model on Charades-STA:
```bash
python scripts/training/train_charades_lke_assoc.py
```

Training uses a frozen CLIP ViT-B/32 text encoder, a 90/10 train/validation split (fixed seed 42), and AdamW (lr 1e-4) with a constant-then-cosine schedule. The best checkpoint is kept on validation loss.

### Evaluation

```bash
python scripts/evaluation/test_charades_lke_assoc.py      # R@1 at IoU 0.5/0.7, discrete and continuous mIoU
python scripts/evaluation/test_charades_zeroshot_clip.py  # zero-shot CLIP baseline
python scripts/evaluation/test_msrvtt_lke_assoc.py        # MSR-VTT zero-shot transfer
```

### Interactive web UI

Place a trained `.pt` checkpoint in the configured directory, then:
```bash
python UI/app.py
```
The server starts at `http://localhost:5000`.

## Datasets and features

The repository expects pre-extracted features (OpenAI CLIP ViT-B/32) saved as PyTorch tensors (`.pt`). Supported benchmarks:

- Charades-STA
- ActivityNet Captions
- MSR-VTT (zero-shot)

Place annotation files in `data/` and feature tensors in `features/` per `config.yaml`.

### Download pre-processed data and weights

Pre-extracted 1D Charades-STA features (32-frame), dataset annotations and pre-trained LKE weights are available in this **[Google Drive folder](https://drive.google.com/drive/folders/1lIg4uge4qLwtqk_KQTKftN_5S0Kj2omE?usp=sharing)**. Unzip into `data/`, `features/` and `checkpoints/` before running evaluation or the web UI.
