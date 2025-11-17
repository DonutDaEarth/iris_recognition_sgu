# Lightweight Iris Recognition with Transfer Learning

This project implements an end-to-end **iris recognition** prototype inspired by the open-source work in [mvjq/IrisRecognition](https://github.com/mvjq/IrisRecognition) and recent lightweight inference ideas from [worldcoin/open-iris](https://github.com/worldcoin/open-iris). It demonstrates how to:

- Pull a small, class-balanced subset of the CASIA-IrisV1 dataset that is mirrored inside the mvjq/IrisRecognition GitHub repository (purely for academic use).
- Build a modern transfer-learning classifier (MobileNetV3-Small) that can distinguish iris images for multiple enrolled subjects.
- Explain the full workflow in a Jupyter Notebook with visualizations, metrics, and sanity-check predictions.

> **Academic use only:** The CASIA images remain the property of the Institute of Automation, Chinese Academy of Sciences. This repo downloads a handful of samples directly from the public mirror in `mvjq/IrisRecognition` for educational experimentation. Do not redistribute those images.

## Repository layout

```
├── data/                  # Dataset cache (created on first run)
├── notebooks/
│   └── iris_recognition_transfer_learning.ipynb
├── scripts/
│   └── train.py           # CLI entry point mirroring the notebook flow
├── src/
│   ├── __init__.py
│   ├── data_utils.py      # Download helpers + PyTorch dataloaders
│   └── train_utils.py     # Model creation, training loops, metrics
├── README.md
└── requirements.txt
```

## Quickstart

1. **Create a fresh Python environment** (recommended):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

2. **Install dependencies** (CPU-only PyTorch wheels will be used automatically):

```powershell
pip install -r requirements.txt
```

3. **Train the model via the helper script** (downloads ~60 images on first run):

```powershell
python .\scripts\train.py --subjects 6 --shots 4 --epochs 4 --batch-size 8
```

> The CASIA mirror occasionally lacks a few shots, so you may see `WARNING: Missing sample ... (status 404)`. The downloader simply skips those paths and keeps the rest of the subset balanced.

4. **Open the notebook** `notebooks/iris_recognition_transfer_learning.ipynb` to read the narrative explanation, visualizations, and experiment logs. Every section is self-contained and can be executed top-to-bottom.

## Notebook contents

1. **Project motivation & literature link** – how this work extends mvjq/IrisRecognition.
2. **Data collection cell** – pulls a configurable CASIA subset with metadata tracking.
3. **Exploratory visuals** – per-subject montage, channel histograms, and class balance charts.
4. **Training loop** – MobileNetV3 fine-tuning with live metrics.
5. **Evaluation** – classification report, confusion matrix heatmap, and sample predictions.
6. **Takeaways & next steps** – recommendations for scaling to production or fingerprint modality.

## Reusing the pipeline

- Swap `subjects` and `shots` in either the script or notebook to scale up/down the dataset.
- Replace `MobileNetV3` with any other backbone provided by `torchvision.models`.
- Point `CASIA_BASE_URL` in `src/data_utils.py` to a different GitHub mirror (e.g., your private fork) if you maintain your own curated subset.

## Example run

Using the command above on CPU with six CASIA subjects (about seven images per class) produced the following summary:

| Metric                        | Value       |
| ----------------------------- | ----------- |
| Training loss / acc (epoch 4) | 1.43 / 0.83 |
| Validation loss / acc         | 1.93 / 0.00 |
| Test accuracy                 | 0.17        |

With so few samples and no iris segmentation, validation accuracy can be noisy. Increasing `subjects`, `shots`, or training epochs will generally improve performance, though overfitting happens quickly—track the provided loss curves to decide when to stop.

## Attribution

- **Dataset:** CASIA-Iris Image Database (Institute of Automation, Chinese Academy of Sciences). Sample files are accessed through [mvjq/IrisRecognition](https://github.com/mvjq/IrisRecognition).
- **Model inspiration:** [worldcoin/open-iris](https://github.com/worldcoin/open-iris) demonstrates production-ready lightweight iris inference.
- **Libraries:** PyTorch, Torchvision, scikit-learn, pandas, matplotlib, seaborn.

Feel free to fork this project and extend it with additional biometric modalities (fingerprint, palm-vein, etc.) or more advanced iris segmentation networks.
