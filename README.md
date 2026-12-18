# Smoking scene classification

A collaborative computer vision experiment comparing convolutional networks and transfer learning on images labeled for visible smoking activity. An image label describes a scene. It cannot establish someone’s habits or health.

## What is in the split?

| Split | notsmoking | smoking | Total |
|---|---:|---:|---:|
| Training | 358 | 358 | 716 |
| Validation | 90 | 90 | 180 |
| Testing | 112 | 112 | 224 |
| **Total** | **560** | **560** | **1,120** |

**Zero identical files crossed splits** in the local snapshot. This check compares SHA-256 hashes of file bytes. Crops, re-encodings, similar backgrounds and repeat appearances of the same person can still bias evaluation.

```mermaid
flowchart LR
 A[Local files] --> B[Audit labels and hashes]
 B --> C[Dataset and transforms]
 C --> D[CNN baselines]
 C --> E[Pretrained backbones]
 D --> F[Validation and error analysis]
 E --> F
```

## Reproduce the audit

Obtain the [original dataset](https://www.kaggle.com/datasets/sujaykapadnis/smoking) under its terms. Keep the three split directories directly beneath Dataset. Each directory contains images named smoking_*.jpg or notsmoking_*.jpg. The script runs with Python 3.10+ and its standard library.

```sh
python3 audit_data.py ./Dataset
```

The command prints aggregate counts only. Images, weights, private notebook links and training logs are excluded.

## Training code

| File | Purpose |
|---|---|
| [DatasetMaker.py](DatasetMaker.py) | Filename labels, augmentation and datasets |
| [ModelBuilder.py](ModelBuilder.py) | CNN, AlexNet, ResNet, VGG and Swin model selection |
| [Trainer.py](Trainer.py) | Optimization and metrics |
| [ErrorAnalysisUtils.py](ErrorAnalysisUtils.py) | Diagnostic plots |

Use a separate Python 3.10 environment for the archived training stack. Review [requirements.txt](requirements.txt) and choose compatible PyTorch and torchvision builds for the machine. The original training entry point uses MLflow, Ray and OmegaConf. Example after dependency installation:

```sh
python Main.py --model vanilla_cnn --epoch 1 --batch 8
```

The split audit and source syntax were checked. Training was not repeated. Before reporting performance, verify normalization, check near-duplicates and compare per-class precision, recall and macro F1 on a held-out test set. Do not use this experiment for individual screening, identification or surveillance.

**Co-author** [Muhammad Rizky Yusfian Yusuf](https://github.com/rizkyyusfian) · [Collaborators and source](SOURCE.md) · [License scope](LICENSE.md)
