# Gastrointestinal disease classification on Kvasir v1

Term project for **CC511 / ECE5406 Introduction to Artificial Intelligence** (AASTMT, Fall 2026/2027).

**Team:** Karim Magdy, Omar Anwar, Ibrahim Shams, Yassin Halwag

We classify endoscopy images into 8 classes with two models:

| Model | Type | Parameters |
|---|---|---|
| A: EndoVLM image encoder (ViT-B/16) | transfer learning (pretrained on endoscopy images), all layers fine-tuned | 85.7 M |
| B: Custom CNN | hand-crafted, trained from zero | 1.7 M |

## Results

<!-- RESULTS -->
Test set: 609 images that were not used for any decision.

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Model A: EndoVLM, baseline | 93.6 % | 94.0 % | 93.5 % | 93.6 % |
| Model A: EndoVLM, final | 95.9 % | 95.9 % | 96.0 % | 95.9 % |
| Model B: custom CNN, baseline | 84.6 % | 84.7 % | 84.7 % | 84.5 % |
| Model B: custom CNN, final | 89.8 % | 89.9 % | 89.8 % | 89.7 % |

**Bonus step: data augmentation**, mean over three random seeds:

| Model | Version | Validation accuracy | Test accuracy |
|---|---|---|---|
| EndoVLM | baseline | 92.3 % | 94.0 % |
| EndoVLM | augment | 94.5 % | 96.0 % |
| Custom CNN | baseline | 86.3 % | 85.1 % |
| Custom CNN | augment | 83.7 % | 82.5 % |
| Custom CNN | baseline (100 epochs) | 86.2 % | 86.1 % |
| Custom CNN | augment (100 epochs) | 88.5 % | 88.8 % |

**5-fold cross-validation:**

| Model | Version | Mean accuracy | Standard deviation |
|---|---|---|---|
| EndoVLM | baseline | 93.4 % | 1.2 points |
| EndoVLM | augment | 94.4 % | 0.7 points |
| Custom CNN | baseline | 85.7 % | 1.8 points |
| Custom CNN | baseline (100 epochs) | 87.3 % | 0.9 points |
| Custom CNN | augment (100 epochs) | 88.2 % | 0.9 points |

## What is special in this project

* **No leakage between splits.** 115 ulcerative-colitis images are frames of only 5 videos, and some files are duplicates.
  Such images always stay in the same split.
* **Data augmentation (bonus).** Flips, rotation, zoom, shift and light changes; no hue change, because colour is diagnostic.
* **Clean comparison.** Learning rate, batch size, epochs and early stopping are tested for both models. The effect of augmentation is
  measured with three seeds and with 5-fold cross-validation.

## Run it

1. Download `kvasir-dataset.zip` (version 1) from <https://datasets.simula.no/kvasir/> and unzip it next to this folder:

   ```
   AI/
   ├── kvasir-dataset/kvasir-dataset/<8 class folders>
   ├── pretrained/endovlm/endovlm_vitb16.pth      <- step 2, only needed for new training
   └── kvasir-gi-classification/                  <- this repository
   ```

   For another location, set the environment variable `KVASIR_DIR`.

2. Only if you want to train Model A yourself: download `endovlm_vitb16.pth` (895 MB) from
   <https://huggingface.co/Scatteredrain/EndoVLM>. The weights are covered by Meta's **DINOv3 License**; read it before you download them.
   This repository contains neither the original nor the fine-tuned weights.

3. Install the packages (Python 3.12, NVIDIA GPU recommended; we used a laptop RTX 3050 with 6 GB):

   ```
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
   pip install -r requirements.txt
   ```

4. Open [notebooks/kvasir_classification.ipynb](notebooks/kvasir_classification.ipynb). It explains every step and shows all results.

The finished runs (settings, training history, predictions) are stored in `results/runs`, so the tables and curves are rebuilt without training.
To repeat the experiments, delete `results/runs` and run:

```
python -m src.data
python -m src.experiments --model endovlm --stage tuning          # then: --stage bonus, --stage cv
python -m src.experiments --model cnn --stage tuning              # then: --stage bonus, --stage cv
```

## Files

| File | Content |
|---|---|
| `src/config.py` | paths, class names, constants |
| `src/data.py` | image index, duplicate groups, splits, resizing, image cache |
| `src/augment.py` | bonus: data augmentation on the GPU |
| `src/models.py` | the two models |
| `src/train.py` | training loop, early stopping, saving of runs |
| `src/experiments.py` | hyperparameter, bonus and cross-validation runs |
| `src/evaluate.py` | accuracy, precision, recall, F1 |
| `src/analysis.py` | result tables |
| `src/plots.py` | all figures |

## Dataset and pretrained weights

* K. Pogorelov et al., *Kvasir: A Multi-Class Image Dataset for Computer Aided Gastrointestinal Disease Detection*, MMSys 2017,
  [doi:10.1145/3083187.3083212](https://doi.org/10.1145/3083187.3083212). The dataset is not included in this repository; only a few example images appear in the figures and in the notebook.
* Z. Yi et al., *EndoVLM: An Endoscopy Vision-Language Pre-training Model via Anatomy-Guided Sparsity and Progressive Alignment*, 2026,
  [arXiv:2608.04472](https://arxiv.org/abs/2608.04472). This project uses DINO Materials under the DINOv3 License.

This is a student project. It is not a medical device and must not be used for diagnosis.
