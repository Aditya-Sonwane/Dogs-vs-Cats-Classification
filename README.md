# 🐾 Dog or Cat?

Add a photo and find out whether it shows a dog or a cat. The app answers instantly, works with several
photos at once, and tells you when a photo contains neither.

![Dog or Cat app](docs/screenshot.png)

## Quick start

```bash
git clone https://github.com/Aditya-Sonwane/Dogs-vs-Cats-Classification.git
cd dogs-vs-cats-classifier
pip install -r requirements.txt
streamlit run app.py
```


## Results

Measured on **1,109 test photos that were never used for training or any model decision**.

| Metric | Value |
|---|---|
| Accuracy | **99.4%** (always guessing "dog" would score 67.5%) |
| Balanced accuracy | **99.5%** |
| ROC AUC | 0.9998 |
| Cats found correctly | 360 of 360 (100%) |
| Dogs found correctly | 742 of 749 (99.1%) |

The data has twice as many dogs as cats, so balanced accuracy and per-class recall are reported alongside
accuracy, and training uses class weights.

## Data

[Oxford-IIIT Pet dataset](https://www.robots.ox.ac.uk/~vgg/data/pets/) (Parkhi, Vedaldi, Zisserman and
Jawahar, *Cats and Dogs*, CVPR 2012, CC BY-SA 4.0): **7,390 photos** of 12 cat breeds (2,400 photos) and
25 dog breeds (4,990 photos). Split 70 / 15 / 15 into train / validation / test, stratified by breed.

```bash
pip install -r requirements-train.txt
python scripts/download_data.py        # fetches the photos into data/raw/ (about 770 MB)
python train.py                        # trains, diagnoses, exports (see below)
```


## Model

A frozen **MobileNetV2** pretrained on ImageNet turns each photo into 1,280 numbers, and a small
classifier (dense layer, dropout, weight decay, early stopping) is trained on top. Training uses
mirrored copies of every photo as augmentation. The model takes raw 224 × 224 RGB pixels, includes its
own preprocessing, and is exported to **ONNX** (10 MB) for fast, lightweight inference.

### Overfitting and underfitting

`train.py` trains six models and labels each one from its balanced accuracy on training photos versus
unseen validation photos:

- **underfit**: training balanced accuracy below 0.88 (cannot even fit the training photos)
- **overfit**: training minus validation balanced accuracy above 0.06 (memorises the training photos)

| Model | Train | Validation | Verdict |
|---|---|---|---|
| Tiny CNN (233 parameters) | 0.559 | 0.552 | **Underfit** |
| Plain CNN (1.1 M parameters) | 0.967 | 0.721 | **Overfit** |
| Regularised CNN (augmentation, batch-norm, dropout, weight decay, early stopping) | 0.904 | 0.824 | Overfit, but far better (gap 0.08 vs 0.25) |
| MobileNetV2 + linear head | 0.999 | 0.988 | OK |
| **MobileNetV2 + regularised MLP head (deployed)** | 1.000 | 0.990 | **OK** |
| MobileNetV2 + large unregularised head | 1.000 | 0.986 | OK |

![Learning curves](docs/learning_curves.png)

Only transfer-learning models that pass both checks are eligible for deployment, and the one with the
best validation score is exported. A CNN trained from scratch on 5,000 photos cannot reach the same
accuracy as pretrained features, which is why the deployed model is a transfer-learning one.

### "Is it even a cat or a dog?"

A binary classifier must answer "cat" or "dog" for any image. To avoid confident nonsense, the app
compares each photo's features with those of real training photos and answers "No cat or dog here" when
nothing similar exists. Tested on 126 crops of 22 non-pet images (rocket, coffee cup, text, ...), all
were caught, while 0.45% of genuine test photos were flagged by mistake.

## Limitations

- Other animals (rabbits, foxes, horses) can still be mistaken for a cat or a dog.
- The data is studio-quality pet photos. Very small pets in cluttered scenes, heavy occlusion or
  unusual angles are harder.
- The backbone is frozen. Fine-tuning its last layers on a GPU could squeeze out a little more accuracy.
- Photos with confidence below 75% are reported as "Not sure" instead of a firm answer.

## Project structure

```
├── app.py                   # Streamlit app
├── train.py                 # data, six models, diagnosis, ONNX export, test evaluation
├── src/
│   ├── config.py            # paths and constants
│   ├── imaging.py           # image loading (shared by training and the app)
│   ├── data.py              # photo discovery, labelling, splits, caching
│   ├── models.py            # the CNNs and the transfer-learning model
│   ├── guard.py             # "neither cat nor dog" check
│   └── predict.py           # ONNX inference
├── scripts/download_data.py
├── models/                  # dogs_vs_cats.onnx, guard.npz, metrics.json
├── samples/                 # example photos shown in the app
├── docs/                    # screenshot and learning curves
└── tests/
```

## Tests

```bash
pytest
```

