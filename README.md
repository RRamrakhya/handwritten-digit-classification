# Handwritten Digit Classification: KNN vs Neural Network

A supervised-learning project that classifies handwritten digits and compares a **K-Nearest Neighbors (KNN)** baseline with a **feed-forward Neural Network**. The motivating use case is educational: a school wants a way to flag students who may benefit from **motor-skill interventions** based on how legibly they write numbers.

## Table of contents
[At a glance](#at-a-glance) · [Problem](#problem-and-use-case) · [Data](#data) · [Approach](#approach) · [Results](#results) · [How to read the results](#how-to-read-the-results) · [Repository structure](#repository-structure) · [Run it](#run-it) · [Limitations](#limitations-and-next-steps) · [Glossary](#glossary)

## At a glance
| | |
|---|---|
| **Task** | Multiclass classification (digits 0-9) |
| **Samples / features** | 42,000 samples, 46 feature columns plus a label column |
| **Split** | 80 : 20 train / test |
| **Models** | KNN (tuned with GridSearchCV) and a two-hidden-layer Neural Network |
| **Best model** | Neural Network, **69.56%** accuracy (KNN: 66.65%) |
| **Tools** | Python, pandas, NumPy, scikit-learn, TensorFlow/Keras, matplotlib, seaborn |

## Problem and use case
Teachers can often see difficulty with fine motor control in handwriting. The question explored here is narrower and measurable: **how well can predictive models recognise handwritten digits from the supplied features?** A model that reads children's digits reliably could become one input to a screening workflow, while digits it consistently confuses point to the shapes that are hardest to write or hardest to read.

## Data
- 42,000 labelled samples; 46 feature columns; the `label` column is the target.
- The dataset is **not redistributed** in this repository. See `data/README.md` for the expected file name and placement.

## Approach
1. **Preprocessing.** Load the data, separate the label (target) from the features, and apply an **80:20 train-test split** so models are judged on samples they never saw.
2. **Baseline: KNN.** A simple, interpretable classifier. Hyperparameters were tuned with **GridSearchCV**, giving `n_neighbors = 15` with `weights = "distance"` (closer neighbours count more).
3. **Neural Network.** A feed-forward network with **two hidden layers**, **dropout** regularisation and a **learning-rate scheduler** to reduce overfitting and stabilise training.
4. **Evaluation.** Accuracy, precision, recall and F1-score overall and per digit, plus classification reports and **confusion matrices** to see which digits are confused with which.

## Results
As reported in the project report and notebook:

| Model | Accuracy | Strengths | Weaknesses |
|---|---|---|---|
| KNN (`k=15`, distance-weighted) | **66.65%** | Precision high for well-defined digits (0: 84%, 1: 77%); recall high for 1 (96%) and 6 (88%) | Struggles with overlapping classes: precision 46% for 9; recall 52% for 4 and 48% for 9 |
| Neural Network | **69.56%** | Better precision for 0 (87%) and 1 (83%); better recall for harder digits such as 4 (57%) and 8 (56%) | Still weak on 7 and 9 (precision 48%); needs more compute and is sensitive to hyperparameters |

**Conclusion.** The Neural Network outperformed KNN on accuracy, precision, recall and F1, with the clearest gains on complex digits (such as 8 and 9). KNN remains a fast, interpretable baseline.

## How to read the results
- **The gap is modest.** 69.56% vs 66.65% is about 2.9 percentage points on a single split. Without repeated splits or a significance test it indicates a trend, not a certainty.
- **Per-digit behaviour matters more than the headline.** Both models do well on distinctive digits (0, 1, 6) and poorly on 4, 7, 8 and 9. Look at the confusion matrices in the notebook for which pairs are confused.
- **Absolute accuracy is low compared with published benchmarks on raw digit images**, where simple models routinely exceed 95%. That points to the 46-feature representation limiting performance rather than to the algorithms, so the comparison is best read as *relative* (which model copes better with this representation).

## Repository structure
```
├── notebooks/handwritten_digit_classification.ipynb   # preprocessing, KNN, Neural Network, evaluation
├── reports/handwritten_digit_classification_report.docx  # full written report
├── data/README.md                                     # where to place the (non-redistributed) dataset
├── tests/test_repo_integrity.py                       # checks notebook format, README links, required files
├── requirements.txt
└── .github/workflows/ci.yml
```
Links: [notebook](notebooks/handwritten_digit_classification.ipynb) · [report](reports/handwritten_digit_classification_report.docx)

## Run it
```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
# place the dataset as described in data/README.md, then:
jupyter notebook notebooks/handwritten_digit_classification.ipynb
```
Integrity checks (no ML libraries needed): `python -m unittest discover -s tests -t . -v`

## Limitations and next steps
- A digit classifier is **not** a motor-skill assessment. Using it to flag students would need validation against actual motor-skill outcomes, and attention to the cost of false positives for children.
- Add k-fold cross-validation and confidence intervals to firm up the model comparison.
- Try richer inputs (raw pixel images with a convolutional network) to test whether the representation is the bottleneck.
- Report class-wise confusion for the most-confused digit pairs and consider data augmentation for them.

## Glossary
**KNN:** classifies a sample by the labels of its nearest training samples. **GridSearchCV:** exhaustive hyperparameter search with cross-validation. **Dropout:** randomly disabling neurons during training to reduce overfitting. **Learning-rate scheduler:** lowers the learning rate as training progresses. **Precision / recall / F1:** correctness of predictions for a class / share of the class found / their harmonic mean. **Confusion matrix:** table of true vs predicted classes.

## License and attribution
Copyright © 2026 Kareena Ramrakhya. All rights reserved; see `LICENSE`. Published for portfolio review. Datasets are not redistributed. Security contact: see `SECURITY.md`.
