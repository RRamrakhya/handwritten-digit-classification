# Handwritten digit classification: KNN vs a neural network

Comparison of a tuned **K-Nearest Neighbors** baseline and a small **feed-forward neural network** on 42,000 labelled digit images, each reduced to **45 pixel intensities** (out of the 784 pixels in a 28×28 image), with per-digit evaluation.

| | |
|---|---|
| **Task** | 10-class classification (digits 0-9) |
| **Data** | 42,000 rows: `label` + 45 pixel columns; 80/20 train/test split (33,600 / 8,400) |
| **Models** | KNN (`n_neighbors=15`, distance weighting, chosen by grid search) and a 256-128 dense network with dropout |
| **Result** | Neural network **69.46%** accuracy vs KNN **66.64%** (always guessing the most common digit gives 11.2%) |
| **Tools** | Python, pandas, scikit-learn, TensorFlow/Keras, matplotlib, seaborn |

## Results

| Model | Accuracy | Macro F1 |
|---|---|---|
| KNN | 66.64% | 0.660 |
| Neural network | 69.46% | 0.691 |

The neural network is right on 708 test images where KNN is wrong, and KNN is right on 471 where the network is wrong (exact paired test, p ≈ 5e-12).

Per digit, both models do best on **0, 1 and 6** (F1 0.85-0.89) and worst on **9** (F1 0.47), **7** and **8** (0.53-0.59). The network's gains are largest for digits **4** (F1 +0.06) and **7** (+0.05); for **9** it is level with KNN (0.47 vs 0.47) and for **8** it is about the same (+0.01). The full per-digit table and both confusion matrices are in the notebook.

## How to read this

- **Only 45 of 784 pixels are available**, so absolute accuracy is limited for both models. The comparison is relative.
- This is one train/test split and one training run of the network. The paired test shows the gap is unlikely to be chance for this split, but not how much the network's result moves between seeds or splits.
- Inputs to the network are raw 0-255 values; rescaling to 0-1 is an obvious next step.
- A digit classifier is not a motor-skill assessment. The project was framed around identifying students who may need motor-skill support from their handwriting, but the data is not children's handwriting and nothing here is validated against motor-skill outcomes, so that use case is a motivation, not a result.

## Repository

```
├── notebooks/handwritten_digit_classification.ipynb   # full analysis with outputs
├── reports/handwritten_digit_classification_report.pdf  # original written report
├── data/                                              # see data/README.md
├── tests/test_synthetic_data.py
├── requirements.txt
└── .github/workflows/ci.yml
```

## Run it

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt jupyterlab
jupyter lab notebooks/handwritten_digit_classification.ipynb
```

The original dataset is not included. Without it, the notebook automatically uses a **synthetic** stand-in (see `data/README.md`), so it runs end to end but its numbers will differ from those above. To use real data, put it at `data/digits.csv`.

Tests: `python -m unittest discover -s tests -v`. CI also executes the notebook on synthetic data.

## Notes on this version

Numbers above come from a clean re-run (Python 3.12, versions pinned in `requirements.txt`) and differ marginally from the original report (KNN 66.65%, network 69.56%) because of library versions and the network's random initialisation. Fixed in this version: a variable that was never defined in the notebook's comparison cell, a hard-coded local data path, and two claims in the original write-up that the outputs do not support (that the network clearly improved on digit 9, and that the data had "46 features": it has 45 pixel features plus the label). The written report is the original and still contains the original figures and the deployment recommendation.

Author: Kareena Ramrakhya · [github.com/RRamrakhya](https://github.com/RRamrakhya)
