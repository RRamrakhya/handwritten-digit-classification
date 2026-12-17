# Data

The real dataset is **not included** in this repository.

## Expected file

`data/digits.csv` (originally named `letters.csv`): 42,000 rows × 46 columns.

| Column | Meaning |
|---|---|
| `label` | the digit, 0-9 (class shares between 9.0% and 11.2%) |
| `pixel43` ... `pixel417` | 45 pixel intensities, 0-255, no missing values. The number is the pixel's position in the flattened 28×28 image (row-major) |

It looks like a reduced version of an MNIST-style digit dataset, but the original source was not recorded with the file and how the 45 pixels were selected is unknown. Check the licence of whatever source you use before redistributing it.

## Synthetic stand-in

```bash
python data/make_synthetic_data.py                    # 6,000 rows -> data/synthetic_digits.csv
python data/make_synthetic_data.py --rows 42000 --seed 1
```

Each pixel is drawn independently from per-class statistics (probability of being non-zero, and mean/std when it is) stored in `synthetic_params.json`. No real row is stored. Because pixels are independent the data is not a realistic image set: it only lets the notebook run, and accuracies on it are not comparable with the real results. The notebook uses it automatically when `data/digits.csv` is absent.
