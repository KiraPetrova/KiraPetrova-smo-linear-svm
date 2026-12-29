# Reproducing the experiments

The report covers eleven numeric tasks, two five-fold evaluations, SMS filtering and synthetic timing trials. The release combines fifteen scripts into one solver and one experiment runner. Run commands from the repository root.

## Data bundled with scikit-learn

`python experiments.py` reproduces the seven holdout scores in the README and five Breast Cancer folds. Holdouts use an 80/20 split with seed 42. The cross-validation experiment uses shuffled KFold with the same seed. In each pairwise task the second class is positive. For Breast Cancer the positive class is benign.

## External data

The following data files are not distributed here. Place local inputs in `data/`, or pass `--data PATH`. Use the original row order and no header.

| Command | Input |
| --- | --- |
| `python experiments.py banknote` | `banknote.csv` from UCI Banknote Authentication, four numeric features and a 0/1 label. Includes five-fold evaluation. |
| `python experiments.py credit` | `credit.csv` from UCI Credit Approval, comma-separated with + and - labels. Rows containing ? are dropped. Categorical columns are encoded using the training split. |
| `python experiments.py haberman` | `haberman.csv` from UCI Haberman’s Survival, three features and a 1/2 label. Class 1 is positive. |
| `python experiments.py pima` | Fetches diabetes version 1 from OpenML. Requires an internet connection or a populated cache. |
| `python experiments.py sms` | `SMSSpamCollection.txt` with tab-separated ham/spam labels and messages. Uses the coursework Latin-1 encoding. |

The SMS experiment compares TF-IDF vocabulary limits of 500 and 1,000 terms. The original report recorded accuracy of 98.74% and 98.92% respectively, with spam recall unchanged at 91.95%. Those scores used a vocabulary fitted before splitting. A new run builds the vocabulary on training messages only.

## Reading the results

[Coursework holdouts](../results/coursework.csv) and [coursework folds](../results/coursework_folds.csv) preserve the figures from the original report. The initial holdout scripts standardised features before splitting, which exposed training to test-set statistics. The original cross-validation scripts already fitted each scaler inside its fold.

[Recomputed metrics](../results/offline.csv) use training-only preprocessing. All seven holdout accuracies agree with the report at its displayed precision. The external-data scores have not been independently reproduced in this release.

## Synthetic data

```bash
python experiments.py synthetic --repeats 1000
```

Each trial samples two equally sized Gaussian classes in five dimensions, centred at +2 and −2 in every coordinate. The runner reports mean solver time and update count for 100 and 1,000 observations. The default is ten trials for a quick check. Timings depend on hardware and convergence tolerance.
