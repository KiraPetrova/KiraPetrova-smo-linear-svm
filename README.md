# A linear SVM from scratch

[Coursework report in English (PDF)](docs/report-en.pdf)

I implemented sequential minimal optimisation (SMO) in NumPy for my Numerical Methods coursework. The solver trains a soft-margin classifier by updating two coefficients at a time. [Read the implementation](smo.py) or [follow one update mathematically](docs/method.md).

**How much does the choice of classes matter?** On Iris, a linear boundary separated setosa from either of the other species on every test example. For versicolor versus virginica, it missed three of the twenty test examples.

![Iris petal measurements with a fitted separating line, margins and circled support vectors](results/iris.png)

*The illustration fits two features on all 100 versicolor and virginica samples. The test results below use all four features with a separate holdout.*

## Run the experiments

From the repository root, using Python 3.12 on macOS or Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python experiments.py
python -m unittest -v
python plot.py
```

The default experiment uses data included with scikit-learn. No separate dataset download is required after installation. Run `python experiments.py --output my_run.csv` to save a fresh set of scores.

## Results

| Binary task | Correct predictions | Test accuracy |
| --- | ---: | ---: |
| Iris · setosa vs versicolor | 20 / 20 | 100% |
| Iris · setosa vs virginica | 20 / 20 | 100% |
| Iris · versicolor vs virginica | 17 / 20 | 85% |
| Wine · classes 1 vs 2 | 26 / 26 | 100% |
| Wine · classes 1 vs 3 | 22 / 22 | 100% |
| Wine · classes 2 vs 3 | 24 / 24 | 100% |
| Breast Cancer Wisconsin (Diagnostic) | 110 / 114 | 96.49% |

The breast cancer dataset also gave **97.36% mean accuracy** across five shuffled folds. Each split uses a fresh scaler fitted on training rows only. A single error on a 20-example Iris test set changes accuracy by five percentage points, so these small tests give limited evidence about performance on new samples.

[Full metrics and update counts](results/offline.csv) · [Additional datasets and coursework results](docs/experiments.md)

## Implementation

- [smo.py](smo.py) selects a working pair, clips the step to the feasible interval and recovers the intercept.
- [experiments.py](experiments.py) runs holdout, cross-validation, text and synthetic experiments.
- [test_smo.py](test_smo.py) checks feasibility, duplicate points and preprocessing. One test compares decision scores against a linear scikit-learn SVC.
- [plot.py](plot.py) regenerates the figure above.

Kira Petrova · Numerical Methods · Saint Petersburg State University of Economics · 2026
