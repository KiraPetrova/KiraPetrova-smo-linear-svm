"""Run individual experiments from the project root."""
import argparse
import csv
from itertools import combinations
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn import datasets
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.model_selection import KFold, train_test_split
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from smo import fit


def offline():
    data = datasets.load_breast_cancer()
    yield "Breast Cancer", data.data, data.target
    for name, data in [("Iris", datasets.load_iris()), ("Wine", datasets.load_wine())]:
        for i, j in combinations(range(3), 2):
            mask = np.isin(data.target, [i, j])
            labels = data.target_names if name == "Iris" else ["1", "2", "3"]
            task = f"{name} / {labels[i]} vs {labels[j]}"
            yield task, data.data[mask], data.target[mask] == j


def external(name, folder):
    import pandas as pd
    if name == "pima":
        data = datasets.fetch_openml("diabetes", version=1, as_frame=False)
        return "Pima Indians Diabetes", data.data, data.target == "tested_positive"
    if name == "sms":
        data = pd.read_csv(folder / "SMSSpamCollection.txt", sep="\t", header=None,
                           quoting=csv.QUOTE_NONE, encoding="latin-1")
        return "SMS spam", data[1].to_numpy(), (data[0] == "spam").to_numpy()
    df = pd.read_csv(folder / f"{name}.csv", header=None, na_values="?").dropna()
    X, y = df.iloc[:, :-1], df.iloc[:, -1]
    if name == "credit":
        return "Credit Approval", X, (y == "+").to_numpy()
    title = "Banknote Authentication" if name == "banknote" else "Haberman's Survival"
    return title, X.to_numpy(), (y == 1).to_numpy()


def transform(train, test, task, vocab):
    if vocab:
        vectorizer = TfidfVectorizer(max_features=vocab, stop_words="english",
                                     token_pattern=r"(?u)\b[a-zA-Z]{3,}\b")
        return vectorizer.fit_transform(train).toarray(), vectorizer.transform(test).toarray()
    if task == "Credit Approval":
        import pandas as pd
        train = pd.get_dummies(train, dtype=float)
        test = pd.get_dummies(test, dtype=float).reindex(columns=train.columns, fill_value=0)
        train, test = train.to_numpy(float), test.to_numpy(float)
    scaler = StandardScaler()
    return scaler.fit_transform(train), scaler.transform(test)


def evaluate(task, X, y, folds=False, vocab=None):
    y = np.where(y, 1, -1)
    if folds:
        splits = KFold(5, shuffle=True, random_state=42).split(y)
    else:
        splits = [train_test_split(np.arange(len(y)), test_size=0.2, random_state=42)]
    for k, (a, b) in enumerate(splits, 1):
        train, test = (X.iloc[a], X.iloc[b]) if hasattr(X, "iloc") else (X[a], X[b])
        train, test = transform(train, test, task, vocab)
        model = fit(train, y[a])
        pred = model.predict(test)
        scores = precision_recall_fscore_support(y[b], pred, average="binary", zero_division=0)
        yield [task, k if folds else "holdout", len(b), model.steps,
               *[f"{v:.6f}" for v in (accuracy_score(y[b], pred), *scores[:3])]]


def synthetic(repeats):
    for n in (100, 1000):
        rng = np.random.RandomState(42)
        y = np.repeat([1, -1], n // 2)
        stats = []
        for _ in range(repeats):
            X = rng.randn(n, 5) + 2 * y[:, None]
            start = perf_counter()
            model = fit(X, y)
            stats.append([model.steps, perf_counter() - start])
        steps, seconds = np.mean(stats, axis=0)
        print(f"{n} samples, {repeats} trials: {steps:.2f} updates, {seconds:.6f} s on average")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", nargs="?", default="offline",
                        choices=["offline", "synthetic", "banknote", "credit", "haberman", "pima", "sms"])
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    if args.task == "synthetic":
        return synthetic(args.repeats)
    rows = [["task", "split", "test_size", "updates", "accuracy", "precision", "recall", "f1"]]
    tasks = offline() if args.task == "offline" else [external(args.task, args.data)]
    for task, X, y in tasks:
        if args.task == "sms":
            for size in (500, 1000):
                rows.extend(evaluate(f"SMS spam ({size})", X, y, vocab=size))
        else:
            rows.extend(evaluate(task, X, y))
            if task in ("Breast Cancer", "Banknote Authentication"):
                rows.extend(evaluate(task, X, y, folds=True))
    for row in rows:
        print("  ".join(map(str, row)))
    if args.output:
        with args.output.open("w", newline="") as out:
            csv.writer(out).writerows(rows)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
