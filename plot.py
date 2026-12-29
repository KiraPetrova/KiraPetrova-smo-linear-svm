"""Illustrate the solver with two petal measurements from Iris."""
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler

from smo import fit


def plot():
    X, y = load_iris(return_X_y=True)
    X, y = X[y > 0, 2:], np.where(y[y > 0] == 2, 1, -1)
    scaler = StandardScaler().fit(X)
    model = fit(scaler.transform(X), y)
    x, z = np.meshgrid(np.linspace(2.6, 7.3, 250), np.linspace(.7, 2.85, 200))
    grid = scaler.transform(np.c_[x.ravel(), z.ravel()])
    scores = (grid @ model.weights + model.bias).reshape(x.shape)
    fig, ax = plt.subplots(figsize=(9, 5))
    fig.subplots_adjust(left=.1, right=.97, top=.79, bottom=.23)
    ax.contourf(x, z, scores, [-100, 0, 100], colors=["#edf8f7", "#fff3e7"])
    ax.contour(x, z, scores, [-1, 0, 1], colors="#25354b",
               linestyles=["--", "-", "--"], linewidths=[1, 1.8, 1])
    for label, colour, marker, name in [(-1, "#007b78", "o", "Versicolor"),
                                       (1, "#d25b17", "^", "Virginica")]:
        ax.scatter(*X[y == label].T, c=colour, marker=marker, s=42,
                   edgecolors="white", linewidths=.6, label=name)
    ax.scatter(*X[model.alpha > 1e-8].T, facecolors="none", edgecolors="#25354b",
               s=110, linewidths=1, label="Support vector")
    ax.set(xlabel="Petal length (cm)", ylabel="Petal width (cm)")
    ax.spines[:].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.20), ncol=3, frameon=False)
    fig.text(.10, .90, "Where the two Iris species overlap", size=18, weight="bold", color="#182e48")
    fig.text(.10, .84, "Linear SVM   /   C = 0.5     •     Solid line = decision boundary     •     Dashed lines = margins",
             color="#394e67")
    fig.savefig("results/iris.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    plot()
