import unittest

import numpy as np
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from experiments import transform
from smo import fit


class TestSMO(unittest.TestCase):
    def test_linear_solution(self):
        model = fit([[-2], [-1], [1], [2]], [-1, -1, 1, 1], C=2)
        np.testing.assert_allclose(model.weights, [1])
        self.assertAlmostEqual(model.bias, 0)
        np.testing.assert_array_equal(model.predict([[-1], [1]]), [-1, 1])

    def test_opposite_labels_same_point(self):
        model = fit([[1], [1]], [1, -1])
        np.testing.assert_allclose(model.alpha, [0.5, 0.5])
        self.assertEqual(model.bias, 0)

    def test_kkt_and_reference(self):
        X, y = load_iris(return_X_y=True)
        X = StandardScaler().fit_transform(X[y > 0])
        y = np.where(y[y > 0] == 2, 1, -1)
        model = fit(X, y)
        self.assertTrue(np.all((model.alpha >= 0) & (model.alpha <= 0.5)))
        self.assertAlmostEqual(model.alpha @ y, 0)
        np.testing.assert_allclose(model.weights, (model.alpha * y) @ X, atol=1e-8)
        self.assertLessEqual(model.gap, 1e-6)
        ref = SVC(kernel="linear", C=0.5, tol=1e-7).fit(X, y)
        np.testing.assert_allclose(X @ model.weights + model.bias,
                                   ref.decision_function(X), atol=1e-4)

    def test_training_statistics_only(self):
        train, test = transform([[0], [2]], [[101]], "example", None)
        np.testing.assert_allclose(test, [[100]])
        np.testing.assert_allclose(train, [[-1], [1]])

    def test_unseen_credit_category(self):
        import pandas as pd
        a, b = transform(pd.DataFrame({"x": ["a", "b"]}),
                         pd.DataFrame({"x": ["c"]}), "Credit Approval", None)
        self.assertEqual(a.shape[1], b.shape[1])

    def test_sms_vocabulary(self):
        a, b = transform(["orange apple", "yellow"], ["unseen"], "SMS", 500)
        self.assertEqual(a.shape[1], b.shape[1])
        self.assertEqual(b.sum(), 0)

    def test_invalid_labels(self):
        with self.assertRaises(ValueError):
            fit([[0], [1]], [0, 1])


if __name__ == "__main__":
    unittest.main()
