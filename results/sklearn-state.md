# Fitted scikit-learn state

The two CPU controls refit numeric classifiers on the same [stratified Digits split](report.md): 1,347 training examples and 450 held out. This run used scikit-learn 1.9.1 and NumPy 2.5.5.

| Control | Runs | Distinct fitted-state hashes | Distinct probability hashes | Changed labels |
| --- | ---: | ---: | ---: | ---: |
| Random forest: workers 1, 2, -1, 1 | 4 | 1 | 1 | 0/450 |
| Histogram boosting: OpenMP 1 vs 2 | 6 | 1 | 1 | 0/450 |

The forest fingerprint includes class labels and each tree's fitted nodes and values. The booster fingerprint includes class labels, initial scores, numeric bin thresholds, and every stage's fitted nodes. Structured node fields are hashed by name, not via arbitrary padding bytes in memory. The controls compare probabilities separately. A regression test changes an internal field without changing any predictions and checks that the fitted-state fingerprint still changes.

Coverage is limited to the single-output numeric estimators in these controls. The booster adapter uses internals from the locked scikit-learn version; this is not a generic estimator serializer or a cross-version format.

```sh
uv run --locked python -m rundelta.experiment --sklearn-only --out results/raw/sklearn-state
```
