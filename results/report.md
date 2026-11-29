# RunDelta CPU baseline

Digits dataset, stratified 75%/25% split (seed 2026), 1,347 training examples and 450 held out. All MLP runs use two hidden layers, eight epochs, and Adam. In each thread comparison only the Torch thread count changes. The width and batch grid tests where the effect appears without identifying a specific kernel.

Hash counts are distinct model / optimizer / RNG fingerprints, or fitted state / probabilities for scikit-learn. Delta and label changes are the largest observed against the first run in that row. Accuracy is a range across runs.

| Experiment | Runs | Distinct hashes | Max absolute delta | Changed labels | Accuracy |
| --- | ---: | --- | ---: | ---: | ---: |
| Fixed settings | 5 | 1 / 1 / 1 | 0.00e+00 | 0 | 0.940-0.940 |
| Threads 1 vs 2, width 128, batch 64 | 6 | 2 / 2 / 1 | 2.98e-07 | 0 | 0.940-0.940 |
| Threads 1 vs 2, width 128, batch 512 | 6 | 2 / 2 / 1 | 4.47e-08 | 0 | 0.884-0.884 |
| Threads 1 vs 2, width 1024, batch 64 | 6 | 2 / 2 / 1 | 3.42e-06 | 0 | 0.947-0.947 |
| Threads 1 vs 2, width 1024, batch 512 | 6 | 2 / 2 / 1 | 4.82e-07 | 0 | 0.962-0.962 |
| Fixed settings, width 1024, batch 512 | 4 | 1 / 1 / 1 | 0.00e+00 | 0 | 0.962-0.962 |
| OMP 1 vs 2, Torch threads fixed at 2 | 6 | 1 / 1 / 1 | 0.00e+00 | 0 | 0.940-0.940 |
| FP32 vs FP64, same initial numeric weights | 2 | 2 / 2 / 1 | 7.11e-06 | 0 | 0.940-0.940 |
| Deterministic algorithms on vs off | 6 | 1 / 1 / 1 | 0.00e+00 | 0 | 0.940-0.940 |
| Seeded NumPy shuffle | 3 | 1 / 1 / 1 | 0.00e+00 | 0 | 0.933-0.933 |
| Unseeded NumPy shuffle | 6 | 6 / 6 / 6 | 2.97e-01 | 18 | 0.929-0.962 |
| Different seeds (0 through 9) | 10 | 10 / 10 / 10 | 6.80e-01 | 29 | 0.929-0.951 |
| Random forest workers 1, 2, -1, 1 | 4 | 1 / 1 | 0.00e+00 | 0 | 0.971-0.971 |
| HistGradientBoosting OMP 1 vs 2 | 6 | 1 / 1 | 0.00e+00 | 0 | 0.951-0.951 |
