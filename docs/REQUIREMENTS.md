# Requirements check

Source: *COM404 Projects 2026-2027* (assignment PDF). Student and code were matched on page 5 (row 22, رافع اركان وهيب محمد الدليمي, CV-030) and on page 18 (brief).

| Requirement | Page | Where | How it is checked |
| --- | ---: | --- | --- |
| Fashion-MNIST, 10 000 images | 18 | `src/prepare_data.py` | MD5 sums, `results/dataset_summary.json`, tests |
| Labels only for evaluation | 18 | separate `labels.npz`, opened by `evaluate.py` and `demo.py` for scores | test on `train.py` |
| k-means on pixels, PCA (10, 50, 100) and HOG | 18 | `src/features.py`, `src/model.py`, `src/train.py` | solved lecture examples, scikit-learn |
| Purity and adjusted Rand index | 18 | `src/metrics.py` | hand example, scikit-learn |
| Inspect the cluster centres | 18 | `results/cluster_centres.png` | figure |
| Table of purity / ARI per representation | 18 | README, report, `results/main_table.csv` | test compares README and CSV |
| Cluster centres as images | 18 | report figure 1, `results/cluster_centres.png` | figure |
| Classes that are always mixed, and why | 18 | report section 5, `results/class_mixing.csv`, `why` in `results/summary.json` | mixing score, merge cost and split gain |
| Repository name, structure, README content | 3 | this repository | read against the list |
| Download script, no dataset in git, nothing over 50 MB | 3 | `data/download_data.py`, `.gitignore` | `git ls-files` |
| Fixed seeds | 3 | `src/config.py` | second full run gives the same scores |
| Baseline and parameter study | 2 | raw pixels and random groups; `results/parameter_study.csv` | report section 4 |
| Report: at most 2 pages, 11 pt, A4, given sections | 3 | `report/report.pdf` | `make_report.py` stops above 2 pages |
| Runs from a fresh clone | 2, 4 | README commands | done in a new folder |
| AI help and reused code cited | 4 | README, last section | |
| Commits on at least 4 different days | 2, 3 | git history | not met: the work was done on 23 December 2026 |
| Deadline 18 December 2026 | 2, 4 | | submitted after the deadline |

## Decisions that the brief leaves open

- **Which 10 000 images:** a random sample of the training file. The official test file serves as an extra held-out check.
- **K = 10:** the number of product families in the data. Other values are in the parameter study.
- **HOG cell size:** 7 × 7. The 8 × 8 cell of Lecture 3 does not divide a 28-pixel image.
- **"Always mixed":** the mixing score of a pair is at least 0.5 in all five representations. The answer does not depend on the exact limit: the three pairs found score 0.85 or more, the next pair 0.48.
