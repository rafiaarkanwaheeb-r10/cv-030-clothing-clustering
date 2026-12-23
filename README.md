# CV-030 · Clustering clothing images: PCA before k-means

**Student:** Rafia Arkan Waheeb (رافع اركان وهيب محمد الدليمي) · Morning study<br>
**Course:** COM404 Computer Vision · Al-Farabi University · Dr. Almuntadher Mahmood<br>
**Report:** [report/report.pdf](report/report.pdf)

## Problem

An online shop has 10 000 product photos and no labels. The photos must be grouped into product families.
k-means does the grouping on raw pixels, on PCA features and on HOG features. The hidden labels are used only afterwards, to measure purity and the adjusted Rand index (ARI).

## Results

Ten k-means runs per row, K = 10, mean ± standard deviation.

<!-- table -->
| Representation | D | EVR | Purity | ARI | Held-out ARI | s / run |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Random groups | – | – | 0.115 ± 0.002 | 0.000 ± 0.000 | – | – |
| Raw pixels (baseline) | 784 | – | 0.568 ± 0.020 | 0.360 ± 0.019 | 0.348 | 6.76 |
| PCA-10 | 10 | 0.720 | 0.568 ± 0.022 | 0.362 ± 0.021 | 0.345 | 0.29 |
| PCA-50 | 50 | 0.863 | 0.558 ± 0.020 | 0.352 ± 0.016 | 0.346 | 0.51 |
| PCA-100 | 100 | 0.913 | 0.561 ± 0.020 | 0.354 ± 0.018 | 0.347 | 0.92 |
| HOG 7×7 | 324 | – | 0.583 ± 0.007 | 0.402 ± 0.008 | 0.395 | 2.68 |
<!-- /table -->

- **PCA makes k-means faster, not better.** Pixels and PCA-50 give almost the same groups, and PCA-50 needs a fraction of the time.
- **HOG gives the best groups.** It ignores contrast, so dark clothes no longer end up in the shoe clusters.
- **Pullover, Coat and Shirt are always mixed**, in all five representations. They share one outline and differ only in small details such as collars and buttons.

![Cluster centres for every representation](results/cluster_centres.png)

Each picture is a cluster centre. The label gives the majority class and its share of the cluster. HOG centres are shown twice: as the mean photo of the cluster and as edge directions.

| More results | File |
| --- | --- |
| Main table with all columns, and every single run | [main_table.csv](results/main_table.csv), [runs_per_seed.csv](results/runs_per_seed.csv) |
| Class × cluster table | [class_vs_cluster.png](results/class_vs_cluster.png) |
| Which classes are mixed | [class_mixing.png](results/class_mixing.png), [class_mixing.csv](results/class_mixing.csv) |
| Number of components, cell size, scaling, number of clusters | [pca_study.png](results/pca_study.png), [k_study.png](results/k_study.png), [parameter_study.csv](results/parameter_study.csv) |
| Principal components and rebuilt photo | [pca_reconstruction.png](results/pca_reconstruction.png) |
| Misplaced photos | [failure_cases.png](results/failure_cases.png), [failure_cases.csv](results/failure_cases.csv) |

## Data

[Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) by Zalando Research (MIT licence): 70 000 grey images, 28 × 28 pixels, 10 classes, about 30 MB.

| Set | Images | Use |
| --- | ---: | --- |
| Catalogue | 10 000 | random sample of the 60 000 training images, seed 42; PCA and k-means are fitted here |
| Held-out | 10 000 | official test file; only assigned to the learned centres at the end |

The sample is not balanced by class, because that would need the labels. Images and labels are saved in separate files, and `src/train.py` opens only the images.

## How to run

Python 3.10 or newer and Git. The full run takes about 6 minutes on a 2-core CPU; no GPU is needed.

```bash
git clone https://github.com/rafiaarkanwaheeb-r10/cv-030-clothing-clustering.git
cd cv-030-clothing-clustering

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python data/download_data.py       # 30 MB, checked against the official MD5 sums
python src/prepare_data.py         # draws the 10 000-image sample
python src/train.py                # all k-means runs
python src/evaluate.py             # tables and figures, prints the final table
python src/make_report.py          # report/report.pdf and the table above
```

Tests, and a short live demo that also looks up single photos:

```bash
python -m pytest
python src/demo.py --image 9989 2048
```

All seeds are fixed, so purity and ARI repeat. The seconds depend on the computer.

## Code

| File | Content |
| --- | --- |
| `src/config.py` | all parameters |
| `src/prepare_data.py` | IDX reader, sample, 50 example images |
| `src/features.py` | pixels, PCA (Lecture 9), HOG (Lecture 3) |
| `src/model.py` | k-means with k-means++ and restarts (Lecture 12) |
| `src/metrics.py` | purity, ARI, class mixing score |
| `src/train.py` | all clustering runs, without labels |
| `src/evaluate.py`, `src/plots.py` | scores, analysis, figures |
| `src/make_report.py` | two-page report |
| `docs/` | [requirements check](docs/REQUIREMENTS.md), [link to the lectures](docs/COURSE_ALIGNMENT.md) |

## Limits

- K = 10 was given. The WCSS curve has no clear elbow, so K could not be read from unlabelled data.
- The brief asks for 10 000 images, so the other 50 000 training images are not used.
- HOG with 4 × 4 cells scores higher than the 7 × 7 setting of the main table. The main setting was fixed before any label was used and was not changed afterwards.

## Sources and AI assistance

- H. Xiao, K. Rasul, R. Vollgraf, *Fashion-MNIST: a Novel Image Dataset for Benchmarking Machine Learning Algorithms*, 2017, arXiv:1708.07747.
- N. Dalal, B. Triggs, *Histograms of Oriented Gradients for Human Detection*, CVPR 2005.
- D. Arthur, S. Vassilvitskii, *k-means++: The Advantages of Careful Seeding*, SODA 2007.
- L. Hubert, P. Arabie, *Comparing Partitions*, Journal of Classification, 1985 (adjusted Rand index).
- COM404 course notes and slides, Lectures 3, 9 and 12.
- Libraries: NumPy, Matplotlib, ReportLab; scikit-learn and pytest for the tests.
- **AI assistance:** Claude (Anthropic) was used to write the code, tests, figures, report draft and documentation, and to run the experiments.
- The public CV-034 repository of a classmate was viewed as an example of repository structure. No code, text or result was taken from it.
