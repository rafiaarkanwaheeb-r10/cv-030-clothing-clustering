# Link to the lectures

Page numbers refer to the *COM404 Course Notes*, slide numbers to the two lecture decks.

| Topic | Lecture | Formula used | Code | Checked with |
| --- | --- | --- | --- | --- |
| PCA | L9, pp. 80-83, slides 52-56 | C = (1/N) Σ (x − m)(x − m)ᵀ, a = (x − m)·u, EVR(M) = Σ λᵢ / tr C | `features.PCA` | Question 9.2; error equals the discarded eigenvalues |
| Use PCA on data without labels | L9, slide 60 | "no labels; need compression" → PCA | `train.Representation` | PCA is fitted on the catalogue only |
| HOG votes | L3, pp. 33-35 | m = √(Gx² + Gy²), θ mod 180°, bin centres 20k + 10, soft voting | `features.soft_votes` | Question 3.3 |
| HOG normalisation | L3, pp. 35-36 | L2, clip at 0.2, L2 again (L2-Hys) | `features.l2_hys` | Question 3.4 |
| HOG length | L3, pp. 36-37 | D = ((W − Bw)/s + 1)((H − Bh)/s + 1)·n_c·B | `features.hog_length` | Question 3.5: 3780; here 324 |
| k-means | L12, pp. 93-95, slides 18-19 | min Σ Σ ‖x − c_k‖², assign → update → repeat | `model.KMeans` | Question 12.1 and slide 19 |
| Local minima, k-means++ | L12, p. 93 | several restarts, keep the lowest WCSS | `model.KMeans.fit` | WCSS never increases |
| Choice of K | L12, slide 18 | elbow of WCSS against K | `results/k_study.png` | |
| No leakage | L9 slide 60, L10 slide 5 | fit on one set, apply to the other | `run()` in `train.py` | held-out column of the table |

## Not in the lectures

- **Purity and adjusted Rand index** are asked for in the brief. Purity is the share of images in the majority class of their cluster. ARI counts the image pairs on which clusters and classes agree and corrects this for chance.
- **Mixing score of two classes:** p(k|a) is the share of class a in cluster k. Then P(a,b) = Σ p(k|a) p(k|b) is the chance that one image of each class shares a cluster, and the score is P(a,b) / √(P(a,a) P(b,b)).
- **Merge cost and split gain:** merging classes a and b into one cluster raises WCSS by n_a n_b / (n_a + n_b) · ‖m_a − m_b‖². Giving one class a second centre lowers WCSS. With K fixed, k-means prefers whatever lowers the total, even when it goes against the labels.
