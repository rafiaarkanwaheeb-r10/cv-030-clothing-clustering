"""Compare the clusters with the true labels. The only script that opens the label file.

Usage:  python src/evaluate.py      (after src/train.py)
Writes  results/*.csv, results/summary.json and all figures
"""
import csv
import json
import sys
from itertools import combinations

import numpy as np

import config as cfg
import features
import metrics
import plots
from model import KMeans

MAIN = {"pixels": "Raw pixels", "pca10": "PCA-10", "pca50": "PCA-50",
        "pca100": "PCA-100", "hog": "HOG 7×7"}
ALWAYS_MIXED = 0.5   # mixing score that a pair must reach in all five representations


def load_run(name):
    path = cfg.RUNS_DIR / f"{name}.npz"
    if not path.exists():
        sys.exit(f"{path.name} is missing. Run: python src/train.py")
    with np.load(path) as data:
        return {key: data[key] for key in data.files}


def score(run, y, y_held):
    """Purity and ARI of every seed, and of the run with the lowest WCSS."""
    k, best = int(run["k"]), int(run["best"])
    tables = [metrics.contingency(y, labels, 10, k) for labels in run["labels"]]
    held = metrics.contingency(y_held, run["held_out"][best], 10, k)
    purity = np.array([metrics.purity(t) for t in tables])
    ari = np.array([metrics.adjusted_rand_index(t) for t in tables])
    majority = tables[best].argmax(axis=0)
    return {
        "dims": int(run["dims"]), "k": k,
        "evr": float(run["evr"]) if "evr" in run else None,
        "purity_mean": purity.mean(), "purity_sd": purity.std(ddof=1),
        "ari_mean": ari.mean(), "ari_sd": ari.std(ddof=1),
        "purity_best": purity[best], "ari_best": ari[best],
        "held_purity": metrics.mapped_accuracy(held, majority),
        "held_ari": metrics.adjusted_rand_index(held),
        "wcss": run["wcss"][best], "wcss_share": run["wcss"][best] / run["total_ss"],
        "seconds": np.median(run["kmeans_seconds"]), "feature_seconds": float(run["feature_seconds"]),
        "iterations": float(np.median(run["iterations"])),
    }, tables


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({key: f"{value:.4f}" if isinstance(value, float) else value
                             for key, value in row.items()})


def random_baseline(y):
    """What purity and ARI look like when images are thrown into ten groups at random."""
    scores = []
    for seed in cfg.RUN_SEEDS:
        table = metrics.contingency(y, np.random.default_rng(seed).integers(cfg.K, size=len(y)), 10, cfg.K)
        scores.append((metrics.purity(table), metrics.adjusted_rand_index(table)))
    purity, ari = np.array(scores).T
    return {"purity_mean": purity.mean(), "purity_sd": purity.std(ddof=1),
            "ari_mean": ari.mean(), "ari_sd": ari.std(ddof=1)}


def merge_or_split(x, y):
    """Why does k-means merge some classes and split others?

    With K fixed, one cluster more for class s must be paid by merging two others.
      merge cost of (a, b)  = n_a n_b / (n_a + n_b) * ||m_a - m_b||^2
      split gain of class s = drop in WCSS when s alone gets two centres
    If a gain is larger than a cost, the swap lowers WCSS, whatever the labels say.
    """
    groups = [x[y == c] for c in range(10)]
    means = np.array([g.mean(axis=0) for g in groups])
    within = np.array([((g - m) ** 2).sum() for g, m in zip(groups, means)])
    cost = {}
    for a, b in combinations(range(10), 2):
        na, nb = len(groups[a]), len(groups[b])
        cost[a, b] = na * nb / (na + nb) * ((means[a] - means[b]) ** 2).sum()
    gain = [within[c] - KMeans(2, 5, seed=0).fit(groups[c]).wcss for c in range(10)]
    return {
        "wcss_of_true_classes": within.sum(),
        "merge_cost": {f"{cfg.CLASS_NAMES[a]} + {cfg.CLASS_NAMES[b]}": v
                       for (a, b), v in sorted(cost.items(), key=lambda item: item[1])},
        "split_gain": dict(sorted(zip(cfg.CLASS_NAMES, gain), key=lambda item: -item[1])),
    }


def garments_in_shoe_clusters(run, table, y, images):
    """Upper-body garments that land in a cluster named after a shoe class, and how dark they are."""
    garment, shoe = [0, 2, 3, 4, 6], [5, 7, 9]
    is_garment = np.isin(y, garment)
    in_shoes = np.isin(table.argmax(axis=0)[run["labels"][int(run["best"])]], shoe)
    brightness = images.reshape(len(images), -1).mean(axis=1)
    lost = is_garment & in_shoes
    return {"count": int(lost.sum()), "share": float(lost.sum() / is_garment.sum()),
            "mean_brightness": float(brightness[lost].mean()) if lost.any() else None,
            "mean_brightness_other_garments": float(brightness[is_garment & ~in_shoes].mean())}


def sandals_with_sneakers(table):
    """Share of the sandals (class 5) that sit in clusters with a sneaker (class 7) majority."""
    return float(table[5, table.argmax(axis=0) == 7].sum() / table[5].sum())


def misplaced_images(run, table, y):
    """For every cluster, the image closest to the centre whose class is not the majority."""
    labels, majority = run["labels"][int(run["best"])], table.argmax(axis=0)
    rows = []
    for j in np.argsort(majority, kind="stable"):
        wrong = np.flatnonzero((labels == j) & (y != majority[j]))
        i = wrong[run["distance_to_centre"][wrong].argmin()]
        rows.append({"image": int(i), "true_class": cfg.CLASS_NAMES[y[i]],
                     "cluster_family": cfg.CLASS_NAMES[majority[j]],
                     "distance": float(run["distance_to_centre"][i]),
                     "median_distance_in_cluster": float(np.median(run["distance_to_centre"][labels == j]))})
    return rows


def main():
    if not cfg.LABELS_FILE.exists():
        sys.exit("Labels are missing. Run: python src/prepare_data.py")
    with np.load(cfg.LABELS_FILE) as data:
        y, y_held = data["catalogue"].astype(int), data["held_out"].astype(int)
    with np.load(cfg.IMAGES_FILE) as data:
        images = data["catalogue"]
    out = cfg.RESULTS_DIR

    # ---- main table ----
    runs = {name: load_run(name) for name in MAIN}
    scores, tables = {}, {}
    for name, run in runs.items():
        scores[name], tables[name] = score(run, y, y_held)
    best = {name: tables[name][int(runs[name]["best"])] for name in MAIN}
    baseline = random_baseline(y)
    write_csv(out / "main_table.csv", [{"representation": MAIN[n], **scores[n]} for n in MAIN])

    # one row per run: shows that the lowest WCSS is not the best match with the labels
    write_csv(out / "runs_per_seed.csv", [
        {"representation": MAIN[n], "seed": int(seed), "wcss": float(runs[n]["wcss"][i]),
         "purity": metrics.purity(tables[n][i]), "ari": metrics.adjusted_rand_index(tables[n][i]),
         "lowest_wcss": i == int(runs[n]["best"])}
        for n in MAIN for i, seed in enumerate(runs[n]["seeds"])])

    # ---- which classes are always mixed ----
    mixing = {n: np.mean([metrics.class_mixing(t) for t in tables[n]], axis=0) for n in MAIN}
    lowest = np.min(list(mixing.values()), axis=0)
    pairs = [{"class_a": cfg.CLASS_NAMES[a], "class_b": cfg.CLASS_NAMES[b],
              **{MAIN[n]: mixing[n][a, b] for n in MAIN},
              "lowest": lowest[a, b], "always_mixed": bool(lowest[a, b] >= ALWAYS_MIXED)}
             for a, b in combinations(range(10), 2)]
    pairs.sort(key=lambda row: -row["lowest"])
    write_csv(out / "class_mixing.csv", pairs)

    # ---- why ----
    why = {"pixels": merge_or_split(features.pixels(images), y),
           "hog": merge_or_split(features.hog(images), y)}

    # ---- parameter study ----
    study = {}
    for m in (2, 5, 10, 20, 50, 100, 200):
        study[f"pca{m}"] = score(load_run(f"pca{m}"), y, y_held)[0]
    for name in ("pca50_standardised", "hog", "hog_cell4", "hog_pca50"):
        study[name] = score(load_run(name), y, y_held)[0]
    for k in (2, 4, 6, 8, 12, 14, 16, 20):
        for base in ("pca50", "hog"):
            study[f"{base}_k{k}"] = score(load_run(f"{base}_k{k}"), y, y_held)[0]
    write_csv(out / "parameter_study.csv", [{"setting": n, **s} for n, s in study.items()])

    # ---- failures ----
    cell4 = load_run("hog_cell4")
    small_cells = metrics.contingency(y, cell4["labels"][int(cell4["best"])], 10, cfg.K)
    failures = {n: misplaced_images(runs[n], best[n], y) for n in ("pca50", "hog")}
    write_csv(out / "failure_cases.csv",
              [{"representation": MAIN[n], **row} for n in failures for row in failures[n]])

    same = {f"{a} vs {b}": metrics.adjusted_rand_index(metrics.contingency(
        runs[a]["labels"][int(runs[a]["best"])].astype(int), runs[b]["labels"][int(runs[b]["best"])].astype(int), 10, 10))
        for a, b in combinations(MAIN, 2)}
    eigenvalues = runs["pca100"]["eigenvalues"]
    cumulative = np.cumsum(eigenvalues) / eigenvalues.sum()
    pixel_ari = [metrics.adjusted_rand_index(t) for t in tables["pixels"]]
    top = int(np.argmax(pixel_ari))
    summary = {
        "main": scores,
        "better_ari_at_higher_wcss": {"ari": pixel_ari[top], "wcss_increase": float(
            runs["pixels"]["wcss"][top] / runs["pixels"]["wcss"].min() - 1)}, "random_baseline": baseline,
        "components_for_95_percent": int(np.searchsorted(cumulative, 0.95) + 1),
        "agreement_between_groupings_ari": same,
        "always_mixed": [f"{p['class_a']} + {p['class_b']}" for p in pairs if p["always_mixed"]],
        "lowest_mixing": {f"{p['class_a']} + {p['class_b']}": p["lowest"] for p in pairs},
        "sandals_in_sneaker_clusters": {"hog": sandals_with_sneakers(best["hog"]),
                                        "hog_cell4": sandals_with_sneakers(small_cells)},
        "families_without_own_cluster": {
            n: [cfg.CLASS_NAMES[c] for c in range(10) if c not in best[n].argmax(axis=0)] for n in MAIN},
        "share_of_class_in_majority_clusters": {
            n: {cfg.CLASS_NAMES[c]: float(best[n][c, best[n].argmax(axis=0) == c].sum() / best[n][c].sum())
                for c in range(10)} for n in MAIN},
        "garments_in_shoe_clusters": {n: garments_in_shoe_clusters(runs[n], best[n], y, images) for n in MAIN},
        "why": why, "study": study, "failures": failures,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False,
                                                 default=float) + "\n", encoding="utf-8")

    # ---- figures ----
    plots.plot_centres(runs, best, images, MAIN, out / "cluster_centres.png")
    plots.plot_contingency(runs, best, images, {n: MAIN[n] for n in ("pixels", "pca50", "hog")}, out / "class_vs_cluster.png")
    plots.plot_mixing(lowest, out / "class_mixing.png")
    plots.plot_pca_study(study, scores["pixels"], cumulative, out / "pca_study.png")
    plots.plot_k_study(study, out / "k_study.png")
    plots.plot_failures(failures, images, MAIN, out / "failure_cases.png")
    plots.plot_reconstruction(images, features.PCA(100).fit(features.pixels(images)), out / "pca_reconstruction.png")
    plots.plot_report_figure(runs, best, images, MAIN, out / "report_figure.png")

    print(f"{'Representation':14s} {'D':>4s} {'EVR':>6s}  {'purity':>15s}  {'ARI':>15s}  {'held-out ARI':>12s}  {'s/run':>6s}")
    print(f"{'Random groups':14s} {'':>4s} {'':>6s}  {baseline['purity_mean']:.3f} ± {baseline['purity_sd']:.3f}  "
          f"{baseline['ari_mean']:6.3f} ± {baseline['ari_sd']:.3f}")
    for n, s in scores.items():
        evr = f"{s['evr']:.3f}" if s["evr"] else "-"
        print(f"{MAIN[n]:14s} {s['dims']:4d} {evr:>6s}  {s['purity_mean']:.3f} ± {s['purity_sd']:.3f}  "
              f"{s['ari_mean']:6.3f} ± {s['ari_sd']:.3f}  {s['held_ari']:12.3f}  {s['seconds']:6.2f}")
    print("Always mixed:", "; ".join(summary["always_mixed"]))


if __name__ == "__main__":
    main()
