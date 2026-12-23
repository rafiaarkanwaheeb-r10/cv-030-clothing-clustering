"""Build report/report.pdf and refresh the table in README.md from results/summary.json.

Usage:  python src/make_report.py      (after src/evaluate.py)
Every measured number is read from the results, so report and repository cannot disagree.
"""
import json
import re
import subprocess
import sys
from pathlib import Path

import matplotlib
from reportlab.lib import colors
from reportlab.lib.enums import TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image, KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

import config as cfg
from evaluate import MAIN

STUDENT, STUDY, CODE = "Rafia Arkan Waheeb", "Morning study", "CV-030"
TITLE = "Clustering clothing images: PCA before k-means"
INK, RULE = colors.HexColor("#191919"), colors.HexColor("#1b64be")


def repo_url():
    """Address of this repository, taken from git so it is always the real one."""
    try:
        url = subprocess.run(["git", "remote", "get-url", "origin"], cwd=cfg.ROOT, text=True,
                             capture_output=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None
    match = re.search(r"github\.com[:/](.+?)(?:\.git)?/?$", url)
    return f"https://github.com/{match.group(1)}" if match else None


def register_fonts():
    """STIX is a Times-like font with all symbols we need; matplotlib ships it."""
    folder = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    for name, file in (("Body", "STIXGeneral"), ("Body-Bold", "STIXGeneralBol"),
                       ("Body-Italic", "STIXGeneralItalic"), ("Body-BoldItalic", "STIXGeneralBolIta")):
        pdfmetrics.registerFont(TTFont(name, folder / f"{file}.ttf"))
    pdfmetrics.registerFontFamily("Body", "Body", "Body-Bold", "Body-Italic", "Body-BoldItalic")


def thousands(value):
    return f"{value:,.0f}".replace(",", "\u202f")


def table_rows(s):
    """The main table as text, shared by the report and the README."""
    b = s["random_baseline"]
    rows = [["Representation", "D", "EVR", "Purity", "ARI", "Held-out ARI", "s / run"],
            ["Random groups", "–", "–", f"{b['purity_mean']:.3f} ± {b['purity_sd']:.3f}",
             f"{abs(b['ari_mean']):.3f} ± {b['ari_sd']:.3f}", "–", "–"]]
    for name, title in MAIN.items():
        m = s["main"][name]
        rows.append([title + (" (baseline)" if name == "pixels" else ""), str(m["dims"]),
                     f"{m['evr']:.3f}" if m["evr"] else "–",
                     f"{m['purity_mean']:.3f} ± {m['purity_sd']:.3f}", f"{m['ari_mean']:.3f} ± {m['ari_sd']:.3f}",
                     f"{m['held_ari']:.3f}", f"{m['seconds']:.2f}"])
    return rows


def build_story(s, data, url):
    body = ParagraphStyle("body", fontName="Body", fontSize=11, leading=13.4, textColor=INK, alignment=TA_JUSTIFY, spaceAfter=4)
    item = ParagraphStyle("item", parent=body, leftIndent=14, bulletIndent=0, spaceAfter=2.5,
                          bulletFontName="Body", bulletFontSize=11)
    head = ParagraphStyle("head", parent=body, fontName="Body-Bold", fontSize=12.5, leading=15, textColor=RULE, spaceBefore=7, spaceAfter=3)
    title = ParagraphStyle("title", parent=head, fontSize=16, leading=19, spaceBefore=0, textColor=INK)
    caption = ParagraphStyle("caption", parent=body, fontSize=11, leading=13, spaceAfter=6)
    numbered = lambda i, text: Paragraph(text, item, bulletText=f"{i}.")
    P = lambda text, style=body: Paragraph(text, style)

    main, why, hog_why = s["main"], s["why"]["pixels"], s["why"]["hog"]
    px, p50, hog = main["pixels"], main["pca50"], main["hog"]
    dark, dark_hog = s["garments_in_shoe_clusters"]["pixels"], s["garments_in_shoe_clusters"]["hog"]
    counts = data["catalogue_images_per_class"].values()
    merge, split = why["merge_cost"], why["split_gain"]
    lowest_mix = min(s["lowest_mixing"][pair] for pair in s["always_mixed"])
    link = f'<a href="{url}" color="#1b64be">{url}</a>' if url else "add the remote with git, then rebuild"
    shoe = s["failures"]["pca50"][4]
    sandal = s["failures"]["hog"][5]
    other = s["better_ari_at_higher_wcss"]

    study = s["study"]
    ari = lambda name: f"{study[name]['ari_mean']:.3f}"
    best_k = {base: max((v["ari_mean"], v["k"]) for name, v in study.items() if name == base or name.startswith(base + "_k"))[1]
              for base in ("pca50", "hog")}
    sandals = s["sandals_in_sneaker_clusters"]

    story = [
        P(TITLE, title),
        P(f"{STUDENT} · {STUDY} · project code {CODE}", ParagraphStyle("h2", parent=body, spaceAfter=0)),
        P(f"GitHub: {link}"),

        P("1 · Problem", head),
        P(f"An online shop has {thousands(cfg.N_IMAGES)} product photos and no labels, and wants them grouped into product "
          f"families. k-means with K = {cfg.K} does the grouping. The question is which input gives the most useful groups: raw "
          "pixels, PCA coefficients or HOG. Success is measured afterwards with the hidden labels: <b>purity</b>, the share of "
          "photos that belong to the majority class of their cluster, and the <b>adjusted Rand index</b> (ARI), which is 0 for a "
          "random grouping and 1 for a perfect one."),

        P("2 · Data", head),
        P("Fashion-MNIST (github.com/zalandoresearch/fashion-mnist): 70\u202f000 grey images, 28 × 28 pixels, 10 classes. The "
          f"catalogue is a random sample of {thousands(data['catalogue_images'])} training images (seed {cfg.SEED}). It is not "
          f"balanced, because balancing needs labels; each class has {min(counts)} to {max(counts)} images. The official test "
          f"file ({thousands(data['held_out_images'])} images) is held out: it never fits PCA or a centre and is only assigned "
          f"to the nearest centre at the end. The two sets share {data['images_shared_with_held_out'] or 'no'} images. Pixels are divided "
          "by 255. Labels are stored in a separate file that the training script never opens."),

        P("3 · Method", head),
        numbered(1, "<b>Raw pixels (baseline):</b> each image is a vector of 784 values."),
        numbered(2, "<b>PCA (Lecture 9):</b> mean and 1/N covariance of the catalogue, eigenvectors sorted by eigenvalue, "
                    'projection a<sub rise="2" size="8">i</sub> = (<b>x</b> − <b>m</b>) · <b>u</b><sub rise="2" size="8">i</sub> on M = 10, 50 and 100 components.'),
        numbered(3, f"<b>HOG (Lecture 3):</b> [−1, 0, 1] gradients, 9 unsigned bins with soft voting, {cfg.HOG_CELL} × {cfg.HOG_CELL} "
                    "pixel cells, 2 × 2-cell blocks with a stride of one cell, L2-Hys with clipping at 0.2. The length is "
                    f"D = 3 · 3 · 4 · 9 = {hog['dims']}. The 8 × 8 cell of the lecture does not divide 28; 7 × 7 is the closest that does."),
        numbered(4, f"<b>k-means (Lecture 12):</b> Lloyd's algorithm with k-means++ seeds, {cfg.N_INIT} restarts per run, lowest WCSS "
                    "kept, stopped when no assignment changes."),
        numbered(5, f"<b>Repetition:</b> {len(cfg.RUN_SEEDS)} independent runs per input (seeds 0 to {len(cfg.RUN_SEEDS) - 1}), "
                    "reported as mean ± standard deviation."),
        numbered(6, "<b>Scoring:</b> purity and ARI from the class × cluster table; centres are drawn as images."),
        P("PCA, HOG, k-means, purity and ARI are written in NumPy and tested on the solved examples of the lectures "
          "and against scikit-learn."),

        P("4 · Results", head),
    ]

    rows = table_rows(s)
    cell = ParagraphStyle("cell", parent=body, spaceAfter=0, leading=13, alignment=0)
    right = ParagraphStyle("right", parent=cell, alignment=2)
    formatted = [[Paragraph(f"<b>{v}</b>" if r == 0 or r == len(rows) - 1 else v, cell if c == 0 else right)
                  for c, v in enumerate(row)] for r, row in enumerate(rows)]
    table = Table(formatted, colWidths=[w * cm for w in (4.0, 1.2, 1.5, 3.1, 3.1, 2.5, 1.55)])
    table.setStyle(TableStyle([
        ("LINEABOVE", (0, 0), (-1, 0), 0.9, INK), ("LINEBELOW", (0, 0), (-1, 0), 0.5, INK), ("LINEBELOW", (0, -1), (-1, -1), 0.9, INK),
        ("TOPPADDING", (0, 0), (-1, -1), 1.6), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.6),
        ("LEFTPADDING", (0, 0), (-1, -1), 3), ("RIGHTPADDING", (0, 0), (-1, -1), 3),
    ]))
    width = 17.4 * cm
    figure = Image(str(cfg.RESULTS_DIR / "report_figure.png"))
    figure.drawHeight, figure.drawWidth = figure.imageHeight * width / figure.imageWidth, width
    story += [
        KeepTogether([
            P(f"<b>Table 1.</b> Ten runs per row, mean ± sd. EVR: explained-variance ratio. Held-out ARI: the lowest-WCSS "
              f"run applied to the {thousands(data['held_out_images'])} test images. s / run: median k-means time on one CPU machine.", caption),
            table]),
        Spacer(1, 7),
        P(f"<b>Parameter study.</b> <i>Components:</i> M = 2, 5, 20 and 200 give ARI {ari('pca2')}, {ari('pca5')}, {ari('pca20')} and "
          f"{ari('pca200')}. EVR 0.95 needs {s['components_for_95_percent']} components and brings no clear gain. <i>Scaling:</i> "
          f"standardised pixels before PCA-50 give {ari('pca50_standardised')}. <i>HOG cells:</i> 4 × 4 cells (D = "
          f"{study['hog_cell4']['dims']}) give purity {study['hog_cell4']['purity_mean']:.3f} and ARI {ari('hog_cell4')} but need "
          f"{study['hog_cell4']['seconds']:.1f} s per run; 7 × 7 was fixed before any label was used. <i>PCA on HOG:</i> HOG reduced to 50 components keeps ARI {ari('hog_pca50')} "
          f"in {study['hog_pca50']['seconds']:.2f} s instead of {hog['seconds']:.2f} s. <i>Clusters:</i> between K = 2 and 20, ARI peaks "
          f"at K = {best_k['pca50']} for PCA-50 and K = {best_k['hog']} for HOG."),
        KeepTogether([
            figure,
            P("<b>Figure 1.</b> Cluster centres of the lowest-WCSS run, with the majority class and its share of the cluster. PCA "
              'centres are rebuilt with <b>m</b> + Σ a<sub rise="2" size="8">i</sub><b>u</b><sub rise="2" size="8">i</sub>. HOG has no inverse, so the mean photo of each '
              "cluster is shown.", caption)]),

        P("5 · Analysis", head),
        P(f"<b>PCA makes k-means faster, not better.</b> With 50 components a run takes {p50['seconds']:.2f} s instead of "
          f"{px['seconds']:.1f} s, and the grouping is almost the same as with pixels (ARI {s['agreement_between_groupings_ari']['pixels vs pca50']:.3f} "
          "between the two). k-means only uses Euclidean distances, and PCA keeps the directions that dominate them. The gaps "
          f"between the pixel and PCA rows are smaller than the spread between runs."),
        P(f"<b>HOG gives the best groups.</b> With pixels, {dark['count']} tops and dresses ({dark['share']:.1%}) land in shoe clusters "
          f"because they are dark: their mean grey level is {dark['mean_brightness']:.0f}, against {dark['mean_brightness_other_garments']:.0f} for the "
          f"others. Photo {shoe['image']}, a dark {shoe['true_class'].lower()}, sits in the {shoe['cluster_family'].lower()} cluster. "
          f"HOG normalises contrast, and only {dark_hog['count']} such photo remains."),
        P(f"<b>Always mixed: Pullover, Coat and Shirt.</b> A photo of one of these classes shares a cluster with a photo of another "
          f"at least {lowest_mix:.0%} as often as with one of its own class, in all five representations. They have the same outline and "
          f"differ in collars and buttons. Merging Pullover and Coat raises the pixel WCSS by only {thousands(merge['Pullover + Coat'])}, while "
          f"splitting Bag into two (with and without handle) lowers it by {thousands(split['Bag'])}. So k-means spends two clusters on bags "
          f"and two on boots. Better seeds cannot repair this: the true classes have a WCSS of {thousands(why['wcss_of_true_classes'])}, "
          f"worse than the {thousands(px['wcss'])} that k-means finds. In fact a pixel run with a {other['wcss_increase']:.1%} higher WCSS "
          f"scores ARI {other['ari']:.3f}, while the run with the lowest WCSS scores {px['ari_best']:.3f}."),
        P(f"<b>HOG fails on sandals.</b> {sandals['hog']:.0%} of them join the sneaker cluster (for example photo {sandal['image']}): "
          f"both are low, long shapes, and a 7-pixel cell averages the straps away. With 4 × 4 cells the share falls to {sandals['hog_cell4']:.0%}."),

        P("6 · Limits and next step", head),
        P(f"K = {cfg.K} was given. The WCSS curve for K = 2 to 20 has no clear elbow, so a shop without labels could not read K from "
          f"it, and a purity of {hog['purity_mean']:.2f} still leaves about four photos in ten in the wrong family. Next step: cluster "
          "features of a CNN (Lecture 13), which could respond to collars, buttons and straps instead of mainly the outline."),
    ]
    return story


def write_pdf(s, data):
    register_fonts()
    cfg.REPORT_DIR.mkdir(exist_ok=True)
    path = cfg.REPORT_DIR / "report.pdf"
    url = repo_url()
    doc = SimpleDocTemplate(str(path), pagesize=A4, leftMargin=1.8 * cm, rightMargin=1.8 * cm, topMargin=1.5 * cm,
                            bottomMargin=1.4 * cm, title=f"{CODE} {TITLE}", author=STUDENT, invariant=1)
    doc.build(build_story(s, data, url))
    if doc.page > 2:
        sys.exit(f"The report has {doc.page} pages, the limit is 2.")
    print(f"{path.relative_to(cfg.ROOT)}: {doc.page} pages, link: {url or 'no git remote yet'}")


def update_readme(s, url):
    """Refresh the results table and, once the repository has a remote, its clone address."""
    rows = table_rows(s)
    lines = ["| " + " | ".join(rows[0]) + " |", "| --- " + "| ---: " * (len(rows[0]) - 1) + "|"]
    lines += ["| " + " | ".join(row) + " |" for row in rows[1:]]
    path = cfg.ROOT / "README.md"
    text = path.read_text(encoding="utf-8")
    text = re.sub(r"(<!-- table -->\n).*?(<!-- /table -->)", lambda m: m[1] + "\n".join(lines) + "\n" + m[2], text, flags=re.S)
    if url:
        text = re.sub(r"git clone \S+", f"git clone {url}.git", text)
    path.write_text(text, encoding="utf-8")


def main():
    source = cfg.RESULTS_DIR / "summary.json"
    if not source.exists():
        sys.exit("results/summary.json is missing. Run: python src/evaluate.py")
    summary = json.loads(source.read_text(encoding="utf-8"))
    data = json.loads((cfg.RESULTS_DIR / "dataset_summary.json").read_text(encoding="utf-8"))
    write_pdf(summary, data)
    update_readme(summary, repo_url())


if __name__ == "__main__":
    main()
