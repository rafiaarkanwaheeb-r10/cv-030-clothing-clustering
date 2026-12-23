"""Checks of the project itself: data handling, label separation, README numbers."""
import csv
import gzip

import numpy as np
import pytest

import config as cfg
import prepare_data


def test_sample_is_reproducible_and_has_no_repeats():
    a = prepare_data.draw_sample(60_000, cfg.N_IMAGES, cfg.SEED)
    b = prepare_data.draw_sample(60_000, cfg.N_IMAGES, cfg.SEED)
    assert np.array_equal(a, b) and len(set(a)) == 10_000 and a.max() < 60_000


def test_idx_reader(tmp_path):
    images = np.arange(2 * 3 * 4, dtype=np.uint8).reshape(2, 3, 4)
    header = b"".join(n.to_bytes(4, "big") for n in (2051, 2, 3, 4))
    good, bad = tmp_path / "good.gz", tmp_path / "bad.gz"
    good.write_bytes(gzip.compress(header + images.tobytes()))
    bad.write_bytes(gzip.compress(b"not an image file"))
    assert np.array_equal(prepare_data.read_idx(good), images)
    with pytest.raises(ValueError):
        prepare_data.read_idx(bad)


def test_training_never_touches_the_labels():
    source = (cfg.ROOT / "src" / "train.py").read_text(encoding="utf-8")
    assert "LABELS_FILE" not in source and "evaluate" not in source.replace("before evaluate.py", "")
    if cfg.IMAGES_FILE.exists():
        assert set(np.load(cfg.IMAGES_FILE).files) == {"catalogue", "held_out", "index"}


def test_readme_table_matches_the_results():
    readme = (cfg.ROOT / "README.md").read_text(encoding="utf-8")
    with open(cfg.RESULTS_DIR / "main_table.csv", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            line = next(l for l in readme.splitlines() if l.startswith(f"| {row['representation']}"))
            cells = [c.strip() for c in line.strip("|").split("|")]
            assert float(cells[3].split()[0]) == pytest.approx(float(row["purity_mean"]), abs=6e-4)
            assert float(cells[4].split()[0]) == pytest.approx(float(row["ari_mean"]), abs=6e-4)
