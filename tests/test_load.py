import pandas as pd

from turborul.data.download import expected_files, missing_files
from turborul.data.load import COLUMNS, read_cmapss, read_rul


def _write_fake(path, n_rows=3):
    # Real files have two trailing spaces per line -> empty extra columns.
    line = "1 {c} -0.0007 -0.0004 100.0 " + " ".join(["1.5"] * 21) + "  \n"
    path.write_text("".join(line.format(c=i + 1) for i in range(n_rows)))


def test_read_cmapss_names_and_drops_trailing(tmp_path):
    p = tmp_path / "train_FD001.txt"
    _write_fake(p)
    df = read_cmapss(p)
    assert list(df.columns) == COLUMNS
    assert len(COLUMNS) == 26
    assert df.shape == (3, 26)
    assert df["cycle"].tolist() == [1, 2, 3]


def test_read_rul_numbers_engines_from_one(tmp_path):
    p = tmp_path / "RUL_FD001.txt"
    p.write_text("112\n98\n69\n")
    df = read_rul(p)
    assert df["unit_id"].tolist() == [1, 2, 3]
    assert df["true_rul"].tolist() == [112, 98, 69]


def test_missing_files(tmp_path):
    assert set(missing_files(tmp_path, "FD001")) == set(expected_files("FD001"))
    (tmp_path / "train_FD001.txt").write_text("x")
    assert "train_FD001.txt" not in missing_files(tmp_path, "FD001")
    assert isinstance(pd.DataFrame(), pd.DataFrame)
