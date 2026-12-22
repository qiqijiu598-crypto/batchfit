import json

import numpy as np
import pytest

from batchfit import compact_summary, fit, summarize_file
from batchfit.cli import main


def test_summary_no_identifiers(tmp_path, capsys):
    path = tmp_path / "private.tsv"
    path.write_text("x\tsecret_name\tb\n1\t2\t1\n2\t4\t10\n3\t6\t3\n4\t8\t4\n")
    assert main(["summary", str(path), "--model", "linear", "--limit", "1"]) == 0
    text = capsys.readouterr().out
    assert "secret_name" not in text and "private" not in text
    result = json.loads(text)
    assert result["largest_rmse_ok"][0][0] == 2
    assert result["converged_finite"] == 2
    assert not json.loads(summarize_file(path, model="linear", limit=0))["largest_rmse_ok"]


def test_bad_rows_and_header(tmp_path):
    path = tmp_path / "input.csv"
    for data in ["x,y\n1,2\n2,NaN\n3,6", "0,0\n1,2\n2,4\n3,6", "x,y\n1,wrong\n"]:
        path.write_text(data)
        with pytest.raises(ValueError):
            summarize_file(path, model="linear")


def test_failed_excluded_and_single_curve():
    x = np.arange(6.0)
    result = fit("linear", x, 2 * x)
    assert compact_summary(result)["series"] == 1
    result._raw.converged[:] = False
    data = compact_summary(result)
    assert data["median_rmse_ok"] is None and data["first_failed_ids"] == [1]
    with pytest.raises(ValueError):
        compact_summary(result, limit=11)
