import numpy as np
import pytest

import batchfit as bf


def test_excel_figure(tmp_path):
    pd = pytest.importorskip("pandas")
    pytest.importorskip("matplotlib")
    pytest.importorskip("openpyxl")
    from openpyxl import load_workbook

    src = tmp_path / "input.xlsx"
    pd.DataFrame({"x": range(5), "A": range(1, 6), "B": range(2, 7)}).to_excel(src, index=False)
    x, y, names = bf.load_excel(src)
    assert names == ["A", "B"]
    result = bf.fit("linear", x, y)
    out = tmp_path / "fits.xlsx"
    bf.save_excel(result, out, ["=1+2", "B"])
    assert load_workbook(out).active["A2"].data_type == "s"
    np.testing.assert_allclose(result.predict(x), y, atol=1e-6)
    for ext in ["svg", "pdf", "png"]:
        path = tmp_path / f"plot.{ext}"
        bf.save_figure(result, x, y, path, index=1)
        assert path.stat().st_size > 1000
