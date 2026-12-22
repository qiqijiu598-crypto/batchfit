"""Create the portable plugin ZIP from tracked sources and test the extracted solver."""

import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

root = Path(__file__).resolve().parents[1]
plugin = root / "plugin"
meta = json.loads((plugin / "plugin.json").read_text(encoding="utf-8"))
target = root / "dist" / ("batchfit-plugin-" + meta["version"] + ".zip")
target.parent.mkdir(exist_ok=True)
scripts = "skills/summarize-batch-fits/scripts"
with ZipFile(target, "w", compression=ZIP_DEFLATED) as out:
    for name in (
        "plugin.json",
        "skills/summarize-batch-fits/SKILL.md",
        f"{scripts}/fit_summary.py",
    ):
        out.write(plugin / name, name)
    out.write(root / "chrome/icon128.png", "assets/icon.png")
    out.write(root / "LICENSE", "LICENSE")
    for src in sorted((root / "src/batchfit").glob("*.py")):
        if src.name != "cli.py":
            out.write(src, f"{scripts}/batchfit/{src.name}")
with TemporaryDirectory() as tmp, ZipFile(target) as archive:
    archive.extractall(tmp)
    sample = Path(tmp) / "example.csv"
    sample.write_text("x,private\n0,1\n1,3\n2,5\n3,7\n", encoding="utf-8")
    raw = subprocess.check_output(
        [sys.executable, "-B", f"{scripts}/fit_summary.py", str(sample), "--model", "linear"],
        cwd=tmp,
        env={k: v for k, v in os.environ.items() if k != "PYTHONPATH"},
        text=True,
    )
    assert "private" not in raw
    assert json.loads(raw)["largest_rmse_ok"][0][2:] == [2, 1]
print(target)
