"""Compare text payload sizes. No model calls or uploaded data."""

import io
import tempfile
from pathlib import Path

import numpy as np
import tiktoken

from batchfit import summarize_file


def main():
    enc = tiktoken.get_encoding("o200k_base")
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp) / "curves.csv"
        for count, n in [(1, 5), (20, 100), (100, 200)]:
            rng = np.random.default_rng(13)
            x = np.linspace(0, 10, n)
            y = x[:, None] * np.linspace(1, 2, count) + rng.normal(0, 0.05, (n, count))
            buf = io.StringIO()
            np.savetxt(
                buf,
                np.column_stack([x, y]),
                delimiter=",",
                fmt="%.5f",
                header="x," + ",".join(f"y{i + 1}" for i in range(count)),
                comments="",
            )
            text = buf.getvalue()
            path.write_bytes(text.encode())
            summary = summarize_file(path, model="linear")
            a, b = len(enc.encode(text)), len(enc.encode(summary))
            print(count, n, a, b, f"{100 * (1 - b / a):.2f}%")


if __name__ == "__main__":
    main()
