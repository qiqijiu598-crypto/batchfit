"""Run the packaged solver on one selected CSV/TSV. No network or file writes."""

import argparse

from batchfit import summarize_file


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("file")
    parser.add_argument("--model", choices=("linear", "exponential", "gaussian"), required=True)
    parser.add_argument("--limit", type=int, choices=range(11), default=3)
    args = parser.parse_args()
    try:
        print(summarize_file(args.file, model=args.model, limit=args.limit))
    except (ValueError, OSError):
        parser.error(
            "Check the selected numeric CSV/TSV, headers, dimensions and distinct x values."
        )


if __name__ == "__main__":
    main()
