"""Compile reports/rapport.typ en reports/rapport.pdf (compilateur Typst embarqué).

Usage : uv run --group report python reports/build_report.py
"""

from pathlib import Path

import typst

HERE = Path(__file__).resolve().parent


def main() -> None:
    src = HERE / "rapport.typ"
    out = HERE / "rapport.pdf"
    typst.compile(str(src), output=str(out), root=str(HERE))
    print(f"Rapport généré : {out}")


if __name__ == "__main__":
    main()
