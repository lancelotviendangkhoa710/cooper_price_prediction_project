from pathlib import Path
import argparse
import subprocess
import sys


repo = Path(__file__).resolve().parents[2]
parser = argparse.ArgumentParser(description="Export PP1 notebooks to HTML without executing training.")
parser.add_argument("--output-dir", type=Path, default=repo / "docs" / "exports" / "pp01")
args = parser.parse_args()
output_dir = args.output_dir
notebook_dir = repo / "experiments" / "pp01_baselines_sa_lstm" / "notebooks"
notebooks = [
    notebook_dir / "01_EDA_va_Kiem_Dinh_Thong_Ke.ipynb",
    notebook_dir / "04_Evaluate_va_Tong_Hop_Ket_Qua.ipynb",
]

missing = [notebook for notebook in notebooks if not notebook.is_file()]
if missing:
    raise SystemExit(f"Notebook not found: {missing[0]}")

output_dir.mkdir(parents=True, exist_ok=True)
for notebook in notebooks:
    output = output_dir / notebook.with_suffix(".html").name
    subprocess.run(
        [
            sys.executable,
            "-m",
            "nbconvert",
            "--to",
            "html",
            "--embed-images",
            "--output",
            output.name,
            "--output-dir",
            str(output_dir),
            str(notebook),
        ],
        check=True,
    )

    if not output.is_file() or output.stat().st_size == 0:
        raise SystemExit(f"HTML export failed: {output}")

    print(f"Exported: {output}")
