"""Render reports/report.qmd for the selected dataset ('synthetic' or 'real').

Repairs unquoted QUARTO_* env vars when the Pixi environment lives under a path
with spaces (an upstream conda-forge quarto activate.d quirk) before invoking
Quarto with `-P dataset:<name>`.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "config.toml"
REPORT_QMD = ROOT / "reports" / "report.qmd"
RENDERED_HTML = ROOT / "reports" / "report.html"


def _build_env(env_root: Path) -> dict[str, str]:
    env = dict(os.environ)
    bin_dir = env_root / ("Scripts" if os.name == "nt" else "bin")
    exe_suffix = ".exe" if os.name == "nt" else ""

    mapping = {
        "QUARTO_CONDA_PREFIX": env_root,
        "QUARTO_SHARE_PATH": env_root / "share" / "quarto",
        "QUARTO_DENO": bin_dir / f"deno{exe_suffix}",
        "QUARTO_PANDOC": bin_dir / f"pandoc{exe_suffix}",
        "QUARTO_ESBUILD": bin_dir / f"esbuild{exe_suffix}",
        "QUARTO_TYPST": bin_dir / f"typst{exe_suffix}",
        "QUARTO_TYPST_GATHER": bin_dir / f"typst-gather{exe_suffix}",
        "QUARTO_DART_SASS": bin_dir / f"sass{exe_suffix}",
    }
    for key, target in mapping.items():
        if target.exists():
            env[key] = str(target)
    env["QUARTO_PYTHON"] = sys.executable
    return env


def main() -> int:
    cfg = tomllib.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    default_dataset = str(cfg.get("dataset", "synthetic"))
    datasets = cfg.get("datasets", {})

    parser = argparse.ArgumentParser(
        description="Render reports/report.qmd for synthetic or real dataset."
    )
    parser.add_argument(
        "--dataset",
        choices=sorted(datasets.keys()) if datasets else ["synthetic", "real"],
        default=default_dataset,
        help=f"Dataset to render (default from config.toml: {default_dataset}).",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Destination HTML path (defaults to <datasets.<dataset>.out_dir>/report.html).",
    )
    args = parser.parse_args()

    out_dir = ROOT / datasets[args.dataset]["out_dir"]
    dest_html = Path(args.output) if args.output else out_dir / "report.html"
    if not dest_html.is_absolute():
        dest_html = ROOT / dest_html

    quarto_path = shutil.which("quarto")
    if not quarto_path:
        raise SystemExit("[render_report] quarto not found in PATH")
    quarto_bin = Path(quarto_path).resolve()
    env_root = Path(sys.executable).resolve().parent.parent
    env = _build_env(env_root)

    ver = subprocess.check_output(
        [str(quarto_bin), "--version"], text=True, env=env
    ).strip()
    env["MKR_QUARTO_VERSION"] = ver
    # Ensure Quarto -P parameter takes precedence cleanly when papermill is present.
    env.pop("MKR_DATASET", None)

    cmd = [
        str(quarto_bin),
        "render",
        str(REPORT_QMD),
        "-P",
        f"dataset:{args.dataset}",
    ]
    subprocess.run(cmd, cwd=str(ROOT), env=env, check=True)

    if not RENDERED_HTML.is_file():
        raise SystemExit(f"[render_report] expected HTML not found: {RENDERED_HTML}")
    dest_html.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(RENDERED_HTML), str(dest_html))
    print(
        f"[render_report] Quarto {ver} (dataset={args.dataset}) -> {dest_html} ({dest_html.stat().st_size} bytes)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
