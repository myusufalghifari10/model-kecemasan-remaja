"""Render reports/report.qmd into outputs/reproduce_demo/report.html.

Repairs unquoted QUARTO_* env vars when the Pixi environment lives under a path
with spaces (an upstream conda-forge quarto activate.d quirk) before invoking
Quarto.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPORT_QMD = ROOT / "reports" / "report.qmd"
RENDERED_HTML = ROOT / "reports" / "report.html"
DEST_HTML = ROOT / "outputs" / "reproduce_demo" / "report.html"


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

    subprocess.run(
        [str(quarto_bin), "render", str(REPORT_QMD)],
        cwd=str(ROOT),
        env=env,
        check=True,
    )

    if not RENDERED_HTML.is_file():
        raise SystemExit(f"[render_report] expected HTML not found: {RENDERED_HTML}")
    DEST_HTML.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(RENDERED_HTML), str(DEST_HTML))
    print(
        f"[render_report] Quarto {ver} -> {DEST_HTML} ({DEST_HTML.stat().st_size} bytes)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
