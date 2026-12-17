"""Save the study's figures and interface screenshots as PNG files for the thesis.

    .venv\\Scripts\\python.exe scripts\\export_figures.py            # writes thesis/figures/ui/

Starts the demonstration interface on a free port and photographs it with the Edge or Chrome
browser that is already on this computer. Nothing is sent to the internet.
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
import tempfile
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ui"))
import app  # noqa: E402

BROWSERS = [Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
            Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
            Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")]
# file name: (address, width in page pixels, fixed height or None for the whole page)
SHOTS = {
    "fig_accuracy": ("?figure=accuracy", 720, None),
    "fig_traps_and_warnings": ("?figure=traps", 820, None),
    "fig_planned_comparisons": ("?figure=tests", 760, None),
    "fig_error_groups": ("?figure=errors", 720, None),
    "fig_every_question_medium_ai": ("?figure=grid&model=qwen3:8b", 900, None),
    "fig_every_question_small_ai": ("?figure=grid&model=qwen3:4b-instruct", 900, None),
    "ui_answer": ("?id=S054&tab=answer", 1240, None),
    "ui_checks": ("?id=S054&tab=checks", 1240, None),
    "ui_five_systems": ("?id=S054&tab=five", 1240, None),
    "ui_workings": ("?id=S054&tab=work", 1240, None),
    "ui_study_headline": ("?view=study", 1240, 478),
    "ui_study_results": ("?view=study", 1240, None),
    "ui_answer_real_data": ("?id=R005&tab=answer", 1240, None),
}


def browse(browser: Path, profile: str, *args: str) -> str:
    cmd = [str(browser), "--headless=new", "--disable-gpu", "--hide-scrollbars", "--no-first-run", "--disable-extensions",
           f"--user-data-dir={profile}", "--virtual-time-budget=15000", *args]
    return subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120).stdout


def main() -> None:
    ap = argparse.ArgumentParser(description="Export thesis figures and screenshots")
    ap.add_argument("--out", type=Path, default=ROOT / "thesis" / "figures" / "ui")
    ap.add_argument("--scale", type=int, default=3, help="3 gives about 300 dpi across an A4 text column")
    ap.add_argument("--id", help="photograph another question instead, for example S050")
    args = ap.parse_args()
    browser = next((b for b in BROWSERS if b.exists()), None) or sys.exit("Edge or Chrome was not found.")
    shots = SHOTS if not args.id else {f"ui_{args.id}_{t}": (f"?id={args.id}&tab={t}", 1240, None)
                                       for t in ("answer", "checks", "five", "work")}
    args.out.mkdir(parents=True, exist_ok=True)
    app.Handler.timeout = 30
    server = ThreadingHTTPServer(("127.0.0.1", 0), app.Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as profile:
        for name, (query, width, height) in shots.items():
            url = f"http://127.0.0.1:{server.server_port}/{query}"
            if height is None:  # ask the page how tall it is at this width
                dom = browse(browser, profile, f"--window-size={width},800", "--dump-dom", url)
                found = re.search(r'data-height="(\d+)"', dom)
                if not found:
                    sys.exit(f"{name}: the page did not finish loading")
                height = int(found[1])
            target = args.out / f"{name}.png"
            target.unlink(missing_ok=True)
            browse(browser, profile, f"--window-size={width},{height}", f"--force-device-scale-factor={args.scale}",
                   f"--screenshot={target}", url)
            print(f"{target.name}: {'saved' if target.exists() else 'FAILED'} ({width * args.scale} x {height * args.scale})", flush=True)
    server.shutdown()


if __name__ == "__main__":
    main()
