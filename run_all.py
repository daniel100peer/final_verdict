#!/usr/bin/env python3
"""
═══════════════════════════════════════════════════════════════════════════
  run_all.py — One-command Final Verdict pipeline runner
═══════════════════════════════════════════════════════════════════════════

  Runs the complete pipeline end-to-end in a single command:

    1. walkforward.py         — load SPY+VIX data, enrich indicators,
                                build ~11k strategies, fast golden run
                                (Numba-cached), pre-filter, parallel WFO
                                on Standard (Top-N) + Ensemble (K × T).
                                Produces: results/wfo_{standard,ensemble}_common_*.csv

    2. analyze_robustness.py  — reads the newest CSVs, computes
                                neighborhood/consensus/stability metrics,
                                generates the HTML report + summary CSV.
                                Produces: reports/robustness_report.html
                                          reports/robustness_summary.csv

  USAGE
    python run_all.py               # normal run (uses cached golden ledger if present)
    python run_all.py --force       # purge the golden ledger cache first — true
                                    #   "from scratch" rebuild of every backtest
    python run_all.py --open        # open the HTML report in your default browser
                                    #   when the pipeline finishes
    python run_all.py --force --open

  NOTES
    • Normal runs reuse the cached golden ledger (results/golden_*.pkl) — the
      WFO phase then takes ~2 minutes total. A forced rebuild without Numba
      can take 20+ minutes because every trade is re-simulated in pure Python.
    • Exit codes are propagated — if walkforward.py fails, analyze_robustness.py
      is not started.
═══════════════════════════════════════════════════════════════════════════
"""

import argparse
import os
import subprocess
import sys
import webbrowser
from datetime import datetime
from pathlib import Path


SCRIPT_DIR = Path(os.path.abspath(__file__)).parent
RESULTS_DIR = SCRIPT_DIR / "results"
REPORTS_DIR = SCRIPT_DIR / "reports"


# ─────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────

def banner(msg):
    line = "=" * 80
    print()
    print(line)
    print(f"  {msg}")
    print(line)


def purge_golden_cache():
    """Delete every cached golden ledger pickle so the next WFO run
    fully re-simulates every strategy from scratch."""
    pkls = sorted(RESULTS_DIR.glob("golden_*.pkl"))
    if not pkls:
        print("  no cached golden ledger found — nothing to purge")
        return
    for p in pkls:
        try:
            p.unlink()
            print(f"  removed {p.name}")
        except OSError as e:
            print(f"  could not remove {p.name}: {e}")
    print(f"  purged {len(pkls)} cached golden pickle(s)")


def run_step(step_name, script_name):
    """Run a sibling Python script; propagate its exit code on failure."""
    banner(f"STEP: {step_name}  →  python {script_name}")
    t0 = datetime.now()
    result = subprocess.run(
        [sys.executable, str(SCRIPT_DIR / script_name)],
        cwd=str(SCRIPT_DIR),
    )
    elapsed = (datetime.now() - t0).total_seconds()
    if result.returncode != 0:
        print(f"\n  ERROR: {script_name} failed with exit code "
              f"{result.returncode} after {elapsed:.1f}s.")
        print("         Aborting pipeline.")
        sys.exit(result.returncode)
    print(f"\n  {step_name} finished in {elapsed:.1f}s")


def _latest(pattern):
    """Return newest file matching glob pattern in results/, or None."""
    files = sorted(RESULTS_DIR.glob(pattern))
    return files[-1] if files else None


# ─────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="One-command Final Verdict pipeline runner.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Outputs:\n"
            "  results/wfo_standard_common_<ts>.csv\n"
            "  results/wfo_ensemble_common_<ts>.csv\n"
            "  results/golden_<ts>.pkl            (cached trade ledger)\n"
            "  reports/robustness_report.html\n"
            "  reports/robustness_summary.csv\n"
        ),
    )
    parser.add_argument(
        "--force", action="store_true",
        help="purge cached golden ledger before running (true from-scratch rebuild)",
    )
    parser.add_argument(
        "--open", dest="open_report", action="store_true",
        help="open the HTML report in the default browser when finished",
    )
    args = parser.parse_args()

    banner("FINAL VERDICT — Single-File Pipeline Runner")
    print(f"  Working directory : {SCRIPT_DIR}")
    print(f"  Python executable : {sys.executable}")
    print(f"  --force           : {args.force}")
    print(f"  --open            : {args.open_report}")

    RESULTS_DIR.mkdir(exist_ok=True)
    REPORTS_DIR.mkdir(exist_ok=True)

    pipeline_t0 = datetime.now()

    if args.force:
        banner("STEP: Purging golden-ledger cache (--force)")
        purge_golden_cache()

    # 1 — Walk-forward optimization
    run_step("Walk-forward optimization", "walkforward.py")

    # 2 — Robustness analysis
    run_step("Robustness analysis", "analyze_robustness.py")

    # Summary
    total_elapsed = (datetime.now() - pipeline_t0).total_seconds()
    banner(f"DONE  —  total pipeline time: {total_elapsed:.1f}s")

    std_csv = _latest("wfo_standard_common_*.csv") or _latest("wfo_standard_*.csv")
    ens_csv = _latest("wfo_ensemble_common_*.csv") or _latest("wfo_ensemble_*.csv")
    html = REPORTS_DIR / "robustness_report.html"
    summary_csv = REPORTS_DIR / "robustness_summary.csv"

    print(f"\n  Latest Standard CSV : {std_csv.name if std_csv else '(none)'}")
    print(f"  Latest Ensemble CSV : {ens_csv.name if ens_csv else '(none)'}")
    print(f"  Summary CSV         : {summary_csv if summary_csv.exists() else '(missing)'}")
    print(f"  HTML report         : {html if html.exists() else '(missing)'}")
    print(f"\n  Open in browser:")
    print(f"    file://{html.absolute()}")

    if args.open_report and html.exists():
        print("\n  Opening in default browser…")
        try:
            webbrowser.open(f"file://{html.absolute()}")
        except Exception as e:
            print(f"    (couldn't auto-open: {e})")


if __name__ == "__main__":
    main()
