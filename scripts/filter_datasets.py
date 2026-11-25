#!/usr/bin/env python3
"""Filter raw benchmarks to static images + minimal labels. Dry run unless --apply is given.

Exit codes: 0 = clean, 1 = finished with missing/broken references, 2 = could not run.
"""

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from spot_the_glitch.datasets.filtering import (  # noqa: E402
    FILTERS,
    FilterError,
    filter_dataset,
)

# Full Hugging Face repository sizes, measured 2026-11-24. Local "before" can be smaller because
# download_datasets.sh skips videos.
HUB_BYTES = {
    "videogameqa": 33_407_318_165,
    "glitchbench": 686_307_228,
    "refglitch": 11_659_477_782,
}
MAX_LISTED = 20


def human(size: float) -> str:
    for unit in ("B", "KB", "MB"):
        if size < 1000:
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1000
    return f"{size:.2f} GB"


def print_report(rep) -> None:
    print(f"\n[{rep.dataset}]")
    print(
        f"  Records : {rep.records_total} total | {rep.records_kept} kept"
        f" | {rep.records_removed} removed"
    )
    for reason, count in sorted(rep.removed_reasons.items(), key=lambda kv: -kv[1]):
        print(f"            - {count:>5}  {reason}")
    print(
        f"  Files   : {rep.files_before} raw | {rep.files_kept} kept | {rep.files_removed} removed"
        f" | {rep.files_written} in output"
    )
    print(
        f"  Storage : {human(rep.bytes_before)} local raw -> {human(rep.bytes_after)} filtered"
        f" (full upstream repo: {human(HUB_BYTES[rep.dataset])})"
    )
    print(f"  Missing/broken references: {len(rep.problems)}")
    for p in rep.problems[:MAX_LISTED]:
        print(f"            - {p['id']}: {p['problem']} {p['reference']}".rstrip())
    if len(rep.problems) > MAX_LISTED:
        more = len(rep.problems) - MAX_LISTED
        print(f"            ... {more} more (--apply saves them all to filter_report.json)")


def main(argv=None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")  # Windows consoles may not be UTF-8
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=REPO_ROOT / "data" / "raw")
    parser.add_argument(
        "--output-dir", type=Path, default=REPO_ROOT / "data" / "processed" / "filtered_images"
    )
    parser.add_argument("--dataset", nargs="+", choices=list(FILTERS), default=list(FILTERS))
    parser.add_argument("--apply", action="store_true", help="Write the filtered dataset")
    parser.add_argument(
        "--overwrite", action="store_true", help="Replace earlier output of this script"
    )
    args = parser.parse_args(argv)

    print(
        "=== Dataset filter: " + ("APPLY" if args.apply else "DRY RUN (nothing written)") + " ==="
    )
    print(f"Raw    : {args.raw_dir}\nOutput : {args.output_dir}")
    reports, failed = [], False
    for name in args.dataset:
        raw = args.raw_dir / name
        if not raw.is_dir() or not any(raw.iterdir()):
            print(f"\n[{name}] SKIPPED: no raw data at {raw}")
            continue
        try:
            rep = filter_dataset(name, raw, args.output_dir, args.apply, args.overwrite)
        except FilterError as exc:
            print(f"\n[{name}] FAILED: {exc}")
            failed = True
            continue
        reports.append(rep)
        print_report(rep)

    if not reports:
        print("\nNothing was filtered.")
        return 2
    before, after = sum(r.bytes_before for r in reports), sum(r.bytes_after for r in reports)
    print(
        f"\n=== Total: {sum(r.records_kept for r in reports)} records kept,"
        f" {sum(r.records_removed for r in reports)} removed | {human(before)} -> {human(after)} ==="
    )
    if args.apply:
        path = args.output_dir / "filter_report.json"
        # Merge so that filtering one dataset does not erase the others' reports.
        data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"datasets": {}}
        data["datasets"].update({r.dataset: r.to_dict() for r in reports})
        path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        print(f"Report saved to {path}")
    if failed:
        return 2
    return 1 if any(r.problems for r in reports) else 0


if __name__ == "__main__":
    raise SystemExit(main())
