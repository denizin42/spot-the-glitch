"""Filter raw benchmark downloads down to static images plus minimal ground truth.

Raw data is only ever read. Output is written in layouts the existing loaders understand.
"""

import io
import json
import os
import re
import shutil
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import pandas as pd
import pyarrow.parquet as pq
from PIL import Image

from spot_the_glitch.analysis.taxonomy import GlitchCategory

STATIC_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
# MPO is how Pillow reports some ordinary JPEGs that embed an extra preview picture.
FORMAT_EXTS = {"PNG": ".png", "JPEG": ".jpg", "MPO": ".jpg", "WEBP": ".webp", "BMP": ".bmp"}
MARKER = ".filtered_dataset"


class FilterError(Exception):
    """Raised when filtering cannot proceed safely."""


@dataclass
class FilterReport:
    """Outcome of filtering one dataset."""

    dataset: str
    applied: bool = False
    records_total: int = 0
    records_kept: int = 0
    removed_reasons: Dict[str, int] = field(default_factory=dict)
    files_before: int = 0
    files_kept: int = 0  # raw files retained as-is; GlitchBench images come out of parquet
    files_removed: int = 0
    files_written: int = 0  # images and metadata in the output
    bytes_before: int = 0
    bytes_after: int = 0
    problems: List[Dict[str, str]] = field(default_factory=list)

    @property
    def records_removed(self) -> int:
        return self.records_total - self.records_kept

    def to_dict(self) -> Dict[str, Any]:
        return {**asdict(self), "records_removed": self.records_removed}


def is_static_image(source: Union[bytes, Path]) -> Tuple[Optional[str], str]:
    """Fully decode an image. Returns (extension, "") if usable, else (None, reason)."""
    try:
        with Image.open(io.BytesIO(source) if isinstance(source, bytes) else source) as img:
            ext = FORMAT_EXTS.get(img.format or "")
            if ext is None:
                return None, f"not a static image format ({img.format})"
            if img.format != "MPO" and getattr(img, "n_frames", 1) > 1:
                return None, "animated image"
            img.load()
    except Exception as exc:  # Pillow raises many unrelated types on corrupt input
        return None, f"broken image ({type(exc).__name__})"
    return ext, ""


class _Run:
    """Collects outcomes, and writes files when a destination is given."""

    def __init__(self, report: FilterReport, raw: Path, dest: Optional[Path]):
        self.report, self.raw, self.dest = report, raw, dest
        self.reasons: Counter = Counter()
        self.ids: set = set()
        self.written: Dict[str, str] = {}
        self.raw_kept: set = set()
        self.checked: Dict[Path, str] = {}

    def problem(self, sample_id: str, problem: str, ref: str = "") -> None:
        self.report.problems.append({"id": sample_id, "problem": problem, "reference": ref})

    def reject(self, reason: str, sample_id: str = "", ref: str = "", broken: bool = False) -> None:
        self.reasons[reason] += 1
        if broken:
            self.problem(sample_id, reason, ref)

    def is_duplicate(self, sample_id: str) -> bool:
        key = sample_id.lower()  # Windows and macOS file names ignore case
        if key in self.ids:
            self.reject("duplicate sample id", sample_id, broken=True)
            return True
        self.ids.add(key)
        return False

    def check(self, path: Path, base: Path) -> str:
        """Return '' if path is a usable image inside base, else the reason it is not."""
        resolved = path.resolve()
        if not resolved.is_relative_to(base.resolve()):
            return "image path outside dataset"
        if not resolved.is_file():
            return "missing image"
        if resolved not in self.checked:
            self.checked[resolved] = is_static_image(resolved)[1]
        return self.checked[resolved]

    def add(self, rel: str, source: Union[bytes, Path]) -> None:
        key = rel.lower()
        identity = str(source.resolve()) if isinstance(source, Path) else ""
        if key in self.written:
            # Reference frames are shared between pairs; anything else is a name collision.
            if not identity or self.written[key] != identity:
                raise FilterError(f"Two different sources map to the same output file: {rel}")
            return
        self.written[key] = identity
        self.report.files_written += 1
        if isinstance(source, Path):
            self.report.bytes_after += source.stat().st_size
            self.raw_kept.add(source.resolve())
        else:
            self.report.bytes_after += len(source)
        if self.dest is not None:
            target = self.dest / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            if isinstance(source, Path):
                shutil.copyfile(source, target)
            else:
                target.write_bytes(source)

    def add_json(self, rel: str, records: List[Dict[str, Any]]) -> None:
        # ASCII escapes: the VideoGameQA loader opens JSON with the platform's default encoding.
        self.add(rel, (json.dumps(records, indent=2) + "\n").encode("ascii"))


def _safe_name(sample_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]", "_", sample_id)


def _label(value: Any) -> Optional[bool]:
    """Accept only real booleans or 0/1, so that e.g. the string "false" is never truthy."""
    return bool(value) if isinstance(value, (bool, int)) and value in (0, 1) else None


def _filter_videogameqa(run: _Run) -> None:
    shards = sorted((run.raw / "data").glob("test-*.parquet"))
    shards = shards or sorted(run.raw.glob("test*.parquet"))
    if not shards:
        raise FilterError(f"No VideoGameQA test parquet found under {run.raw}")

    kept = []
    for shard in shards:
        for row in pd.read_parquet(shard).to_dict("records"):
            run.report.records_total += 1
            sample_id = str(row["custom_id"])
            kind = str(row["media_type"]).lower()
            if kind not in {"image", "images"}:
                run.reject(f"non-image media ({kind})")
                continue
            try:
                truth = json.loads(row["ground_truth"])
            except (TypeError, ValueError):
                truth = None
            if not isinstance(truth, dict) or not (
                {"glitch_detected", "clipping_detected"} & set(truth)
            ):
                run.reject("no glitch/clipping label")
                continue
            media = row["media_path"]
            media = [str(m) for m in media] if media is not None else []
            if len(media) != 1:
                run.reject("multiple images" if media else "no image listed")
                continue
            if Path(media[0]).suffix.lower() not in STATIC_EXTS:
                run.reject("not a static image file")
                continue
            is_glitched = _label(truth.get("glitch_detected", truth.get("clipping_detected")))
            if is_glitched is None:
                run.reject("invalid or missing label", sample_id, broken=True)
                continue

            path = run.raw / "images" / sample_id / media[0]
            if not path.exists():
                folder = re.sub(r"^(\./)?image/", "images/", str(row["media_folder"]))
                path = run.raw / folder / media[0]
            reason = run.check(path, run.raw)
            if reason:
                run.reject(reason, sample_id, media[0], broken=True)
                continue
            if run.is_duplicate(sample_id):
                continue

            cats = row["question_categories"]
            cats = [str(c) for c in cats] if cats is not None else []
            if not is_glitched:
                category = GlitchCategory.CLEAN
            elif "clipping_detected" in truth or "ClippingDetection" in cats:
                category = GlitchCategory.CLIPPING
            else:
                category = GlitchCategory.from_str(" ".join(cats))
            name = _safe_name(sample_id) + path.suffix.lower()
            run.add(f"images/{name}", path)
            kept.append(
                {
                    "id": sample_id,
                    "image": name,
                    "is_glitched": is_glitched,
                    "glitch_type": category.value,
                    "source_categories": cats,
                }
            )
    run.report.records_kept = len(kept)
    run.add_json("annotations/test.json", kept)


def _filter_glitchbench(run: _Run) -> None:
    """Keep images and IDs only; the other columns are never even read."""
    shards = sorted((run.raw / "data").glob("*.parquet")) or sorted(run.raw.glob("*.parquet"))
    if not shards:
        raise FilterError(f"No GlitchBench parquet found under {run.raw}")

    kept = []
    for shard in shards:
        with pq.ParquetFile(shard) as parquet:
            for batch in parquet.iter_batches(batch_size=16, columns=["image", "id"]):
                for row in batch.to_pylist():
                    run.report.records_total += 1
                    sample_id = str(row["id"])
                    blob = (row["image"] or {}).get("bytes")
                    if not blob:
                        run.reject("missing image", sample_id, shard.name, broken=True)
                        continue
                    ext, reason = is_static_image(blob)
                    if ext is None:
                        run.reject(reason, sample_id, shard.name, broken=True)
                        continue
                    if run.is_duplicate(sample_id):
                        continue
                    rel = f"images/{_safe_name(sample_id)}{ext}"
                    run.add(rel, blob)
                    kept.append({"id": sample_id, "image": rel})
    run.report.records_kept = len(kept)
    run.add_json("ids.json", kept)


def _read_refglitch(raw: Path) -> List[Dict[str, Any]]:
    """Pick the same annotation file RefGlitchDataset would for the test split."""
    for name in ("test_pairs.json", "pairs.json"):
        if (raw / name).exists():
            data = json.loads((raw / name).read_text(encoding="utf-8"))
            return data if isinstance(data, list) else data.get("pairs", [])
    for path in [
        raw / "test.jsonl",
        raw / "godot_all_1000samples.jsonl",
        *sorted(raw.glob("*.jsonl")),
    ]:
        if path.exists():
            lines = path.read_text(encoding="utf-8").split("\n")
            return [json.loads(line) for line in lines if line.strip()]
    raise FilterError(f"No RefGlitch pairs.json or .jsonl found under {raw}")


def _filter_refglitch(run: _Run) -> None:
    records = _read_refglitch(run.raw)
    base = run.raw / "frames" if (run.raw / "frames").exists() else run.raw

    def rel_path(path: Path) -> str:
        return path.resolve().relative_to(base.resolve()).as_posix()

    kept = []
    for idx, rec in enumerate(records):
        run.report.records_total += 1
        # Row position is the loader's ID, so fix it before any row is dropped.
        sample_id = str(rec.get("id") or rec.get("sample_id") or f"refglitch_{idx}")
        test = rec.get("test_frame") or rec.get("test_path") or rec.get("image")
        if not test:
            run.reject("no image listed", sample_id, broken=True)
            continue
        is_glitched = _label(rec.get("is_glitched", rec.get("label")))
        if is_glitched is None:
            run.reject("invalid or missing label", sample_id, str(test), broken=True)
            continue
        path = base / str(test)
        reason = run.check(path, base)
        if reason:
            run.reject(reason, sample_id, str(test), broken=True)
            continue
        if run.is_duplicate(sample_id):
            continue

        ref = rec.get("reference_frame") or rec.get("ref_path") or rec.get("clean_frame")
        ref_rel = None
        if ref:
            ref_path = base / str(ref)
            ref_reason = run.check(ref_path, base)
            if ref_reason:
                # The test image is still usable without its reference; record the loss.
                label = "missing reference image" if ref_reason == "missing image" else ref_reason
                run.problem(sample_id, label, str(ref))
            else:
                ref_rel = rel_path(ref_path)
                run.add(f"frames/{ref_rel}", ref_path)

        source = rec.get("glitch_category") or rec.get("glitch_type") or rec.get("class")
        category = (
            GlitchCategory.from_str(str(source or "other")) if is_glitched else GlitchCategory.CLEAN
        )
        run.add(f"frames/{rel_path(path)}", path)
        kept.append(
            {
                "id": sample_id,
                "test_frame": rel_path(path),
                "reference_frame": ref_rel,
                "is_glitched": is_glitched,
                "glitch_category": category.value,
                "source_category": source,
            }
        )
    run.report.records_kept = len(kept)
    run.add_json("pairs.json", kept)


FILTERS: Dict[str, Callable[[_Run], None]] = {
    "videogameqa": _filter_videogameqa,
    "glitchbench": _filter_glitchbench,
    "refglitch": _filter_refglitch,
}


def _measure(root: Path) -> Tuple[int, int]:
    """Count dataset files and bytes, ignoring Hugging Face's download bookkeeping."""
    count = size = 0
    for current, dirs, files in os.walk(root):
        dirs[:] = [d for d in dirs if d != ".cache"]
        for name in files:
            count += 1
            size += (Path(current) / name).stat().st_size
    return count, size


def filter_dataset(
    name: str,
    raw_dir: Union[str, Path],
    output_dir: Union[str, Path],
    apply: bool = False,
    overwrite: bool = False,
) -> FilterReport:
    """Filter one dataset from raw_dir into output_dir/name. Writes nothing unless apply=True."""
    if name not in FILTERS:
        raise FilterError(f"Unknown dataset '{name}'. Available: {sorted(FILTERS)}")
    raw, out = Path(raw_dir).resolve(), Path(output_dir).resolve()
    if not raw.is_dir():
        raise FilterError(f"Raw dataset directory not found: {raw}")
    dest = out / name
    # A raw root holding datasets as siblings must not receive output either.
    if raw.name == name and (dest == raw or "raw" in out.parts):
        raise FilterError(f"Output must not be inside a raw data directory: {out}")
    if dest.is_relative_to(raw) or raw.is_relative_to(dest):
        raise FilterError(f"Output {dest} overlaps raw dataset {raw}")
    if apply and dest.exists():
        if not overwrite:
            raise FilterError(f"{dest} already exists; pass --overwrite to rebuild it")
        if not (dest / MARKER).is_file():
            raise FilterError(f"{dest} was not created by this filter; refusing to replace it")

    report = FilterReport(dataset=name, applied=apply)
    report.files_before, report.bytes_before = _measure(raw)
    # Build beside the destination so a failed run never leaves a half-written dataset.
    staging = out / f".staging-{name}"
    if apply:
        if staging.exists():
            if not (staging / MARKER).is_file():
                raise FilterError(f"{staging} was not created by this filter; remove it first")
            shutil.rmtree(staging)
        staging.mkdir(parents=True)
        (staging / MARKER).touch()
    run = _Run(report, raw, staging if apply else None)
    FILTERS[name](run)
    report.removed_reasons = dict(run.reasons)
    report.files_kept = len(run.raw_kept)
    report.files_removed = report.files_before - report.files_kept
    if apply:
        if dest.exists():
            shutil.rmtree(dest)
        staging.rename(dest)
    return report
