"""Zero-key replay detector for loading teammate or cached VLM evaluation artifacts."""

import json
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from spot_the_glitch import __version__, format_semver_tag
from spot_the_glitch.analysis.taxonomy import GlitchCategory
from spot_the_glitch.datasets.base import GlitchSample
from spot_the_glitch.models.base import BaseGlitchDetector, PredictionResult


class SavedEvalReplayDetector(BaseGlitchDetector):
    """Replays saved eval_v*.json or .ckpt_v*.jsonl VLM predictions without an API key."""

    is_replay: bool = True

    def __init__(
        self,
        model_name: str,
        output_dir: Optional[Path] = None,
        artifact_version: str = __version__,
        paradigm: str = "zero-shot",
        run_tag: Optional[str] = None,
    ) -> None:
        super().__init__(model_name=model_name)
        self.output_dir = Path(output_dir) if output_dir is not None else Path("outputs")
        self.artifact_version = format_semver_tag(artifact_version)
        self.paradigm = paradigm
        self.run_tag = run_tag
        self._cache: Dict[
            Tuple[str, Optional[str]],
            Tuple[Dict[Tuple[Optional[str], str], Dict[str, Any]], Dict[str, Dict[str, Any]]],
        ] = {}

    @staticmethod
    def _safe_model_name(model_name: str) -> str:
        return model_name.replace("/", "_")

    @classmethod
    def _candidate_paths(
        cls,
        output_dir: Path,
        artifact_version: str,
        model_name: str,
        paradigm: str,
        run_tag: Optional[str] = None,
    ) -> Tuple[Path, Path]:
        ver = format_semver_tag(artifact_version)
        safe = cls._safe_model_name(model_name)
        tag_prefix = f"{run_tag}_" if run_tag else ""
        eval_path = output_dir / f"eval_{ver}_{tag_prefix}{safe}_{paradigm}.json"
        ckpt_path = output_dir / f".ckpt_{ver}_{tag_prefix}{safe}_{paradigm}.jsonl"
        return eval_path, ckpt_path

    @classmethod
    def has_saved_artifacts(
        cls,
        model_name: str,
        output_dir: Path,
        artifact_version: str = __version__,
    ) -> bool:
        """Return True if any eval JSON or checkpoint JSONL exists for this model & version."""
        out_dir = Path(output_dir)
        if not out_dir.exists():
            return False
        ver = format_semver_tag(artifact_version)
        safe = cls._safe_model_name(model_name)
        return any(out_dir.glob(f"eval_{ver}_*{safe}_*.json")) or any(
            out_dir.glob(f".ckpt_{ver}_*{safe}_*.jsonl")
        )

    def has_artifact(self, paradigm: str, run_tag: Optional[str] = None) -> bool:
        """Return True if a saved eval JSON or checkpoint JSONL exists for (paradigm, run_tag)."""
        eval_path, ckpt_path = self._candidate_paths(
            self.output_dir, self.artifact_version, self.model_name, paradigm, run_tag
        )
        return eval_path.exists() or ckpt_path.exists()

    def _load_records(
        self, paradigm: str, run_tag: Optional[str]
    ) -> Tuple[Dict[Tuple[Optional[str], str], Dict[str, Any]], Dict[str, Dict[str, Any]]]:
        cache_key = (paradigm, run_tag)
        if cache_key in self._cache:
            return self._cache[cache_key]

        eval_path, ckpt_path = self._candidate_paths(
            self.output_dir, self.artifact_version, self.model_name, paradigm, run_tag
        )
        records: list[Dict[str, Any]] = []
        if eval_path.exists():
            payload = json.loads(eval_path.read_text(encoding="utf-8"))
            raw_preds = payload.get("predictions", [])
            if isinstance(raw_preds, list):
                records = [r for r in raw_preds if isinstance(r, dict)]
        elif ckpt_path.exists():
            for line in ckpt_path.read_text(encoding="utf-8").splitlines():
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    rec = json.loads(stripped)
                    if isinstance(rec, dict):
                        records.append(rec)
                except json.JSONDecodeError:
                    continue
        else:
            raise FileNotFoundError(
                f"No saved eval or checkpoint artifact found for {self.model_name} "
                f"(paradigm={paradigm!r}, run_tag={run_tag!r}) in {self.output_dir}"
            )

        by_key: Dict[Tuple[Optional[str], str], Dict[str, Any]] = {}
        by_id: Dict[str, Dict[str, Any]] = {}
        for rec in records:
            sid = str(rec.get("sample_id", ""))
            if not sid:
                continue
            by_key[(rec.get("image_path"), sid)] = rec
            by_id[sid] = rec

        self._cache[cache_key] = (by_key, by_id)
        return by_key, by_id

    def predict(self, sample: GlitchSample) -> PredictionResult:
        """Replay a single prediction from the saved artifact for (paradigm, run_tag)."""
        by_key, by_id = self._load_records(self.paradigm, self.run_tag)
        rec = by_key.get((str(sample.image_path), sample.sample_id)) or by_id.get(sample.sample_id)
        if rec is None:
            raise KeyError(
                f"Sample {sample.sample_id!r} not found in saved artifact for "
                f"{self.model_name} (paradigm={self.paradigm!r}, run_tag={self.run_tag!r})"
            )

        raw_type = rec.get("predicted_type")
        is_glitched = bool(rec.get("is_glitched", False))
        predicted_type = (
            GlitchCategory.from_str(str(raw_type))
            if raw_type is not None
            else (GlitchCategory.OTHER if is_glitched else GlitchCategory.CLEAN)
        )
        metadata = rec.get("metadata") if isinstance(rec.get("metadata"), dict) else {}
        return PredictionResult(
            sample_id=sample.sample_id,
            is_glitched=is_glitched,
            confidence=float(rec.get("confidence", 0.5)),
            predicted_type=predicted_type,
            explanation=str(rec.get("explanation", "")),
            latency_ms=float(rec.get("latency_ms", 0.0)),
            prompt_tokens=int(rec.get("prompt_tokens", 0)),
            completion_tokens=int(rec.get("completion_tokens", 0)),
            metadata=dict(metadata),
        )
