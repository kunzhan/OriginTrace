from __future__ import annotations

import ast
import base64
import hashlib
import io
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
from PIL import Image


OPTION_COLUMNS = tuple("ABCDEFGHIJKLMNOPQRSTUVWXYZ")


def _cell_items(value: Any) -> list[str]:
    text = "" if value is None else str(value).strip()
    if not text:
        return []
    if text.startswith("[") and text.endswith("]"):
        try:
            parsed = ast.literal_eval(text)
        except (ValueError, SyntaxError):
            return [text]
        if isinstance(parsed, (list, tuple)):
            return [str(item).strip() for item in parsed if str(item).strip()]
    return [text]


@dataclass(frozen=True)
class MMMUSample:
    index: str
    task: str
    question: str
    hint: str
    options: dict[str, str]
    answer: str
    image_values: tuple[str, ...]
    image_paths: tuple[str, ...]

    def prompt(self) -> str:
        parts: list[str] = []
        if self.hint:
            parts.append(f"Hint: {self.hint}")
        parts.append(f"Question: {self.question}")
        if self.options:
            parts.append("Options:")
            parts.extend(f"{key}. {value}" for key, value in self.options.items())
            parts.append("Please select the correct answer from the options above.")
        return "\n".join(parts)


class MMMUDataset:
    def __init__(
        self,
        tsv_path: str | Path,
        split: str = "validation",
        task_field: str = "l2-category",
        limit_per_task: int | None = None,
    ) -> None:
        self.tsv_path = Path(tsv_path)
        if not self.tsv_path.is_file():
            raise FileNotFoundError(f"MMMU TSV does not exist: {self.tsv_path}")

        all_rows = pd.read_csv(
            self.tsv_path,
            sep="\t",
            dtype=str,
            keep_default_na=False,
        )
        required = {"index", "question", "answer", task_field}
        missing = sorted(required.difference(all_rows.columns))
        if missing:
            raise ValueError(f"TSV is missing required columns: {missing}")

        frame = all_rows
        if "split" in all_rows.columns:
            frame = all_rows[
                all_rows["split"].str.strip().str.casefold()
                == split.strip().casefold()
            ]
        elif split:
            raise ValueError("TSV has no 'split' column, so --split cannot be applied")

        if limit_per_task is not None:
            if limit_per_task <= 0:
                raise ValueError("--limit-per-task must be positive")
            frame = frame.groupby(task_field, sort=False, group_keys=False).head(
                limit_per_task
            )

        frame = frame.reset_index(drop=True)
        if frame.empty:
            raise ValueError(f"No rows remain after filtering split={split!r}")

        self.frame = frame
        self.task_field = task_field
        self._row_by_index = {
            str(row["index"]).strip(): row for _, row in all_rows.iterrows()
        }
        self.samples = [self._to_sample(row) for _, row in frame.iterrows()]

    def _to_sample(self, row: pd.Series) -> MMMUSample:
        options = {
            key: str(row[key]).strip()
            for key in OPTION_COLUMNS
            if key in row.index and str(row[key]).strip()
        }
        return MMMUSample(
            index=str(row["index"]).strip(),
            task=str(row[self.task_field]).strip(),
            question=str(row["question"]).strip(),
            hint=str(row.get("hint", "")).strip(),
            options=options,
            answer=str(row["answer"]).strip(),
            image_values=tuple(_cell_items(row.get("image", ""))),
            image_paths=tuple(_cell_items(row.get("image_path", ""))),
        )

    @property
    def tasks(self) -> list[str]:
        return sorted({sample.task for sample in self.samples})

    def task_counts(self) -> pd.Series:
        return pd.Series([sample.task for sample in self.samples]).value_counts().sort_index()

    def resolve_image_values(
        self, sample: MMMUSample, _visited: set[str] | None = None
    ) -> tuple[str, ...]:
        """Resolve VLMEvalKit's short index references to the actual image cell."""
        visited = set() if _visited is None else set(_visited)
        if sample.index in visited:
            raise ValueError(f"Cyclic image reference involving index {sample.index}")
        visited.add(sample.index)

        resolved: list[str] = []
        for value in sample.image_values:
            reference = value.strip()
            if len(reference) <= 64 and reference in self._row_by_index:
                target = self._to_sample(self._row_by_index[reference])
                resolved.extend(self.resolve_image_values(target, visited))
            else:
                resolved.append(value)
        return tuple(resolved)


class ImageMaterializer:
    """Decode TSV base64 images once and reuse the files across all layer runs."""

    def __init__(self, dataset: MMMUDataset, cache_dir: str | Path) -> None:
        self.dataset = dataset
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def materialize(self, sample: MMMUSample) -> list[Path]:
        values = list(self.dataset.resolve_image_values(sample))
        if not values and sample.image_paths:
            return [self._resolve_existing_path(item) for item in sample.image_paths]

        paths: list[Path] = []
        for ordinal, value in enumerate(values):
            existing = self._try_existing_path(value)
            if existing is not None:
                paths.append(existing)
                continue

            suffix = ".png"
            if ordinal < len(sample.image_paths):
                candidate_suffix = Path(sample.image_paths[ordinal]).suffix.lower()
                if candidate_suffix in {".png", ".jpg", ".jpeg", ".webp", ".bmp"}:
                    suffix = candidate_suffix
            digest = hashlib.sha1(
                f"{sample.index}:{ordinal}".encode("utf-8")
            ).hexdigest()[:16]
            output_path = self.cache_dir / f"{digest}{suffix}"
            if not output_path.is_file():
                self._decode_base64_image(value, output_path)
            paths.append(output_path)
        return paths

    def _try_existing_path(self, value: str) -> Path | None:
        if value.startswith("file://"):
            path = Path(value[7:])
            return path if path.is_file() else None
        if len(value) < 4096:
            path = Path(value)
            if path.is_file():
                return path.resolve()
            relative = self.dataset.tsv_path.parent / path
            if relative.is_file():
                return relative.resolve()
        return None

    def _resolve_existing_path(self, value: str) -> Path:
        path = self._try_existing_path(value)
        if path is None:
            raise FileNotFoundError(
                f"Image path from row cannot be resolved relative to "
                f"{self.dataset.tsv_path.parent}: {value}"
            )
        return path

    @staticmethod
    def _decode_base64_image(value: str, output_path: Path) -> None:
        payload = value
        if value.startswith("data:image") and "," in value:
            payload = value.split(",", 1)[1]
        try:
            raw = base64.b64decode(payload, validate=False)
            with Image.open(io.BytesIO(raw)) as image:
                image.convert("RGB").save(output_path)
        except Exception as exc:
            raise ValueError(
                f"Failed to decode an image into {output_path}"
            ) from exc


_SPACE_RE = re.compile(r"\s+")
_NON_WORD_RE = re.compile(r"[^\w]+", flags=re.UNICODE)


def normalize_text(value: str) -> str:
    value = _SPACE_RE.sub(" ", value.strip().casefold())
    return _NON_WORD_RE.sub("", value)


def extract_option_letter(
    prediction: str, options: dict[str, str] | set[str]
) -> str:
    valid_options = set(options)
    text = prediction.strip().upper()
    if text in valid_options:
        return text

    patterns = (
        r"(?:FINAL\s+ANSWER|ANSWER|OPTION|CHOICE|答案|选项|选择)\s*(?:IS|:|：|-)?\s*[\(\[]?([A-Z])",
        r"[\(\[]([A-Z])[\)\]]",
        r"\b([A-Z])\b",
    )
    for pattern in patterns:
        matches = re.findall(pattern, text)
        matches = [letter for letter in matches if letter in valid_options]
        if matches:
            return matches[-1]

    if isinstance(options, dict):
        normalized_prediction = normalize_text(prediction)
        content_matches = [
            key
            for key, value in options.items()
            if normalize_text(value)
            and normalize_text(value) in normalized_prediction
        ]
        if len(content_matches) == 1:
            return content_matches[0]
    return ""


def score_prediction(sample: MMMUSample, prediction: str) -> tuple[str, bool]:
    gold = sample.answer.strip()
    upper_gold = gold.upper()
    valid_options = set(sample.options)
    if upper_gold in valid_options and len(upper_gold) == 1:
        parsed = extract_option_letter(prediction, sample.options)
        return parsed, parsed == upper_gold

    parsed = prediction.strip()
    normalized_gold = normalize_text(gold)
    normalized_prediction = normalize_text(parsed)
    if not normalized_gold:
        return parsed, False
    exact = normalized_prediction == normalized_gold
    explicit = normalize_text(f"the answer is {gold}") == normalized_prediction
    return parsed, exact or explicit
