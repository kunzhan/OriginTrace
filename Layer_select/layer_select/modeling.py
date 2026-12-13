from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import torch

from .dataset import MMMUSample


LOGGER = logging.getLogger(__name__)


def _torch_dtype(name: str) -> torch.dtype | str:
    mapping: dict[str, torch.dtype | str] = {
        "auto": "auto",
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    try:
        return mapping[name]
    except KeyError as exc:
        raise ValueError(f"Unsupported dtype: {name}") from exc


class Qwen2VLEvaluator:
    def __init__(
        self,
        model_path: str,
        dtype: str = "bfloat16",
        attn_implementation: str = "sdpa",
        device_map: str = "auto",
        max_new_tokens: int = 2048,
        min_pixels: int | None = None,
        max_pixels: int | None = None,
        enable_thinking: bool = False,
    ) -> None:
        del enable_thinking
        try:
            from qwen_vl_utils import process_vision_info
            from transformers import (
                Qwen2VLForConditionalGeneration,
                Qwen2VLProcessor,
            )
        except ImportError as exc:
            raise RuntimeError(
                "Missing Qwen2-VL dependencies. Run: pip install -r requirements.txt"
            ) from exc

        processor_kwargs: dict[str, Any] = {}
        if min_pixels is not None:
            processor_kwargs["min_pixels"] = min_pixels
        if max_pixels is not None:
            processor_kwargs["max_pixels"] = max_pixels
        self.processor = Qwen2VLProcessor.from_pretrained(
            model_path, **processor_kwargs
        )

        model_kwargs: dict[str, Any] = {
            "torch_dtype": _torch_dtype(dtype),
            "device_map": device_map,
        }
        if attn_implementation != "auto":
            model_kwargs["attn_implementation"] = attn_implementation
        LOGGER.info("Loading Qwen2-VL from %s", model_path)
        self.model = Qwen2VLForConditionalGeneration.from_pretrained(
            model_path, **model_kwargs
        )
        self.model.eval()
        self.process_vision_info = process_vision_info
        self.max_new_tokens = max_new_tokens

    @property
    def input_device(self) -> torch.device:
        return next(self.model.parameters()).device

    def generate(self, sample: MMMUSample, image_paths: list[Path]) -> str:
        content: list[dict[str, Any]] = [
            {"type": "image", "image": path.resolve().as_uri()}
            for path in image_paths
        ]
        content.append({"type": "text", "text": sample.prompt()})
        messages = [{"role": "user", "content": content}]

        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs, video_inputs = self.process_vision_info(messages)
        inputs = self.processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        )
        inputs = inputs.to(self.input_device)

        with torch.inference_mode():
            generated_ids = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                use_cache=True,
            )
        trimmed = [
            output_ids[len(input_ids) :]
            for input_ids, output_ids in zip(inputs.input_ids, generated_ids)
        ]
        return self.processor.batch_decode(
            trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0].strip()


class Qwen3_5Evaluator:
    """Official Transformers multimodal inference path for Qwen3.5."""

    def __init__(
        self,
        model_path: str,
        dtype: str = "bfloat16",
        attn_implementation: str = "sdpa",
        device_map: str = "auto",
        max_new_tokens: int = 64,
        min_pixels: int | None = None,
        max_pixels: int | None = None,
        enable_thinking: bool = False,
    ) -> None:
        try:
            import transformers
            from transformers import AutoConfig, AutoProcessor
        except ImportError as exc:
            raise RuntimeError(
                "Qwen3.5 requires its separate environment. Run: "
                "pip install -r requirements-qwen35.txt"
            ) from exc

        processor_kwargs: dict[str, Any] = {}
        if min_pixels is not None:
            processor_kwargs["min_pixels"] = min_pixels
        if max_pixels is not None:
            processor_kwargs["max_pixels"] = max_pixels
        self.processor = AutoProcessor.from_pretrained(
            model_path, **processor_kwargs
        )

        config = AutoConfig.from_pretrained(model_path)
        architectures = getattr(config, "architectures", None) or []
        architecture = architectures[0] if architectures else ""
        model_class = getattr(transformers, architecture, None)
        if model_class is None:
            model_class = getattr(
                transformers, "Qwen3_5ForConditionalGeneration", None
            )
        if model_class is None:
            raise RuntimeError(
                "Installed Transformers has no Qwen3.5 multimodal model class. "
                "Install requirements-qwen35.txt in a separate environment."
            )

        model_kwargs: dict[str, Any] = {
            "dtype": _torch_dtype(dtype),
            "device_map": device_map,
        }
        if attn_implementation != "auto":
            model_kwargs["attn_implementation"] = attn_implementation
        LOGGER.info(
            "Loading Qwen3.5 from %s with %s", model_path, model_class.__name__
        )
        self.model = model_class.from_pretrained(model_path, **model_kwargs)
        self.model.eval()
        self.max_new_tokens = max_new_tokens
        self.enable_thinking = enable_thinking

    @property
    def input_device(self) -> torch.device:
        return next(self.model.parameters()).device

    def generate(self, sample: MMMUSample, image_paths: list[Path]) -> str:
        # Transformers 5.x AutoProcessor accepts a filesystem path here, but
        # does not treat file:// URIs as local files (it may try base64 decode).
        content: list[dict[str, Any]] = [
            {"type": "image", "image": str(path.resolve())}
            for path in image_paths
        ]
        content.append({"type": "text", "text": sample.prompt()})
        messages = [{"role": "user", "content": content}]

        inputs = self.processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
            enable_thinking=self.enable_thinking,
        )
        inputs = inputs.to(self.input_device)
        with torch.inference_mode():
            generated_ids = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                use_cache=True,
            )
        trimmed = [
            output_ids[len(input_ids) :]
            for input_ids, output_ids in zip(inputs.input_ids, generated_ids)
        ]
        return self.processor.batch_decode(
            trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0].strip()


def create_evaluator(model_family: str, **kwargs: Any) -> Any:
    evaluator_class = {
        "qwen2_vl": Qwen2VLEvaluator,
        "qwen3_5": Qwen3_5Evaluator,
    }[model_family]
    return evaluator_class(**kwargs)
