from __future__ import annotations

import argparse
import json
import logging
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from tqdm import tqdm

from .dataset import ImageMaterializer, MMMUDataset, score_prediction
from .intervention import (
    bypass_full_block,
    bypass_self_attention,
    find_decoder_layers,
    resolve_layer_selection,
)
from .metrics import write_analysis
from .modeling import create_evaluator
from .storage import PredictionStore
from .visualize import write_visualizations


LOGGER = logging.getLogger("layer_select")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate Qwen multimodal decoder layers on MMMU using either "
            "complete-block identity bypass or attention/token-mixer bypass."
        )
    )
    parser.add_argument(
        "--model-path",
        default="Qwen/Qwen2-VL-2B-Instruct",
        help="Hugging Face model id or local model directory.",
    )
    parser.add_argument(
        "--model-family",
        choices=["qwen2_vl", "qwen3_5"],
        default="qwen2_vl",
        help="Selects the model/processor loading backend.",
    )
    parser.add_argument(
        "--data-path",
        default="PATH/LMUData/MMMU_DEV_VAL.tsv",
    )
    parser.add_argument(
        "--output-dir",
        help="Defaults to a separate directory for each intervention mode.",
    )
    parser.add_argument(
        "--intervention",
        choices=["full_block", "self_attn", "attention"],
        default="full_block",
        help="Intervene on the complete block or only its attention sublayer.",
    )
    parser.add_argument("--split", default="validation")
    parser.add_argument(
        "--task-field",
        default="l2-category",
        help=(
            "TSV column defining proxy tasks; MMMU l2-category gives "
            "30 subject tasks, while category gives 6 broad domains."
        ),
    )
    parser.add_argument(
        "--layers",
        default="all",
        help="Zero-based indexes: all, 0-27, or 0,3,7-10.",
    )
    parser.add_argument(
        "--exclude-layers",
        default="",
        help="Zero-based indexes removed from --layers, e.g. 0 or 0,3-5.",
    )
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--epsilon", type=float, default=1e-8)
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=2048,
        help="Matches the original Qwen2-VL VLMEvalKit wrapper default.",
    )
    parser.add_argument(
        "--dtype",
        choices=["auto", "bfloat16", "float16", "float32"],
        default="bfloat16",
    )
    parser.add_argument(
        "--attn-implementation",
        choices=["auto", "sdpa", "eager", "flash_attention_2"],
        default="sdpa",
    )
    parser.add_argument("--device-map", default="auto")
    parser.add_argument("--min-pixels", type=int)
    parser.add_argument("--max-pixels", type=int)
    parser.add_argument(
        "--limit-per-task",
        type=int,
        help="Debug only: evaluate at most this many rows per task.",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--enable-thinking",
        action="store_true",
        help="Enable Qwen3.5 thinking mode; disabled by default for evaluation.",
    )
    parser.add_argument("--log-level", default="INFO")
    parser.add_argument(
        "--inspect-data-only",
        action="store_true",
        help="Read/filter the TSV and write task counts without loading a model.",
    )
    return parser


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _manifest_payload(args: argparse.Namespace, sample_count: int) -> dict[str, Any]:
    payload = {
        "model_path": args.model_path,
        "data_path": str(Path(args.data_path).resolve()),
        "split": args.split,
        "task_field": args.task_field,
        "sample_count": sample_count,
        "limit_per_task": args.limit_per_task,
        "max_new_tokens": args.max_new_tokens,
        "dtype": args.dtype,
        "attn_implementation": args.attn_implementation,
        "min_pixels": args.min_pixels,
        "max_pixels": args.max_pixels,
        "intervention": {
            "full_block": "complete_block_residual_identity_bypass",
            "self_attn": "self_attention_output_zero_bypass",
            "attention": "hybrid_attention_token_mixer_output_zero_bypass",
        }[args.intervention],
        "selection_metric": "General Response-Aware score (S_GRA)",
        "layer_indexing": "prediction filenames and CLI are zero-based",
    }
    if args.model_family == "qwen3_5":
        payload["model_family"] = args.model_family
        payload["enable_thinking"] = args.enable_thinking
    return payload


def _check_or_write_manifest(path: Path, payload: dict[str, Any]) -> None:
    if path.is_file():
        existing = json.loads(path.read_text(encoding="utf-8"))
        if existing != payload:
            raise RuntimeError(
                f"Output directory belongs to a different run configuration: {path}. "
                "Use a different --output-dir."
            )
        return
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _evaluate_run(
    name: str,
    evaluator: Any,
    dataset: MMMUDataset,
    images: ImageMaterializer,
    store: PredictionStore,
) -> None:
    pending = [sample for sample in dataset.samples if not store.has(sample.index)]
    LOGGER.info(
        "%s: %d/%d samples already complete; %d pending",
        name,
        len(dataset.samples) - len(pending),
        len(dataset.samples),
        len(pending),
    )
    for sample in tqdm(pending, desc=name, dynamic_ncols=True):
        image_paths = images.materialize(sample)
        prediction = evaluator.generate(sample, image_paths)
        parsed, correct = score_prediction(sample, prediction)
        store.append(
            {
                "index": sample.index,
                "task": sample.task,
                "answer": sample.answer,
                "prediction": prediction,
                "parsed_prediction": parsed,
                "correct": bool(correct),
            }
        )


def main() -> None:
    args = build_parser().parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper()),
        format="%(asctime)s | %(levelname)s | %(message)s",
    )
    if args.top_k <= 0:
        raise ValueError("--top-k must be positive")
    _set_seed(args.seed)

    if args.output_dir is None:
        suffix = {
            "full_block": "full_block",
            "self_attn": "self_attn",
            "attention": "attention",
        }[args.intervention]
        model_prefix = {
            "qwen2_vl": "qwen2vl",
            "qwen3_5": "qwen35",
        }[args.model_family]
        args.output_dir = f"./outputs/{model_prefix}_mmmu_{suffix}_30tasks"
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    prediction_dir = output_dir / "predictions"
    prediction_dir.mkdir(parents=True, exist_ok=True)

    dataset = MMMUDataset(
        args.data_path,
        split=args.split,
        task_field=args.task_field,
        limit_per_task=args.limit_per_task,
    )
    counts = dataset.task_counts()
    counts.rename("sample_count").to_csv(
        output_dir / "task_sample_counts.csv",
        header=True,
        index_label="task",
    )
    LOGGER.info(
        "Loaded %d samples across %d tasks from split=%s",
        len(dataset.samples),
        len(dataset.tasks),
        args.split,
    )
    LOGGER.info("Samples per task: %s", counts.to_dict())
    if args.inspect_data_only:
        print(
            json.dumps(
                {
                    "data_path": str(Path(args.data_path).resolve()),
                    "split": args.split,
                    "task_field": args.task_field,
                    "total_samples": len(dataset.samples),
                    "task_count": len(dataset.tasks),
                    "samples_per_task": counts.to_dict(),
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return

    _check_or_write_manifest(
        output_dir / "run_manifest.json",
        _manifest_payload(args, len(dataset.samples)),
    )

    images = ImageMaterializer(dataset, output_dir / "image_cache")
    evaluator = create_evaluator(
        model_family=args.model_family,
        model_path=args.model_path,
        dtype=args.dtype,
        attn_implementation=args.attn_implementation,
        device_map=args.device_map,
        max_new_tokens=args.max_new_tokens,
        min_pixels=args.min_pixels,
        max_pixels=args.max_pixels,
        enable_thinking=args.enable_thinking,
    )
    layers, layer_path = find_decoder_layers(evaluator.model)
    selected_layers, excluded_layers = resolve_layer_selection(
        args.layers, args.exclude_layers, len(layers)
    )
    (output_dir / "evaluation_scope.json").write_text(
        json.dumps(
            {
                "model_family": args.model_family,
                "layer_count": len(layers),
                "layer_indexing": "zero-based",
                "requested_layers": args.layers,
                "requested_exclusions": args.exclude_layers,
                "excluded_layers_0based": excluded_layers,
                "evaluated_layers_0based": selected_layers,
                "evaluated_layers_1based": [
                    index + 1 for index in selected_layers
                ],
                "layer_token_mixers": {
                    str(index): (
                        "self_attn"
                        if hasattr(layer, "self_attn")
                        else "linear_attn"
                        if hasattr(layer, "linear_attn")
                        else "unknown"
                    )
                    for index, layer in enumerate(layers)
                },
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    LOGGER.info(
        "Located %d decoder blocks at %s; intervention=%s; "
        "excluded=%s; evaluating=%s",
        len(layers),
        layer_path,
        args.intervention,
        excluded_layers,
        selected_layers,
    )

    intervention_context = {
        "full_block": bypass_full_block,
        "self_attn": bypass_self_attention,
        "attention": bypass_self_attention,
    }[args.intervention]
    intervention_label = {
        "full_block": "complete block",
        "self_attn": "self-attention sublayer",
        "attention": "attention/token-mixer sublayer",
    }[args.intervention]

    baseline_store = PredictionStore(prediction_dir / "baseline.jsonl")
    _evaluate_run("baseline", evaluator, dataset, images, baseline_store)

    expected_indexes = {sample.index for sample in dataset.samples}
    layer_stores: dict[int, PredictionStore] = {}
    for checkpoint in prediction_dir.glob("layer_*.jsonl"):
        try:
            layer_index = int(checkpoint.stem.removeprefix("layer_"))
        except ValueError:
            continue
        existing_store = PredictionStore(checkpoint)
        if (
            layer_index in selected_layers
            and expected_indexes.issubset(existing_store.records)
        ):
            layer_stores[layer_index] = existing_store

    for layer_index in selected_layers:
        store = layer_stores.get(layer_index)
        if store is None:
            store = PredictionStore(
                prediction_dir / f"layer_{layer_index:02d}.jsonl"
            )
        with intervention_context(evaluator.model, layer_index) as module_name:
            LOGGER.info(
                "Bypassing %s at layer %d (1-based L%d): %s",
                intervention_label,
                layer_index,
                layer_index + 1,
                module_name,
            )
            _evaluate_run(
                f"layer {layer_index} bypass",
                evaluator,
                dataset,
                images,
                store,
            )
        layer_stores[layer_index] = store

        bypass_scores, performance_drop, statistics = write_analysis(
            output_dir=output_dir,
            tasks=dataset.tasks,
            baseline_records=baseline_store.records,
            layer_records={
                index: item.records for index, item in layer_stores.items()
            },
            epsilon=args.epsilon,
            top_k=args.top_k,
            intervention=args.intervention,
        )
        write_visualizations(
            output_dir,
            bypass_scores,
            performance_drop,
            statistics,
            intervention=args.intervention,
        )

    LOGGER.info("Evaluation complete. Results: %s", output_dir.resolve())


if __name__ == "__main__":
    main()
