# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Image processor for Unlimited-OCR (baidu/Unlimited-OCR)."""

import math
import os
from dataclasses import dataclass
from typing import Literal

import numpy as np
from PIL import Image, ImageOps

from vllm.logger import init_logger
from vllm.transformers_utils.processors.deepseek_ocr import (
    DeepseekOCRProcessor,
    get_pruned_deepseek_ocr_visual_token_count,
)

logger = init_logger(__name__)

UNLIMITED_OCR_MAX_CROPS = 32

UNLIMITED_OCR_VISUAL_TOKEN_PRUNING_MODE_ENV = (
    "UNLIMITED_OCR_VISUAL_TOKEN_PRUNING_MODE"
)
UNLIMITED_OCR_VISUAL_TOKEN_RETENTION_RATIO_ENV = (
    "UNLIMITED_OCR_VISUAL_TOKEN_RETENTION_RATIO"
)
UNLIMITED_OCR_DYNAMIC_MIN_RETENTION_ENV = "UNLIMITED_OCR_DYNAMIC_MIN_RETENTION"
UNLIMITED_OCR_DYNAMIC_MAX_RETENTION_ENV = "UNLIMITED_OCR_DYNAMIC_MAX_RETENTION"
UNLIMITED_OCR_DYNAMIC_EDGE_LOW_ENV = "UNLIMITED_OCR_DYNAMIC_EDGE_LOW"
UNLIMITED_OCR_DYNAMIC_EDGE_HIGH_ENV = "UNLIMITED_OCR_DYNAMIC_EDGE_HIGH"

UNLIMITED_OCR_DEFAULT_VISUAL_TOKEN_PRUNING_MODE: Literal[
    "off", "fixed", "dynamic"
] = "dynamic"
UNLIMITED_OCR_DEFAULT_VISUAL_TOKEN_RETENTION_RATIO = 0.84
UNLIMITED_OCR_DEFAULT_DYNAMIC_MIN_RETENTION = 0.25
UNLIMITED_OCR_DEFAULT_DYNAMIC_MAX_RETENTION = 0.65
UNLIMITED_OCR_DEFAULT_DYNAMIC_EDGE_LOW = 0.02
UNLIMITED_OCR_DEFAULT_DYNAMIC_EDGE_HIGH = 0.25
UNLIMITED_OCR_DYNAMIC_SOBEL_SIZE = 128
UNLIMITED_OCR_DYNAMIC_SOBEL_THRESHOLD = 0.20


@dataclass(frozen=True)
class UnlimitedOCRVisualTokenPruningConfig:
    mode: Literal["off", "fixed", "dynamic"]
    fixed_retention_ratio: float
    dynamic_min_retention_ratio: float
    dynamic_max_retention_ratio: float
    dynamic_edge_low: float
    dynamic_edge_high: float


def _parse_float_env(name: str, default: float) -> float:
    raw_value = os.environ.get(name)
    if raw_value is None:
        return default
    try:
        return float(raw_value)
    except ValueError as exc:
        raise ValueError(f"{name} must be a float, got {raw_value!r}") from exc


def _validate_retention_ratio(name: str, value: float) -> float:
    if not 0.0 < value <= 1.0:
        raise ValueError(f"{name} must be in (0, 1], got {value}")
    return value


def get_unlimited_ocr_visual_token_pruning_config(
) -> UnlimitedOCRVisualTokenPruningConfig:
    mode = os.environ.get(
        UNLIMITED_OCR_VISUAL_TOKEN_PRUNING_MODE_ENV,
        UNLIMITED_OCR_DEFAULT_VISUAL_TOKEN_PRUNING_MODE,
    ).strip().lower()
    if mode not in ("off", "fixed", "dynamic"):
        raise ValueError(
            f"{UNLIMITED_OCR_VISUAL_TOKEN_PRUNING_MODE_ENV} must be one of "
            f"'off', 'fixed', or 'dynamic', got {mode!r}"
        )

    fixed_retention_ratio = _validate_retention_ratio(
        UNLIMITED_OCR_VISUAL_TOKEN_RETENTION_RATIO_ENV,
        _parse_float_env(
            UNLIMITED_OCR_VISUAL_TOKEN_RETENTION_RATIO_ENV,
            UNLIMITED_OCR_DEFAULT_VISUAL_TOKEN_RETENTION_RATIO,
        ),
    )
    dynamic_min_retention_ratio = _validate_retention_ratio(
        UNLIMITED_OCR_DYNAMIC_MIN_RETENTION_ENV,
        _parse_float_env(
            UNLIMITED_OCR_DYNAMIC_MIN_RETENTION_ENV,
            UNLIMITED_OCR_DEFAULT_DYNAMIC_MIN_RETENTION,
        ),
    )
    dynamic_max_retention_ratio = _validate_retention_ratio(
        UNLIMITED_OCR_DYNAMIC_MAX_RETENTION_ENV,
        _parse_float_env(
            UNLIMITED_OCR_DYNAMIC_MAX_RETENTION_ENV,
            UNLIMITED_OCR_DEFAULT_DYNAMIC_MAX_RETENTION,
        ),
    )
    if dynamic_min_retention_ratio > dynamic_max_retention_ratio:
        raise ValueError(
            f"{UNLIMITED_OCR_DYNAMIC_MIN_RETENTION_ENV} must be <= "
            f"{UNLIMITED_OCR_DYNAMIC_MAX_RETENTION_ENV}; got "
            f"{dynamic_min_retention_ratio} > {dynamic_max_retention_ratio}"
        )

    dynamic_edge_low = _parse_float_env(
        UNLIMITED_OCR_DYNAMIC_EDGE_LOW_ENV,
        UNLIMITED_OCR_DEFAULT_DYNAMIC_EDGE_LOW,
    )
    dynamic_edge_high = _parse_float_env(
        UNLIMITED_OCR_DYNAMIC_EDGE_HIGH_ENV,
        UNLIMITED_OCR_DEFAULT_DYNAMIC_EDGE_HIGH,
    )
    if dynamic_edge_low < 0.0:
        raise ValueError(
            f"{UNLIMITED_OCR_DYNAMIC_EDGE_LOW_ENV} must be >= 0, "
            f"got {dynamic_edge_low}"
        )
    if dynamic_edge_high <= dynamic_edge_low:
        raise ValueError(
            f"{UNLIMITED_OCR_DYNAMIC_EDGE_HIGH_ENV} must be greater than "
            f"{UNLIMITED_OCR_DYNAMIC_EDGE_LOW_ENV}; got "
            f"{dynamic_edge_high} <= {dynamic_edge_low}"
        )

    return UnlimitedOCRVisualTokenPruningConfig(
        mode=mode,  # type: ignore[arg-type]
        fixed_retention_ratio=fixed_retention_ratio,
        dynamic_min_retention_ratio=dynamic_min_retention_ratio,
        dynamic_max_retention_ratio=dynamic_max_retention_ratio,
        dynamic_edge_low=dynamic_edge_low,
        dynamic_edge_high=dynamic_edge_high,
    )


def _calculate_sobel_edge_ratio(image: Image.Image) -> float:
    gray = ImageOps.grayscale(image).resize(
        (UNLIMITED_OCR_DYNAMIC_SOBEL_SIZE, UNLIMITED_OCR_DYNAMIC_SOBEL_SIZE),
        Image.Resampling.BILINEAR,
    )
    arr = np.asarray(gray, dtype=np.float32) / 255.0

    grad_x = (
        arr[:-2, :-2]
        + 2.0 * arr[1:-1, :-2]
        + arr[2:, :-2]
        - arr[:-2, 2:]
        - 2.0 * arr[1:-1, 2:]
        - arr[2:, 2:]
    )
    grad_y = (
        arr[:-2, :-2]
        + 2.0 * arr[:-2, 1:-1]
        + arr[:-2, 2:]
        - arr[2:, :-2]
        - 2.0 * arr[2:, 1:-1]
        - arr[2:, 2:]
    )
    grad_magnitude = np.sqrt(grad_x * grad_x + grad_y * grad_y)
    return float(np.mean(grad_magnitude > UNLIMITED_OCR_DYNAMIC_SOBEL_THRESHOLD))


def get_unlimited_ocr_dynamic_retention_ratio(
    image: Image.Image,
    config: UnlimitedOCRVisualTokenPruningConfig | None = None,
) -> float:
    if config is None:
        config = get_unlimited_ocr_visual_token_pruning_config()

    edge_ratio = _calculate_sobel_edge_ratio(image)
    edge_position = (edge_ratio - config.dynamic_edge_low) / (
        config.dynamic_edge_high - config.dynamic_edge_low
    )
    edge_position = min(1.0, max(0.0, edge_position))
    return (
        config.dynamic_min_retention_ratio
        + (config.dynamic_max_retention_ratio - config.dynamic_min_retention_ratio)
        * edge_position
    )


def get_unlimited_ocr_retention_ratio_for_upper_bound() -> float:
    config = get_unlimited_ocr_visual_token_pruning_config()
    if config.mode == "off":
        return 1.0
    if config.mode == "fixed":
        return config.fixed_retention_ratio
    return config.dynamic_max_retention_ratio


class UnlimitedOCRProcessor(DeepseekOCRProcessor):
    """DeepseekOCRProcessor variant for Unlimited-OCR.

    The only behavioural difference from the base processor is a multi-image
    safeguard: when more than one image is present, crop ("gundam") mode is
    disabled.

    Because the effective crop flag then depends on *how many* images are in the
    request, the per-item processing output is no longer invariant of sibling
    images. ``UnlimitedOCRMultiModalProcessor`` accounts for this by bypassing
    the multimodal processing cache for multi-image requests (see its
    ``_cached_apply_hf_processor``), so the two paths stay consistent.

    DeepSeek-OCR does *not* have this restriction because its ``max_crops=6`` is
    small enough to be safe for multi-image use.
    """

    def tokenize_with_images(
        self,
        conversation: str,
        images: list[Image.Image],
        bos: bool = True,
        eos: bool = True,
        cropping: bool = True,
    ):
        if len(images) > 1 and cropping:
            logger.warning_once(
                "Unlimited-OCR: crop mode is not supported for multi-image "
                "input; using cropping=False."
            )
            cropping = False
        return super().tokenize_with_images(
            conversation, images, bos=bos, eos=eos, cropping=cropping
        )

    def _get_visual_token_keep_count(
        self,
        image: Image.Image,
        num_width_tiles: int,
        num_height_tiles: int,
    ) -> int:
        total_tokens = super()._get_num_image_tokens_from_crop_ratio(
            num_width_tiles, num_height_tiles
        )
        global_side = math.ceil(
            (self.base_size // self.patch_size) / self.downsample_ratio
        )
        patch_side = math.ceil(
            (self.image_size // self.patch_size) / self.downsample_ratio
        )
        config = get_unlimited_ocr_visual_token_pruning_config()
        if config.mode == "off":
            retention_ratio = 1.0
        elif config.mode == "fixed":
            retention_ratio = config.fixed_retention_ratio
        else:
            retention_ratio = get_unlimited_ocr_dynamic_retention_ratio(
                image,
                config,
            )

        return get_pruned_deepseek_ocr_visual_token_count(
            total_tokens=total_tokens,
            global_side=global_side,
            patch_side=patch_side,
            width_tiles=num_width_tiles,
            height_tiles=num_height_tiles,
            retention_ratio=retention_ratio,
        )
