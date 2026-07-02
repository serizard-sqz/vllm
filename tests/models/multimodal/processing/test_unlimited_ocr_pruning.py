# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch
from PIL import Image

from vllm.model_executor.models.deepseek_ocr import DeepseekOCRForCausalLM
from vllm.transformers_utils.processors.deepseek_ocr import (
    get_pruned_deepseek_ocr_visual_token_count,
)
from vllm.transformers_utils.processors.unlimited_ocr import UnlimitedOCRProcessor


class _DummyPrunedOCR(DeepseekOCRForCausalLM):
    def _get_visual_token_retention_ratio(self) -> float:
        return 0.84


def test_unlimited_ocr_fixed_retention_known_counts():
    # DeepSeek-OCR / Unlimited-OCR v1 layout:
    # base_size=1024 -> 16 global rows, image_size=640 -> 10 local rows/tile.
    global_side = 16
    patch_side = 10
    retention_ratio = 0.84

    # no-crop: 16 * (16 + 1) + view separator = 273
    assert (
        get_pruned_deepseek_ocr_visual_token_count(
            total_tokens=273,
            global_side=global_side,
            patch_side=patch_side,
            width_tiles=1,
            height_tiles=1,
            retention_ratio=retention_ratio,
        )
        == 229
    )

    # 4x8 was the previous profiling dummy: 3553 raw tokens.
    assert (
        get_pruned_deepseek_ocr_visual_token_count(
            total_tokens=3553,
            global_side=global_side,
            patch_side=patch_side,
            width_tiles=4,
            height_tiles=8,
            retention_ratio=retention_ratio,
        )
        == 2984
    )

    # The max-crops=32 extreme aspect-ratio case is 1x32: 3793 raw tokens.
    assert (
        get_pruned_deepseek_ocr_visual_token_count(
            total_tokens=3793,
            global_side=global_side,
            patch_side=patch_side,
            width_tiles=1,
            height_tiles=32,
            retention_ratio=retention_ratio,
        )
        == 3186
    )


def test_unlimited_ocr_pruned_embedding_count_matches_placeholder_count():
    model = object.__new__(DeepseekOCRForCausalLM)
    crop_shape = torch.tensor([1, 32], dtype=torch.long)
    total_tokens = 3793
    embeddings = torch.zeros(total_tokens, 4)
    embeddings[:, 0] = torch.arange(total_tokens)
    keep_count = get_pruned_deepseek_ocr_visual_token_count(
        total_tokens=total_tokens,
        global_side=model.image_side,
        patch_side=model.patch_side,
        width_tiles=1,
        height_tiles=32,
        retention_ratio=0.84,
    )

    pruned = model._maybe_prune_visual_embeddings(
        embeddings,
        crop_shape,
        target_token_count=keep_count,
    )

    assert pruned.shape[0] == keep_count

    # Local row newlines, global row newlines, and final view separator survive
    # regardless of their feature magnitude.
    kept_positions = set(pruned[:, 0].to(torch.long).tolist())
    local_newlines = set(range(10, 320 * 11, 11))
    global_newlines = set(range(3520 + 16, 3520 + 16 * 17, 17))
    structural = local_newlines | global_newlines | {total_tokens - 1}
    assert structural.issubset(kept_positions)


def test_unlimited_ocr_processor_fixed_placeholder_count_matches_pruning_count(
    monkeypatch,
):
    monkeypatch.setenv("UNLIMITED_OCR_VISUAL_TOKEN_PRUNING_MODE", "fixed")
    monkeypatch.setenv("UNLIMITED_OCR_VISUAL_TOKEN_RETENTION_RATIO", "0.84")
    processor = object.__new__(UnlimitedOCRProcessor)
    processor.base_size = 1024
    processor.image_size = 640
    processor.patch_size = 16
    processor.downsample_ratio = 4
    processor.strategy = "v1"
    image = Image.new("RGB", (640, 640), "white")

    assert processor._get_visual_token_keep_count(image, 1, 1) == 229
    assert processor._get_visual_token_keep_count(image, 4, 8) == 2984
    assert processor._get_visual_token_keep_count(image, 1, 32) == 3186


def test_unlimited_ocr_processor_dynamic_placeholder_count_is_image_dependent(
    monkeypatch,
):
    monkeypatch.setenv("UNLIMITED_OCR_VISUAL_TOKEN_PRUNING_MODE", "dynamic")
    monkeypatch.setenv("UNLIMITED_OCR_DYNAMIC_MIN_RETENTION", "0.50")
    monkeypatch.setenv("UNLIMITED_OCR_DYNAMIC_MAX_RETENTION", "1.00")
    monkeypatch.setenv("UNLIMITED_OCR_DYNAMIC_EDGE_LOW", "0.00")
    monkeypatch.setenv("UNLIMITED_OCR_DYNAMIC_EDGE_HIGH", "0.20")
    processor = object.__new__(UnlimitedOCRProcessor)
    processor.base_size = 1024
    processor.image_size = 640
    processor.patch_size = 16
    processor.downsample_ratio = 4
    processor.strategy = "v1"

    blank = Image.new("RGB", (640, 640), "white")
    striped = Image.new("RGB", (640, 640), "white")
    pixels = striped.load()
    for x in range(0, 640, 8):
        for y in range(640):
            color = (0, 0, 0) if (x // 8) % 2 == 0 else (255, 255, 255)
            for dx in range(8):
                if x + dx < 640:
                    pixels[x + dx, y] = color

    blank_count = processor._get_visual_token_keep_count(blank, 1, 1)
    striped_count = processor._get_visual_token_keep_count(striped, 1, 1)

    assert blank_count < striped_count
    assert blank_count == 136  # floor(273 * 0.50)
    assert striped_count <= 273


def test_unlimited_ocr_encoder_item_specs_use_keep_counts():
    model = object.__new__(_DummyPrunedOCR)
    specs = model.get_encoder_cudagraph_item_specs(
        {
            "images_spatial_crop": torch.tensor([[1, 32]], dtype=torch.long),
            "visual_token_keep_counts": torch.tensor([3186], dtype=torch.long),
        }
    )

    assert len(specs) == 1
    assert specs[0].output_tokens == 3186
    assert specs[0].global_output_tokens == 272
    assert specs[0].local_output_tokens == 3200
