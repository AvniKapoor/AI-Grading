from __future__ import annotations

from typing import Any


class ImagePreparation:
    def prepare(
        self,
        *,
        original_width: int,
        original_height: int,
        target_max_dimension: int = 1600,
    ) -> dict[str, Any]:
        processed_width = original_width
        processed_height = original_height
        resize_reason = "unchanged"
        scale_factor = 1.0

        largest_dimension = max(original_width, original_height, 1)
        if largest_dimension > target_max_dimension:
            scale_factor = target_max_dimension / largest_dimension
            processed_width = max(1, int(round(original_width * scale_factor)))
            processed_height = max(1, int(round(original_height * scale_factor)))
            resize_reason = "downscaled_for_vision_model"
        elif largest_dimension < 900:
            scale_factor = 900 / largest_dimension
            processed_width = max(1, int(round(original_width * scale_factor)))
            processed_height = max(1, int(round(original_height * scale_factor)))
            resize_reason = "upscaled_for_handwriting_readability"

        return {
            "original_width": original_width,
            "original_height": original_height,
            "processed_width": processed_width,
            "processed_height": processed_height,
            "scale_factor": round(scale_factor, 4),
            "resize_reason": resize_reason,
            "orientation_correction": 0,
            "deskew_applied": False,
            "contrast_enhanced": False,
            "notebook_safe_enhancement": True,
        }
