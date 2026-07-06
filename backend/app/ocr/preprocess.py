from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np


@dataclass
class PreprocessResult:
    variants: dict[str, np.ndarray]
    meta: dict[str, Any]


class OCRPreprocessor:
    """Image preprocessing tuned for noisy handwritten notebook scans."""

    def process(self, image: np.ndarray, source_kind: str) -> PreprocessResult:
        oriented, rotation = self.correct_orientation(image)
        deskewed, deskew_angle = self.deskew_image(oriented)
        borderless, crop_box = self.remove_borders(deskewed)
        padded = self.add_padding(borderless, source_kind)
        base, resize_factor = self.resize_if_small(padded, source_kind)
        grayscale = self.to_grayscale(base)
        enhanced = self.enhance_handwriting(grayscale)
        notebook_enhanced = self.enhance_notebook_photo(grayscale)
        notebook_binary = self.notebook_binary(notebook_enhanced)
        contrast_enhanced = self.contrast_enhance(grayscale)
        thresholded = self.adaptive_threshold(enhanced)
        sharpened = self.sharpen_image(enhanced)
        line_softened = self.remove_notebook_lines_if_safe(notebook_enhanced)
        return PreprocessResult(
            variants={
                "original": base,
                "grayscale": grayscale,
                "notebook_enhanced": notebook_enhanced,
                "notebook_binary": notebook_binary,
                "line_softened": line_softened,
                "contrast_enhanced": contrast_enhanced,
                "adaptive_threshold": thresholded,
                "sharpened": sharpened,
            },
            meta={
                "rotation": rotation,
                "deskew_angle": deskew_angle,
                "resize_factor": resize_factor,
                "crop_box": crop_box,
            },
        )

    def correct_orientation(self, image: np.ndarray) -> tuple[np.ndarray, int]:
        suggested = self._line_based_orientation(image)
        if suggested == 90:
            return cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE), 90
        if suggested == 270:
            return cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE), 270
        return image, 0

    def deskew_image(self, image: np.ndarray) -> tuple[np.ndarray, float]:
        grayscale = self.to_grayscale(image)
        inverted = cv2.bitwise_not(grayscale)
        _, thresh = cv2.threshold(inverted, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        coords = cv2.findNonZero(thresh)
        if coords is None:
            return image, 0.0
        rect = cv2.minAreaRect(coords)
        angle = rect[-1]
        if angle < -45:
            angle = 90 + angle
        # Ignore tiny skew and extreme angles that usually indicate page structure, not text skew.
        if abs(angle) < 0.3 or abs(angle) > 7.5:
            return image, 0.0
        center = (image.shape[1] // 2, image.shape[0] // 2)
        matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
        adjusted = cv2.warpAffine(image, matrix, (image.shape[1], image.shape[0]), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        return adjusted, float(angle)

    def remove_borders(self, image: np.ndarray) -> tuple[np.ndarray, list[int]]:
        grayscale = self.to_grayscale(image)
        _, thresh = cv2.threshold(grayscale, 245, 255, cv2.THRESH_BINARY_INV)
        points = cv2.findNonZero(thresh)
        if points is None:
            return image, [0, 0, image.shape[1], image.shape[0]]
        x, y, width, height = cv2.boundingRect(points)
        # Preserve generous padding so Tamil/Hindi matras near page edges are not clipped.
        pad = 18
        top_pad = max(56, int(image.shape[0] * 0.08))
        left_pad = max(34, int(image.shape[1] * 0.06))
        x0 = max(0, x - left_pad)
        y0 = max(0, y - top_pad)
        x1 = min(image.shape[1], x + width + pad)
        y1 = min(image.shape[0], y + height + pad)
        return image[y0:y1, x0:x1], [x0, y0, x1, y1]

    def add_padding(self, image: np.ndarray, source_kind: str) -> np.ndarray:
        if source_kind != "submission":
            return image
        height, width = image.shape[:2]
        # Pad answer sheets to stop detectors from truncating first/last handwritten lines.
        top = max(48, int(height * 0.05))
        side = max(24, int(width * 0.02))
        bottom = max(24, int(height * 0.02))
        return cv2.copyMakeBorder(image, top, bottom, side, side, borderType=cv2.BORDER_CONSTANT, value=255)

    def to_grayscale(self, image: np.ndarray) -> np.ndarray:
        if len(image.shape) == 2:
            return image
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    def enhance_handwriting(self, grayscale: np.ndarray) -> np.ndarray:
        # Light denoising keeps character strokes while reducing scanner noise.
        denoised = cv2.fastNlMeansDenoising(grayscale, None, 15, 7, 21)
        # CLAHE increases local contrast without washing out thin vowel marks.
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        return clahe.apply(denoised)

    def enhance_notebook_photo(self, grayscale: np.ndarray) -> np.ndarray:
        # Bilateral filtering preserves edges on curved handwritten strokes better than a plain blur.
        denoised = cv2.bilateralFilter(grayscale, 7, 50, 50)
        # Background normalization reduces notebook shading and phone-camera gradients.
        background = cv2.GaussianBlur(denoised, (0, 0), 9)
        normalized = cv2.divide(denoised, background, scale=255)
        # Higher local contrast helps Tamil/Hindi loops and matras survive recognition.
        clahe = cv2.createCLAHE(clipLimit=2.8, tileGridSize=(8, 8))
        return clahe.apply(normalized)

    def contrast_enhance(self, grayscale: np.ndarray) -> np.ndarray:
        # Moderate gain boosts pencil/pen strokes while avoiding character blowout.
        return cv2.convertScaleAbs(grayscale, alpha=1.35, beta=12)

    def notebook_binary(self, grayscale: np.ndarray) -> np.ndarray:
        # Normalize notebook photos into a darker-ink / lighter-paper binary image.
        normalized = cv2.GaussianBlur(grayscale, (3, 3), 0)
        binary = cv2.adaptiveThreshold(normalized, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 35, 9)
        kernel = np.ones((2, 2), np.uint8)
        return cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=1)

    def adaptive_threshold(self, grayscale: np.ndarray) -> np.ndarray:
        # Large block size keeps thresholding stable across uneven notebook lighting.
        return cv2.adaptiveThreshold(grayscale, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 11)

    def sharpen_image(self, grayscale: np.ndarray) -> np.ndarray:
        # Mild sharpening restores edge definition after denoising.
        kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
        return cv2.filter2D(grayscale, -1, kernel)

    def remove_notebook_lines_if_safe(self, grayscale: np.ndarray) -> np.ndarray:
        """Soften ruled lines while preserving handwritten strokes."""
        horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (30, 1))
        lines = cv2.morphologyEx(grayscale, cv2.MORPH_OPEN, horizontal_kernel)
        mask = cv2.threshold(lines, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
        inpaint_mask = cv2.bitwise_not(mask)
        # Use a low threshold so only prominent ruled lines are softened.
        softened = grayscale.copy()
        softened[inpaint_mask < 32] = cv2.GaussianBlur(grayscale, (3, 3), 0)[inpaint_mask < 32]
        return softened

    def resize_if_small(self, image: np.ndarray, source_kind: str) -> tuple[np.ndarray, float]:
        if source_kind != "submission":
            return image, 1.0
        height, width = image.shape[:2]
        # Upscale low-resolution phone photos so recognizers see fuller character geometry.
        shortest = min(height, width)
        if shortest >= 1400:
            return image, 1.0
        scale = 2.0 if shortest < 1000 else 1.5
        return cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC), scale

    def _line_based_orientation(self, image: np.ndarray) -> int:
        grayscale = self.to_grayscale(image)
        edges = cv2.Canny(grayscale, 50, 150, apertureSize=3)
        # Hough tuning is intentionally conservative: only rotate when vertical structure dominates strongly.
        lines = cv2.HoughLinesP(
            edges,
            1,
            np.pi / 180,
            threshold=80,
            minLineLength=max(40, min(image.shape[:2]) // 6),
            maxLineGap=12,
        )
        if lines is None:
            return 0
        horizontal = 0.0
        vertical = 0.0
        for line in lines[:, 0]:
            x1, y1, x2, y2 = line
            angle = abs(math.degrees(math.atan2(y2 - y1, x2 - x1)))
            length = math.hypot(x2 - x1, y2 - y1)
            if angle <= 20 or angle >= 160:
                horizontal += length
            elif 70 <= angle <= 110:
                vertical += length
        if vertical > horizontal * 1.7:
            return 90
        return 0
