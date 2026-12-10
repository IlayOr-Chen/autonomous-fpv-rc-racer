"""Color-agnostic ROI preprocessing, polarity detection, and road-mat isolation.

Description:
    Converts the lower horizon ROI to normalized grayscale luminance (CLAHE),
    automatically determines whether lane markings are darker or brighter than
    the road surface directly ahead of the car, isolates the connected track
    mat region to mask out classroom floors and shoes, and extracts crisp lane
    markings via symmetric adaptive thresholding fused with Sobel/Canny edges.
"""

from typing import Optional

import cv2
import numpy as np

from src.config import TunableProfile, settings
from src.vision.models import PreprocessOutput


class ColorAgnosticPreprocessor:
    """Extracts illumination-invariant lane markings without hardcoded RGB/HSV masks.

    Description:
        Works identically across white mats with black lines, dark asphalt mats
        with white lines, and gray tracks by combining CLAHE contrast
        normalization, bottom-center polarity estimation with hysteresis,
        bottom-anchored connected-component road isolation, and adaptive
        local thresholding + gradient magnitude.

    Args:
        profile (Optional[TunableProfile]): Live tunable vision parameters.
    """

    def __init__(self, profile: Optional[TunableProfile] = None) -> None:
        """Initialize preprocessor with CLAHE operator and polarity memory.

        Description:
            Creates reusable OpenCV CLAHE and morphological structuring
            elements from centralized ``settings`` constants.

        Args:
            profile (Optional[TunableProfile]): Optional initial profile.

        Returns:
            None.
        """
        self._profile: TunableProfile = profile if profile is not None else TunableProfile()
        self._clahe: cv2.CLAHE = cv2.createCLAHE(
            clipLimit=settings.CLAHE_CLIP_LIMIT,
            tileGridSize=settings.CLAHE_TILE_GRID_SIZE,
        )
        self._last_polarity: Optional[str] = None
        self._roi_top_override: Optional[float] = None
        self._open_kernel: np.ndarray = cv2.getStructuringElement(
            cv2.MORPH_RECT,
            (settings.MORPH_OPEN_KERNEL_SIZE, settings.MORPH_OPEN_KERNEL_SIZE),
        )
        self._close_kernel: np.ndarray = cv2.getStructuringElement(
            cv2.MORPH_RECT,
            (settings.MORPH_CLOSE_KERNEL_SIZE, settings.MORPH_CLOSE_KERNEL_SIZE),
        )
        self._road_close_kernel: np.ndarray = cv2.getStructuringElement(
            cv2.MORPH_RECT,
            (settings.ROAD_CLOSE_KERNEL_W, settings.ROAD_CLOSE_KERNEL_H),
        )
        self._road_erode_kernel: np.ndarray = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (settings.ROAD_ERODE_KERNEL_SIZE, settings.ROAD_ERODE_KERNEL_SIZE),
        )
        self._border_horiz_open_kernel: np.ndarray = cv2.getStructuringElement(
            cv2.MORPH_RECT,
            (settings.BORDER_HORIZ_OPEN_W, settings.BORDER_HORIZ_OPEN_H),
        )
        self._border_horiz_close_kernel: np.ndarray = cv2.getStructuringElement(
            cv2.MORPH_RECT,
            (settings.BORDER_HORIZ_CLOSE_W, settings.BORDER_HORIZ_CLOSE_H),
        )

    def set_roi_top_override(self, ratio: Optional[float]) -> None:
        """Override the active vertical ROI horizon ratio for live-camera vs simulator geometry.

        input: ratio (Optional[float]) normalized top crop ratio, or None to use profile.roi_top_ratio
        output: None
        """
        if ratio is None:
            self._roi_top_override = None
        else:
            self._roi_top_override = float(
                max(settings.MIN_ROI_TOP_RATIO, min(settings.MAX_ROI_TOP_RATIO, ratio))
            )

    def update_profile(self, profile: TunableProfile) -> None:
        """Apply updated runtime tuning parameters cleanly.

        input: profile (TunableProfile) validated tuning profile
        output: None
        """
        if abs(profile.roi_top_ratio - self._profile.roi_top_ratio) > settings.EPSILON_SAFE_DIV:
            self._roi_top_override = None
        self._profile = profile

    def reset(self) -> None:
        """Clear temporal polarity hysteresis memory.

        Description:
            Called when switching video source or simulator track theme so
            automatic polarity re-evaluates immediately without lag.

        Args:
            None.

        Returns:
            None.
        """
        self._last_polarity = None

    def process(self, frame_bgr: np.ndarray, compute_edges: bool = True) -> PreprocessOutput:
        """Run full color-agnostic ROI preprocessing on a single BGR frame.

        input: frame_bgr (np.ndarray BGR uint8 image), compute_edges (bool) whether to compute Sobel/Canny debug edges
        output: PreprocessOutput containing structured masks, ROI geometry, and polarity metadata
        """
        height, width = frame_bgr.shape[:2]
        active_roi_top = (
            self._roi_top_override
            if self._roi_top_override is not None
            else self._profile.roi_top_ratio
        )
        roi_y_start = int(round(height * active_roi_top))
        roi_y_end = max(roi_y_start + 1, int(round(height * settings.ROI_BOTTOM_MARGIN_RATIO)))
        roi_bgr = frame_bgr[roi_y_start:roi_y_end, 0:width]
        roi_h = roi_y_end - roi_y_start

        # Resize ROI once to fast working width (e.g. 320px) for <10 ms CPU vision latency
        work_w = min(width, settings.VISION_WORKING_WIDTH_PX)
        if work_w < width:
            work_h = max(
                settings.VISION_MIN_WORKING_HEIGHT_PX,
                int(round(float(roi_h) * float(work_w) / float(max(1, width)))),
            )
            work_h = min(roi_h, work_h)
            roi_work_bgr = cv2.resize(roi_bgr, (work_w, work_h), interpolation=cv2.INTER_AREA)
        else:
            work_h = roi_h
            roi_work_bgr = roi_bgr

        scale_x = float(width) / float(max(1, work_w))
        scale_y = float(roi_h) / float(max(1, work_h))

        roi_gray_raw = (
            cv2.cvtColor(roi_work_bgr, cv2.COLOR_BGR2GRAY)
            if roi_work_bgr.ndim == settings.BGR_CHANNEL_COUNT
            else roi_work_bgr.copy()
        )
        blur_k = (
            settings.WORKING_GAUSSIAN_BLUR_KERNEL_SIZE
            if work_w <= settings.VISION_WORKING_WIDTH_PX
            else settings.GAUSSIAN_BLUR_KERNEL_SIZE
        )
        roi_gray = cv2.GaussianBlur(roi_gray_raw, (blur_k, blur_k), 0)
        roi_clahe = self._clahe.apply(roi_gray)

        road_luma, road_mad, dark_tail, bright_tail = self._sample_road_statistics(roi_gray)
        polarity = self._resolve_polarity(road_luma, dark_tail, bright_tail)
        road_mask = self._isolate_road_surface(roi_gray, road_luma, road_mad)
        sat_mask = self._compute_saturation_deviation_mask(roi_work_bgr, roi_gray, road_luma)
        edge_mask = (
            self._compute_edge_mask(roi_clahe)
            if compute_edges
            else np.zeros_like(roi_clahe)
        )
        marking_mask, border_marking_mask = self._extract_markings(
            roi_gray=roi_gray,
            roi_clahe=roi_clahe,
            road_luma=road_luma,
            polarity=polarity,
            road_mask=road_mask,
            edge_mask=edge_mask,
            sat_mask=sat_mask,
        )

        return PreprocessOutput(
            roi_y_start=roi_y_start,
            roi_y_end=roi_y_end,
            roi_gray=roi_gray,
            roi_clahe=roi_clahe,
            road_mask=road_mask,
            marking_mask=marking_mask,
            edge_mask=edge_mask,
            detected_polarity=polarity,
            road_luminance=road_luma,
            scale_x=scale_x,
            scale_y=scale_y,
            border_marking_mask=border_marking_mask,
        )

    def _sample_road_statistics(
        self,
        roi_gray: np.ndarray,
    ) -> tuple[float, float, float, float]:
        """Estimate road luminance, spread, and dark/bright contrast tails ahead of the car.

        input: roi_gray (np.ndarray) blurred grayscale ROI image
        output: tuple of (median_luminance, mad, dark_tail, bright_tail) floats
        """
        roi_h, roi_w = roi_gray.shape[:2]
        y0 = int(roi_h * settings.ROAD_PATCH_Y_START_RATIO)
        y1 = max(y0 + 1, int(roi_h * settings.ROAD_PATCH_Y_END_RATIO))
        x0 = int(roi_w * settings.ROAD_PATCH_X_START_RATIO)
        x1 = max(x0 + 1, int(roi_w * settings.ROAD_PATCH_X_END_RATIO))
        patch = roi_gray[y0:y1, x0:x1]
        low_p, median_luma, high_p = (
            float(val)
            for val in np.percentile(
                patch,
                (
                    settings.POLARITY_TAIL_LOW_PERCENTILE,
                    settings.WHEEL_PERCENT_CENTER,
                    settings.POLARITY_TAIL_HIGH_PERCENTILE,
                ),
            )
        )
        mad = float(np.median(np.abs(patch.astype(np.float32) - median_luma)))
        dark_tail = max(0.0, median_luma - low_p)
        bright_tail = max(0.0, high_p - median_luma)
        return (median_luma, mad, dark_tail, bright_tail)

    def _resolve_polarity(
        self,
        road_luma: float,
        dark_tail: float = 0.0,
        bright_tail: float = 0.0,
    ) -> str:
        """Determine whether lane markings are darker or brighter than the road surface.

        input: road_luma (float), dark_tail (float), bright_tail (float)
        output: resolved polarity mode constant string from settings
        """
        configured = self._profile.polarity_mode
        if configured in (
            settings.POLARITY_DARK_ON_LIGHT,
            settings.POLARITY_LIGHT_ON_DARK,
        ):
            self._last_polarity = configured
            return configured

        # Unambiguous dark asphalt or bright white mat regimes resolve directly
        if road_luma < settings.POLARITY_DARK_ASPHALT_MAX_LUMA:
            self._last_polarity = settings.POLARITY_LIGHT_ON_DARK
            return self._last_polarity
        if road_luma > settings.POLARITY_LIGHT_MAT_MIN_LUMA:
            self._last_polarity = settings.POLARITY_DARK_ON_LIGHT
            return self._last_polarity

        # Mid-luminance shaded regime: use marking contrast-tail dominance so shaded
        # white/gray mats with dark markings never invert to LIGHT_LINES_ON_DARK_ROAD
        margin = settings.POLARITY_TAIL_DOMINANCE_MARGIN
        if dark_tail > (bright_tail + margin):
            self._last_polarity = settings.POLARITY_DARK_ON_LIGHT
            return self._last_polarity
        if (
            bright_tail > (dark_tail + margin)
            and (
                self._last_polarity != settings.POLARITY_DARK_ON_LIGHT
                or bright_tail >= settings.POLARITY_BARE_FLOOR_BRIGHT_MIN_TAIL
            )
        ):
            self._last_polarity = settings.POLARITY_LIGHT_ON_DARK
            return self._last_polarity

        threshold = settings.POLARITY_BRIGHTNESS_THRESHOLD
        hysteresis = settings.POLARITY_HYSTERESIS_MARGIN

        if self._last_polarity == settings.POLARITY_DARK_ON_LIGHT:
            polarity = (
                settings.POLARITY_LIGHT_ON_DARK
                if road_luma < (threshold - hysteresis)
                else settings.POLARITY_DARK_ON_LIGHT
            )
        elif self._last_polarity == settings.POLARITY_LIGHT_ON_DARK:
            polarity = (
                settings.POLARITY_DARK_ON_LIGHT
                if road_luma > (threshold + hysteresis)
                else settings.POLARITY_LIGHT_ON_DARK
            )
        else:
            polarity = (
                settings.POLARITY_DARK_ON_LIGHT
                if road_luma >= threshold
                else settings.POLARITY_LIGHT_ON_DARK
            )

        self._last_polarity = polarity
        return polarity

    def _isolate_road_surface(
        self,
        roi_gray: np.ndarray,
        road_luma: float,
        road_mad: float,
    ) -> np.ndarray:
        """Isolate the connected track mat region anchored at the bottom-center.

        Description:
            Identifies pixels close in luminance to the sampled road surface,
            morphologically closes across thin lane lines so borders do not
            split the mat, retains only connected components touching the
            bottom-center anchor zone, and dilates slightly so outer border
            lines on the mat edge remain inside the valid mask while classroom
            floors and adjacent mats are masked out.

        Args:
            roi_gray (np.ndarray): Blurred grayscale ROI image.
            road_luma (float): Median luminance of the road surface.
            road_mad (float): Median Absolute Deviation of the road patch.

        Returns:
            np.ndarray: Binary uint8 road mask (0 or 255) matching ROI shape.
        """
        roi_h, roi_w = roi_gray.shape[:2]
        tolerance = min(
            settings.ROAD_SURFACE_MAX_TOLERANCE,
            max(
                settings.ROAD_SURFACE_BASE_TOLERANCE,
                road_mad * settings.ROAD_SURFACE_MAD_MULTIPLIER,
            ),
        )
        # Perform heavy morphological closing & connected components at half-scale for 2x+ FPS
        small_w = max(
            settings.ROAD_MASK_MIN_DOWNSCALE_W,
            int(round(roi_w * settings.ROAD_MASK_DOWNSCALE)),
        )
        small_h = max(
            settings.ROAD_MASK_MIN_DOWNSCALE_H,
            int(round(roi_h * settings.ROAD_MASK_DOWNSCALE)),
        )
        small_gray = cv2.resize(roi_gray, (small_w, small_h), interpolation=cv2.INTER_AREA)

        diff = np.abs(small_gray.astype(np.float32) - road_luma)
        surface_candidates = (diff <= tolerance).astype(np.uint8) * settings.BINARY_MASK_MAX_VAL

        # Bridge thin lane markings inside the mat without merging across wide floor gaps
        bridged = cv2.morphologyEx(
            surface_candidates,
            cv2.MORPH_CLOSE,
            self._road_close_kernel,
        )

        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
            bridged,
            connectivity=settings.CONNECTED_COMPONENTS_CONNECTIVITY,
        )
        if num_labels <= 1:
            return np.full((roi_h, roi_w), settings.BINARY_MASK_MAX_VAL, dtype=np.uint8)

        anchor_y0 = int(small_h * settings.ROAD_ANCHOR_Y_START_RATIO)
        anchor_x0 = int(small_w * settings.ROAD_ANCHOR_X_START_RATIO)
        anchor_x1 = max(anchor_x0 + 1, int(small_w * settings.ROAD_ANCHOR_X_END_RATIO))
        anchor_labels = np.unique(labels[anchor_y0:small_h, anchor_x0:anchor_x1])
        anchor_labels = anchor_labels[anchor_labels > 0]

        if anchor_labels.size == 0:
            return np.full((roi_h, roi_w), settings.BINARY_MASK_MAX_VAL, dtype=np.uint8)

        # Keep the dominant connected mat component anchored directly in front of the car
        dominant_label = int(
            max(anchor_labels, key=lambda lbl: int(stats[int(lbl), cv2.CC_STAT_AREA]))
        )
        road_small = np.where(
            labels == dominant_label,
            settings.BINARY_MASK_MAX_VAL,
            0,
        ).astype(np.uint8)

        # Gently erode internal mat-to-floor perimeter to suppress outer foam shadow edges
        # while preserving pixels touching the bottom/side frame edges
        padded = cv2.copyMakeBorder(
            road_small,
            top=0,
            bottom=settings.ROAD_ERODE_KERNEL_SIZE,
            left=settings.ROAD_ERODE_KERNEL_SIZE,
            right=settings.ROAD_ERODE_KERNEL_SIZE,
            borderType=cv2.BORDER_REPLICATE,
        )
        eroded_padded = cv2.erode(padded, self._road_erode_kernel, iterations=1)
        pad = settings.ROAD_ERODE_KERNEL_SIZE
        road_small = eroded_padded[:small_h, pad : pad + small_w]

        area_ratio = float(np.count_nonzero(road_small)) / float(max(1, small_h * small_w))
        if area_ratio < settings.MIN_ROAD_MASK_AREA_RATIO:
            return np.full((roi_h, roi_w), settings.BINARY_MASK_MAX_VAL, dtype=np.uint8)

        return cv2.resize(road_small, (roi_w, roi_h), interpolation=cv2.INTER_NEAREST)

    def _compute_edge_mask(self, roi_clahe: np.ndarray) -> np.ndarray:
        """Compute combined Sobel gradient magnitude and Canny edge mask.

        Description:
            Captures strong intensity transitions regardless of absolute color
            or polarity to reinforce local adaptive marking detection.

        Args:
            roi_clahe (np.ndarray): CLAHE-normalized grayscale ROI image.

        Returns:
            np.ndarray: Binary uint8 edge mask (0 or 255).
        """
        sobel_x = cv2.Sobel(
            roi_clahe,
            cv2.CV_32F,
            1,
            0,
            ksize=settings.SOBEL_KERNEL_SIZE,
        )
        sobel_y = cv2.Sobel(
            roi_clahe,
            cv2.CV_32F,
            0,
            1,
            ksize=settings.SOBEL_KERNEL_SIZE,
        )
        grad_mag = cv2.magnitude(sobel_x, sobel_y)
        sobel_bin = np.where(
            grad_mag >= float(settings.SOBEL_MAGNITUDE_THRESHOLD),
            settings.BINARY_MASK_MAX_VAL,
            0,
        ).astype(np.uint8)
        canny_bin = cv2.Canny(
            roi_clahe,
            settings.CANNY_LOW_THRESHOLD,
            settings.CANNY_HIGH_THRESHOLD,
        )
        combined_edges = cv2.bitwise_or(sobel_bin, canny_bin)
        return cv2.dilate(combined_edges, self._open_kernel, iterations=1)

    @staticmethod
    def _compute_saturation_deviation_mask(
        roi_bgr: np.ndarray,
        roi_gray: np.ndarray,
        road_luma: float,
    ) -> np.ndarray:
        """Compute color-agnostic HSV saturation deviation mask to detect colored ink lines.

        input: roi_bgr (np.ndarray BGR or gray ROI), roi_gray (np.ndarray blurred gray ROI), road_luma (float)
        output: binary uint8 mask (0/255) highlighting pixels whose saturation strongly deviates from their band median
        """
        roi_h, roi_w = roi_gray.shape[:2]
        if roi_bgr.ndim != settings.BGR_CHANNEL_COUNT:
            return np.zeros((roi_h, roi_w), dtype=np.uint8)

        hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
        sat = hsv[:, :, 1]
        n_bands = max(1, min(roi_h, settings.SATURATION_BAND_COUNT))
        edges = np.linspace(0, roi_h, n_bands + 1, dtype=np.int32)
        sat_dev = np.empty((roi_h, roi_w), dtype=np.uint8)
        for idx in range(n_bands):
            y0 = int(edges[idx])
            y1 = int(edges[idx + 1])
            if y1 <= y0:
                continue
            band = sat[y0:y1, :]
            med_sat = int(np.median(band[::2, ::2]))
            sat_dev[y0:y1, :] = cv2.absdiff(band, med_sat)

        luma_diff = cv2.absdiff(roi_gray, int(round(road_luma)))
        valid = (sat_dev >= int(settings.SATURATION_DEVIATION_THRESHOLD)) & (
            luma_diff >= int(settings.SATURATION_CONTRAST_GATE_MIN)
        )
        return valid.astype(np.uint8) * settings.BINARY_MASK_MAX_VAL

    def _extract_markings(
        self,
        roi_gray: np.ndarray,
        roi_clahe: np.ndarray,
        road_luma: float,
        polarity: str,
        road_mask: np.ndarray,
        edge_mask: np.ndarray,
        sat_mask: Optional[np.ndarray] = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Extract polarity-symmetric dash mask and thin-border-preserving wall mask.

        input: roi_gray (np.ndarray), roi_clahe (np.ndarray), road_luma (float), polarity (str), road_mask (np.ndarray), edge_mask (np.ndarray), sat_mask (Optional[np.ndarray])
        output: tuple of (cleaned_dash_mask, border_preserving_wall_mask) uint8 binary masks
        """
        if polarity == settings.POLARITY_DARK_ON_LIGHT:
            working_clahe = roi_clahe
            relative_contrast = road_luma - roi_gray.astype(np.float32)
        else:
            working_clahe = cv2.bitwise_not(roi_clahe)
            relative_contrast = roi_gray.astype(np.float32) - road_luma

        # Scale adaptive threshold block size proportionally to working width (always odd)
        work_w = roi_clahe.shape[1]
        scaled_block = int(
            round(
                float(self._profile.adaptive_block_size)
                * float(work_w)
                / float(settings.DEFAULT_FRAME_WIDTH)
            )
        )
        scaled_block = max(
            settings.MIN_WORKING_ADAPTIVE_BLOCK_SIZE,
            min(settings.MAX_ADAPTIVE_BLOCK_SIZE, scaled_block),
        )
        if scaled_block % 2 == 0:
            scaled_block += 1

        adaptive_mask = cv2.adaptiveThreshold(
            working_clahe,
            settings.BINARY_MASK_MAX_VAL,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            scaled_block,
            self._profile.adaptive_c_offset,
        )

        contrast_gate = np.where(
            relative_contrast >= settings.MIN_RELATIVE_CONTRAST,
            settings.BINARY_MASK_MAX_VAL,
            0,
        ).astype(np.uint8)

        # Markings must stand out locally (adaptive) AND differ meaningfully from the road surface,
        # OR stand out strongly in color-agnostic HSV saturation deviation (colored ink on neutral mat)
        strong_markings = cv2.bitwise_and(adaptive_mask, contrast_gate)
        if sat_mask is not None and sat_mask.shape[:2] == strong_markings.shape[:2]:
            strong_markings = cv2.bitwise_or(strong_markings, sat_mask)

        # Restrict strictly to the isolated road mat surface
        masked = cv2.bitwise_and(strong_markings, road_mask)

        # Clean isolated dust speckles and close minor dash fractures for discrete dash extraction
        cleaned = cv2.morphologyEx(masked, cv2.MORPH_OPEN, self._open_kernel)
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, self._close_kernel)

        # Preserve ONLY already-continuous long thin 1-2px horizontal corner walls (OPEN first so dashes never merge!)
        horiz_opened = cv2.morphologyEx(
            masked,
            cv2.MORPH_OPEN,
            self._border_horiz_open_kernel,
        )
        horiz_preserved = cv2.morphologyEx(
            horiz_opened,
            cv2.MORPH_CLOSE,
            self._border_horiz_close_kernel,
        )
        horiz_cut_y = int(round(float(masked.shape[0]) * settings.BORDER_HORIZ_MAX_Y_RATIO))
        if horiz_cut_y < masked.shape[0]:
            horiz_preserved[horiz_cut_y:, :] = 0
        border_mask = cv2.bitwise_or(cleaned, horiz_preserved)
        return (cleaned, border_mask)
