"""Color-agnostic ROI preprocessing, polarity detection, and road-mat isolation.

Description:
    Converts the lower horizon ROI to normalized grayscale luminance (CLAHE),
    automatically determines whether lane markings are darker or brighter than
    the road surface directly ahead of the car, isolates the connected track
    mat region to mask out classroom floors and shoes, and extracts crisp lane
    markings via symmetric adaptive thresholding fused with Sobel/Canny edges.
"""

from typing import Optional, Tuple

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
        self._locked_surface_frames: int = 0
        self._locked_luma: Optional[float] = None
        self._locked_val: Optional[float] = None
        self._locked_sat: Optional[float] = None
        self._locked_hue: Optional[float] = None
        self._locked_polarity: Optional[str] = None
        self._last_sample: Optional[
            Tuple[float, Optional[float], Optional[float], Optional[float], str]
        ] = None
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
        self._border_horiz_open_kernel_2x: np.ndarray = cv2.getStructuringElement(
            cv2.MORPH_RECT,
            (settings.BORDER_HORIZ_OPEN_W * 2, settings.BORDER_HORIZ_OPEN_H),
        )
        self._border_horiz_close_kernel_2x: np.ndarray = cv2.getStructuringElement(
            cv2.MORPH_RECT,
            (settings.BORDER_HORIZ_CLOSE_W * 2, settings.BORDER_HORIZ_CLOSE_H),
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
        """Clear temporal polarity hysteresis and locked track surface fingerprint memory.

        input: none
        output: None
        """
        self._last_polarity = None
        self._locked_surface_frames = 0
        self._locked_luma = None
        self._locked_val = None
        self._locked_sat = None
        self._locked_hue = None
        self._locked_polarity = None
        self._last_sample = None

    def confirm_track_surface(self) -> None:
        """Update the color-agnostic locked track surface fingerprint from the latest verified on-track frame.

        input: none
        output: None
        """
        if self._last_sample is None:
            return
        road_luma, road_hue, road_sat, road_val, polarity = self._last_sample
        alpha = settings.TRACK_SURFACE_EMA_ALPHA
        if self._locked_luma is None:
            self._locked_luma = float(road_luma)
            self._locked_val = float(road_val) if road_val is not None else float(road_luma)
            self._locked_sat = float(road_sat) if road_sat is not None else 0.0
            self._locked_hue = float(road_hue) if road_hue is not None else None
        else:
            self._locked_luma = (1.0 - alpha) * self._locked_luma + alpha * float(road_luma)
            if road_val is not None:
                prev_v = self._locked_val if self._locked_val is not None else float(road_val)
                self._locked_val = (1.0 - alpha) * prev_v + alpha * float(road_val)
            if road_sat is not None:
                prev_s = self._locked_sat if self._locked_sat is not None else float(road_sat)
                self._locked_sat = (1.0 - alpha) * prev_s + alpha * float(road_sat)
            if road_hue is not None:
                if self._locked_hue is None:
                    self._locked_hue = float(road_hue)
                else:
                    period = float(settings.ROAD_SURFACE_HUE_PERIOD)
                    delta = ((float(road_hue) - self._locked_hue + period * 0.5) % period) - period * 0.5
                    self._locked_hue = (self._locked_hue + alpha * delta) % period
        self._locked_polarity = polarity
        self._locked_surface_frames += 1

    def _is_patch_off_locked_mat(
        self,
        road_luma: float,
        road_hue: Optional[float],
        road_sat: Optional[float],
    ) -> bool:
        """Return True when the bottom-center patch diverges strongly from the locked track mat appearance.

        input: road_luma (float), road_hue (Optional[float]), road_sat (Optional[float])
        output: bool True if car bottom-center patch is on a foreign off-mat floor surface
        """
        if (
            self._locked_surface_frames < settings.TRACK_SURFACE_LOCK_MIN_FRAMES
            or self._locked_luma is None
            or self._locked_sat is None
        ):
            return False

        if self._locked_sat > settings.ROAD_SURFACE_NEUTRAL_SAT_MAX:
            if road_sat is None:
                return False
            if road_sat < (self._locked_sat - settings.TRACK_OFF_MAT_SAT_DROP):
                return True
            if road_hue is not None and self._locked_hue is not None:
                period = float(settings.ROAD_SURFACE_HUE_PERIOD)
                raw_dh = abs(float(road_hue) - self._locked_hue)
                circ_dh = min(raw_dh, period - raw_dh)
                if circ_dh > settings.TRACK_OFF_MAT_HUE_TOL:
                    return True
            return False

        # Neutral/achromatic locked mat (white/gray/dark asphalt)
        luma_diff = abs(float(road_luma) - self._locked_luma)
        sat_jump = (
            float(road_sat) - self._locked_sat
            if road_sat is not None
            else 0.0
        )
        return (
            luma_diff > settings.TRACK_OFF_MAT_NEUTRAL_LUMA_DIFF
            and sat_jump > settings.TRACK_OFF_MAT_NEUTRAL_SAT_JUMP
        )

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
            roi_work_bgr = cv2.resize(roi_bgr, (work_w, work_h), interpolation=cv2.INTER_LINEAR)
        else:
            work_h = roi_h
            roi_work_bgr = roi_bgr

        scale_x = float(width) / float(max(1, work_w))
        scale_y = float(roi_h) / float(max(1, work_h))

        # Compute perceptual grayscale at full 640px; compute HSV at half-scale for fast warm-hue/saturation gating
        roi_hsv: Optional[np.ndarray] = None
        if roi_work_bgr.ndim == settings.BGR_CHANNEL_COUNT:
            hsv_stride = (
                settings.VISION_DEBUG_STRIDE
                if work_w > int(settings.VISION_REF_WIDTH_PX)
                else 1
            )
            roi_hsv = cv2.cvtColor(
                roi_work_bgr[::hsv_stride, ::hsv_stride],
                cv2.COLOR_BGR2HSV,
            )
            roi_luma_raw = cv2.cvtColor(roi_work_bgr, cv2.COLOR_BGR2GRAY)
        else:
            roi_luma_raw = roi_work_bgr.copy()

        blur_k = settings.WORKING_GAUSSIAN_BLUR_KERNEL_SIZE
        roi_gray = cv2.GaussianBlur(roi_luma_raw, (blur_k, blur_k), 0)
        # Clean luminance without CLAHE prevents side-shadow amplification and saves CPU at 640px
        roi_clahe = roi_gray

        road_luma, road_mad, dark_tail, bright_tail = self._sample_road_statistics(roi_gray)
        road_hue, road_sat, road_sat_mad, road_val = self._sample_road_color_stats(
            roi_hsv=roi_hsv,
            road_luma=road_luma,
        )
        off_locked_mat = self._is_patch_off_locked_mat(
            road_luma=road_luma,
            road_hue=road_hue,
            road_sat=road_sat,
        )
        eff_luma = (
            float(self._locked_luma)
            if (off_locked_mat and self._locked_luma is not None)
            else road_luma
        )
        eff_hue = self._locked_hue if off_locked_mat else road_hue
        eff_sat = self._locked_sat if off_locked_mat else road_sat
        eff_val = self._locked_val if off_locked_mat else road_val

        led_glare_mask = self._compute_bottom_purple_led_mask(
            roi_hsv=roi_hsv,
            roi_h=work_h,
            roi_w=work_w,
        )
        polarity = self._resolve_polarity(
            road_luma=eff_luma,
            dark_tail=dark_tail,
            bright_tail=bright_tail,
            road_val=eff_val,
            road_sat=eff_sat,
            off_locked_mat=off_locked_mat,
        )
        if not off_locked_mat:
            self._last_sample = (road_luma, road_hue, road_sat, road_val, polarity)
        else:
            self._last_sample = None

        road_mask = self._isolate_road_surface(
            roi_gray=roi_gray,
            road_luma=eff_luma,
            road_mad=road_mad,
            polarity=polarity,
            roi_hsv=roi_hsv,
            road_hue=eff_hue,
            road_sat=eff_sat,
            road_sat_mad=road_sat_mad,
            led_glare_mask=led_glare_mask,
            off_locked_mat=off_locked_mat,
        )
        sat_mask = self._compute_saturation_deviation_mask(
            roi_hsv=roi_hsv,
            roi_gray=roi_gray,
            road_luma=eff_luma,
            road_sat=eff_sat,
        )
        edge_mask = (
            self._compute_edge_mask(roi_gray)
            if compute_edges
            else np.empty((0, 0), dtype=np.uint8)
        )
        marking_mask, border_marking_mask = self._extract_markings(
            roi_gray=roi_gray,
            road_luma=eff_luma,
            polarity=polarity,
            road_mask=road_mask,
            sat_mask=sat_mask,
            led_glare_mask=led_glare_mask,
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
            roi_hsv=roi_hsv,
        )

    @staticmethod
    def _fast_uint8_percentile(values: np.ndarray, pct: float) -> float:
        """Compute discrete percentile on a 1D uint8 array via fast histogram cumulative sum.

        input: values (np.ndarray 1D uint8 array), pct (float percentile in [0, 100])
        output: percentile intensity value as float
        """
        counts = np.bincount(values)
        cdf = np.cumsum(counts)
        target = max(1, int(round((pct / settings.PERCENT_SCALE) * float(cdf[-1]))))
        return float(np.searchsorted(cdf, target))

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
        patch = roi_gray[y0:y1:settings.VISION_DEBUG_STRIDE, x0:x1:settings.VISION_DEBUG_STRIDE]
        if patch.size == 0:
            patch = roi_gray[y0:y1, x0:x1]
        median_luma = self._fast_uint8_percentile(patch.ravel(), settings.WHEEL_PERCENT_CENTER)
        abs_dev = cv2.absdiff(patch, int(round(median_luma)))
        mad = self._fast_uint8_percentile(abs_dev.ravel(), settings.WHEEL_PERCENT_CENTER)

        # Sample dark/bright contrast tails over wider lower ROI so inter-dash gaps never flip polarity
        ty0 = int(roi_h * settings.POLARITY_TAIL_Y_START_RATIO)
        tx0 = int(roi_w * settings.POLARITY_TAIL_X_START_RATIO)
        tx1 = max(tx0 + 1, int(roi_w * settings.POLARITY_TAIL_X_END_RATIO))
        tail_patch = roi_gray[ty0:y1:settings.VISION_DEBUG_STRIDE, tx0:tx1:settings.VISION_DEBUG_STRIDE]
        counts = np.bincount(tail_patch.ravel())
        cdf = np.cumsum(counts)
        total = float(max(1, int(cdf[-1])))
        low_p = float(
            np.searchsorted(
                cdf, max(1, int(round((settings.POLARITY_TAIL_LOW_PERCENTILE / settings.PERCENT_SCALE) * total)))
            )
        )
        high_p = float(
            np.searchsorted(
                cdf, max(1, int(round((settings.POLARITY_TAIL_HIGH_PERCENTILE / settings.PERCENT_SCALE) * total)))
            )
        )
        dark_tail = max(0.0, median_luma - low_p)
        bright_tail = max(0.0, high_p - median_luma)
        return (median_luma, mad, dark_tail, bright_tail)

    def _sample_road_color_stats(
        self,
        roi_hsv: Optional[np.ndarray],
        road_luma: float,
    ) -> tuple[Optional[float], Optional[float], float, Optional[float]]:
        """Estimate circular median Hue, median Saturation, Saturation MAD, and median Value of the road surface ahead.

        input: roi_hsv (Optional[np.ndarray]) HSV ROI image, road_luma (float) median road luminance
        output: tuple of (circular_hue_or_None, median_saturation_or_None, saturation_mad, median_value_or_None)
        """
        if roi_hsv is None or roi_hsv.ndim != settings.BGR_CHANNEL_COUNT:
            return (None, None, 0.0, None)
        sh, sw = roi_hsv.shape[:2]
        y0 = int(sh * settings.ROAD_PATCH_Y_START_RATIO)
        y1 = max(y0 + 1, int(sh * settings.ROAD_PATCH_Y_END_RATIO))
        x0 = int(sw * settings.ROAD_PATCH_X_START_RATIO)
        x1 = max(x0 + 1, int(sw * settings.ROAD_PATCH_X_END_RATIO))
        patch = roi_hsv[y0:y1, x0:x1]
        v_patch = patch[:, :, 2]
        s_patch = patch[:, :, 1]
        h_patch = patch[:, :, 0]

        # Exclude dark/bright lane strokes AND any violet/purple LED glare inside the sample patch
        # Compare HSV Value against its own patch median V (NOT grayscale luma, which differs by 50+ on pink/colored mats!)
        med_v = self._fast_uint8_percentile(v_patch.ravel(), settings.WHEEL_PERCENT_CENTER)
        luma_ok = cv2.absdiff(v_patch, int(round(med_v))) <= int(
            round(settings.ROAD_SURFACE_BASE_TOLERANCE)
        )
        not_purple_led = ~(
            (h_patch >= settings.BOTTOM_LED_PURPLE_HUE_MIN)
            & (h_patch <= settings.BOTTOM_LED_PURPLE_HUE_MAX)
            & (s_patch >= settings.BOTTOM_LED_PURPLE_SAT_MIN)
            & (v_patch >= settings.BOTTOM_LED_PURPLE_VAL_MIN)
        )
        valid_mask = luma_ok & not_purple_led
        valid_s = s_patch[valid_mask]
        valid_h = h_patch[valid_mask]
        if valid_s.size < settings.MAT_VALIDATOR_MIN_SAMPLES:
            valid_s = s_patch[luma_ok] if int(np.count_nonzero(luma_ok)) >= settings.MAT_VALIDATOR_MIN_SAMPLES else s_patch.ravel()
            valid_h = h_patch[luma_ok] if int(np.count_nonzero(luma_ok)) >= settings.MAT_VALIDATOR_MIN_SAMPLES else h_patch.ravel()

        med_sat = self._fast_uint8_percentile(valid_s, settings.WHEEL_PERCENT_CENTER)
        abs_dev = cv2.absdiff(valid_s, int(round(med_sat)))
        sat_mad = self._fast_uint8_percentile(abs_dev.ravel(), settings.WHEEL_PERCENT_CENTER)

        # Circular mean hue handles pink/red wrapping cleanly across 179 <-> 0 in OpenCV HSV
        period = float(settings.ROAD_SURFACE_HUE_PERIOD)
        angles = valid_h.astype(np.float32) * (2.0 * float(np.pi) / period)
        mean_sin = float(np.mean(np.sin(angles)))
        mean_cos = float(np.mean(np.cos(angles)))
        circ_hue = (float(np.arctan2(mean_sin, mean_cos)) * (period / (2.0 * float(np.pi)))) % period
        return (circ_hue, med_sat, sat_mad, med_v)

    def _resolve_polarity(
        self,
        road_luma: float,
        dark_tail: float = 0.0,
        bright_tail: float = 0.0,
        road_val: Optional[float] = None,
        road_sat: Optional[float] = None,
        off_locked_mat: bool = False,
    ) -> str:
        """Determine whether lane markings are darker or brighter than the road surface using perceptual brightness.

        input: road_luma (float), dark_tail (float), bright_tail (float), road_val (Optional[float]), road_sat (Optional[float]), off_locked_mat (bool)
        output: resolved polarity mode constant string from settings
        """
        configured = self._profile.polarity_mode
        if configured in (
            settings.POLARITY_DARK_ON_LIGHT,
            settings.POLARITY_LIGHT_ON_DARK,
        ):
            self._last_polarity = configured
            return configured

        # Hold verified track polarity while nose is temporarily off-mat on a foreign floor
        if off_locked_mat and self._locked_polarity is not None:
            self._last_polarity = self._locked_polarity
            return self._locked_polarity

        # On saturated colored mats (e.g. pink/red/blue), green-weighted grayscale underestimates true brightness;
        # use max(road_luma, road_val) so bright colored mats never falsely invert to LIGHT_ON_DARK under glare
        is_saturated_mat = (
            road_sat is not None and road_sat > settings.ROAD_SURFACE_NEUTRAL_SAT_MAX
        )
        surface_brightness = (
            max(road_luma, float(road_val))
            if (is_saturated_mat and road_val is not None)
            else road_luma
        )

        # Unambiguous dark asphalt or bright light/colored mat regimes resolve directly
        if surface_brightness < settings.POLARITY_DARK_ASPHALT_MAX_LUMA:
            self._last_polarity = settings.POLARITY_LIGHT_ON_DARK
            return self._last_polarity
        if surface_brightness > settings.POLARITY_LIGHT_MAT_MIN_LUMA:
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
            and surface_brightness < settings.POLARITY_MID_DARK_MAX_LUMA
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
                if surface_brightness < (threshold - hysteresis)
                else settings.POLARITY_DARK_ON_LIGHT
            )
        elif self._last_polarity == settings.POLARITY_LIGHT_ON_DARK:
            polarity = (
                settings.POLARITY_DARK_ON_LIGHT
                if surface_brightness > (threshold + hysteresis)
                else settings.POLARITY_LIGHT_ON_DARK
            )
        else:
            polarity = (
                settings.POLARITY_DARK_ON_LIGHT
                if surface_brightness >= threshold
                else settings.POLARITY_LIGHT_ON_DARK
            )

        self._last_polarity = polarity
        return polarity

    @staticmethod
    def _compute_bottom_purple_led_mask(
        roi_hsv: Optional[np.ndarray],
        roi_h: int,
        roi_w: int,
    ) -> Optional[np.ndarray]:
        """Detect narrow high-saturation purple/violet RC LED glare inside the bottom strip of the ROI.

        input: roi_hsv (Optional[np.ndarray]), roi_h (int), roi_w (int)
        output: binary uint8 mask (0 or 255) highlighting bottom-strip purple LED glare pixels, or None when absent
        """
        if roi_hsv is None or roi_hsv.ndim != settings.BGR_CHANNEL_COUNT:
            return None
        sh, sw = roi_hsv.shape[:2]
        led_y0 = max(
            0,
            min(sh - 1, int(round(float(sh) * (1.0 - settings.BOTTOM_LED_GLARE_ZONE_RATIO)))),
        )
        strip = roi_hsv[led_y0:sh, :, :]
        h_ch = strip[:, :, 0]
        s_ch = strip[:, :, 1]
        v_ch = strip[:, :, 2]
        purple = (
            (h_ch >= settings.BOTTOM_LED_PURPLE_HUE_MIN)
            & (h_ch <= settings.BOTTOM_LED_PURPLE_HUE_MAX)
            & (s_ch >= settings.BOTTOM_LED_PURPLE_SAT_MIN)
            & (v_ch >= settings.BOTTOM_LED_PURPLE_VAL_MIN)
        )
        if not np.any(purple):
            return None
        small_mask = np.zeros((sh, sw), dtype=np.uint8)
        small_mask[led_y0:sh, :] = purple.astype(np.uint8) * settings.BINARY_MASK_MAX_VAL
        if sh != roi_h or sw != roi_w:
            return cv2.resize(small_mask, (roi_w, roi_h), interpolation=cv2.INTER_NEAREST)
        return small_mask

    def _isolate_road_surface(
        self,
        roi_gray: np.ndarray,
        road_luma: float,
        road_mad: float,
        polarity: str = settings.POLARITY_DARK_ON_LIGHT,
        roi_hsv: Optional[np.ndarray] = None,
        road_hue: Optional[float] = None,
        road_sat: Optional[float] = None,
        road_sat_mad: float = 0.0,
        led_glare_mask: Optional[np.ndarray] = None,
        off_locked_mat: bool = False,
    ) -> np.ndarray:
        """Isolate the connected track mat region via background-color-agnostic (H, S, V) reference similarity.

        input: roi_gray (np.ndarray), road_luma (float), road_mad (float), polarity (str), roi_hsv (Optional[np.ndarray]), road_hue (Optional[float]), road_sat (Optional[float]), road_sat_mad (float), led_glare_mask (Optional[np.ndarray]), off_locked_mat (bool)
        output: binary uint8 road mask (0 or 255) matching ROI shape, failing closed when off-mat
        """
        roi_h, roi_w = roi_gray.shape[:2]
        tolerance = min(
            settings.ROAD_SURFACE_MAX_TOLERANCE,
            max(
                settings.ROAD_SURFACE_BASE_TOLERANCE,
                road_mad * settings.ROAD_SURFACE_MAD_MULTIPLIER,
            ),
        )
        # Cap road-isolation working width to fixed canonical scale (160px) for fast & consistent morphology
        canonical_small_w = int(round(settings.VISION_REF_WIDTH_PX * settings.ROAD_MASK_DOWNSCALE))
        small_w = max(
            settings.ROAD_MASK_MIN_DOWNSCALE_W,
            min(canonical_small_w, int(round(roi_w * settings.ROAD_MASK_DOWNSCALE))),
        )
        small_h = max(
            settings.ROAD_MASK_MIN_DOWNSCALE_H,
            int(round(float(roi_h) * float(small_w) / float(max(1, roi_w)))),
        )
        small_gray = cv2.resize(roi_gray, (small_w, small_h), interpolation=cv2.INTER_AREA)

        # Asymmetric polarity-aware luminance bounds preserve brightly-lit light mats and shaded dark mats
        max_mask_val = int(settings.BINARY_MASK_MAX_VAL)
        same_side_tol = settings.ROAD_SURFACE_SAME_SIDE_TOLERANCE
        if polarity == settings.POLARITY_DARK_ON_LIGHT:
            min_luma = max(0, int(round(road_luma - tolerance)))
            max_luma = min(max_mask_val, int(round(road_luma + same_side_tol)))
        else:
            min_luma = max(0, int(round(road_luma - same_side_tol)))
            max_luma = min(max_mask_val, int(round(road_luma + tolerance)))
        in_surface = (small_gray >= min_luma) & (small_gray <= max_luma)

        # Dual-channel color-agnostic saturation similarity erases warm/colored off-mat floors cleanly
        if (
            roi_hsv is not None
            and roi_hsv.ndim == settings.BGR_CHANNEL_COUNT
            and road_sat is not None
        ):
            small_sat = cv2.resize(
                roi_hsv[:, :, 1],
                (small_w, small_h),
                interpolation=cv2.INTER_NEAREST,
            )
            sat_tol = min(
                settings.ROAD_SURFACE_SAT_MAX_TOLERANCE,
                max(
                    settings.ROAD_SURFACE_SAT_BASE_TOLERANCE,
                    road_sat_mad * settings.ROAD_SURFACE_SAT_MAD_MULTIPLIER,
                ),
            )
            if road_sat <= settings.ROAD_SURFACE_NEUTRAL_SAT_MAX:
                # Neutral/achromatic mats (white/gray/asphalt): whiter low-saturation spots are still mat,
                # while higher-saturation warm wood/beige floors are excluded cleanly.
                in_surface = in_surface & (small_sat <= int(round(road_sat + sat_tol)))
            else:
                # Saturated colored mats (e.g. Pink Track #4, blue, green): match circular Hue + Saturation
                small_hue = cv2.resize(
                    roi_hsv[:, :, 0],
                    (small_w, small_h),
                    interpolation=cv2.INTER_NEAREST,
                )
                ref_hue = int(round(road_hue)) % settings.ROAD_SURFACE_HUE_PERIOD if road_hue is not None else 0
                raw_dh = cv2.absdiff(small_hue, ref_hue)
                circ_dh = np.minimum(raw_dh, settings.ROAD_SURFACE_HUE_PERIOD - raw_dh)
                colored_sat_tol = max(sat_tol, settings.ROAD_SURFACE_COLORED_SAT_TOL)
                sat_diff = cv2.absdiff(small_sat, int(round(road_sat)))
                colored_match = (
                    in_surface
                    & (circ_dh <= settings.ROAD_SURFACE_COLORED_HUE_TOL)
                    & (sat_diff <= int(round(colored_sat_tol)))
                )
                if not off_locked_mat:
                    # Keep bright overhead specular light reflections inside glossy colored mats
                    # without admitting darker/same-luma neutral gray floor tiles
                    glare_min_luma = min(
                        max_mask_val,
                        int(round(road_luma + settings.ROAD_SURFACE_GLARE_LUMA_BOOST)),
                    )
                    bright_glare = (small_gray >= glare_min_luma) & (small_sat <= int(round(road_sat)))
                    in_surface = colored_match | bright_glare
                else:
                    in_surface = colored_match

        surface_candidates = in_surface.astype(np.uint8) * settings.BINARY_MASK_MAX_VAL

        # Prevent bottom purple LED glare from punching holes in the bottom of the connected road mask
        if led_glare_mask is not None and np.any(led_glare_mask) and np.any(surface_candidates):
            led_small = cv2.resize(
                led_glare_mask,
                (small_w, small_h),
                interpolation=cv2.INTER_NEAREST,
            )
            surface_candidates = cv2.bitwise_or(surface_candidates, led_small)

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
            return np.zeros((roi_h, roi_w), dtype=np.uint8)

        anchor_y0 = int(small_h * settings.ROAD_ANCHOR_Y_START_RATIO)
        anchor_y1 = max(anchor_y0 + 1, int(small_h * settings.ROAD_ANCHOR_Y_END_RATIO))
        anchor_x0 = int(small_w * settings.ROAD_ANCHOR_X_START_RATIO)
        anchor_x1 = max(anchor_x0 + 1, int(small_w * settings.ROAD_ANCHOR_X_END_RATIO))
        anchor_labels = np.unique(labels[anchor_y0:anchor_y1, anchor_x0:anchor_x1])
        anchor_labels = anchor_labels[anchor_labels > 0]

        if anchor_labels.size == 0:
            return np.zeros((roi_h, roi_w), dtype=np.uint8)

        # Keep the dominant connected mat component anchored directly in front of the car
        dominant_label = int(
            max(anchor_labels, key=lambda lbl: int(stats[int(lbl), cv2.CC_STAT_AREA]))
        )
        road_small = (labels == dominant_label).astype(np.uint8) * settings.BINARY_MASK_MAX_VAL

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
            return np.zeros((roi_h, roi_w), dtype=np.uint8)

        return cv2.resize(road_small, (roi_w, roi_h), interpolation=cv2.INTER_NEAREST)

    def _compute_edge_mask(self, roi_clahe: np.ndarray) -> np.ndarray:
        """Compute fast Canny edge mask at debug resolution without full-ROI Sobel overhead.

        input: roi_clahe (np.ndarray) blurred grayscale ROI image
        output: binary uint8 edge mask (0 or 255) at canonical debug scale
        """
        roi_w = roi_clahe.shape[1]
        stride = (
            settings.VISION_DEBUG_STRIDE
            if roi_w > int(settings.VISION_REF_WIDTH_PX)
            else 1
        )
        edge_src = roi_clahe[::stride, ::stride] if stride > 1 else roi_clahe
        return cv2.Canny(
            edge_src,
            settings.CANNY_LOW_THRESHOLD,
            settings.CANNY_HIGH_THRESHOLD,
        )

    @staticmethod
    def _compute_saturation_deviation_mask(
        roi_hsv: Optional[np.ndarray],
        roi_gray: np.ndarray,
        road_luma: float,
        road_sat: Optional[float] = None,
    ) -> np.ndarray:
        """Compute color-agnostic HSV saturation deviation mask for colored ink on neutral mats only.

        input: roi_hsv (Optional[np.ndarray] precomputed HSV ROI), roi_gray (np.ndarray blurred V-channel ROI), road_luma (float), road_sat (Optional[float])
        output: binary uint8 mask (0/255) highlighting high-saturation colored ink markings while rejecting warm floor hues and glare on colored mats
        """
        roi_h, roi_w = roi_gray.shape[:2]
        if roi_hsv is None or roi_hsv.ndim != settings.BGR_CHANNEL_COUNT:
            return np.zeros((roi_h, roi_w), dtype=np.uint8)
        # On saturated colored mats (e.g. pink), low-saturation white glare must NOT trigger saturation markings
        if road_sat is not None and road_sat > settings.ROAD_SURFACE_NEUTRAL_SAT_MAX:
            return np.zeros((roi_h, roi_w), dtype=np.uint8)

        # Use pre-downsampled HSV ROI (or downsample if caller supplied full-res HSV) for <0.4 ms gating
        sh, sw = roi_hsv.shape[:2]
        if sh == roi_h and sw == roi_w and roi_w > int(settings.VISION_REF_WIDTH_PX):
            stride = settings.VISION_DEBUG_STRIDE
            hue = roi_hsv[::stride, ::stride, 0]
            sat = roi_hsv[::stride, ::stride, 1]
            gray_s = roi_gray[::stride, ::stride]
            sh, sw = sat.shape[:2]
        else:
            hue = roi_hsv[:, :, 0]
            sat = roi_hsv[:, :, 1]
            gray_s = (
                cv2.resize(roi_gray, (sw, sh), interpolation=cv2.INTER_NEAREST)
                if (sh != roi_h or sw != roi_w)
                else roi_gray
            )
        if int(sat.max()) < int(settings.SATURATION_DEVIATION_THRESHOLD):
            return np.zeros((roi_h, roi_w), dtype=np.uint8)
        n_bands = max(1, min(sh, settings.SATURATION_BAND_COUNT))
        edges = np.linspace(0, sh, n_bands + 1, dtype=np.int32)
        sat_dev = np.empty((sh, sw), dtype=np.uint8)
        for idx in range(n_bands):
            y0 = int(edges[idx])
            y1 = int(edges[idx + 1])
            if y1 <= y0:
                continue
            band = sat[y0:y1, :]
            med_sat = int(
                round(
                    ColorAgnosticPreprocessor._fast_uint8_percentile(
                        band[::2, ::2].ravel(),
                        settings.WHEEL_PERCENT_CENTER,
                    )
                )
            )
            sat_dev[y0:y1, :] = cv2.absdiff(band, med_sat)

        luma_diff = cv2.absdiff(gray_s, int(round(road_luma)))
        is_warm_floor = (hue >= settings.WARM_FLOOR_HUE_MIN) & (
            hue <= settings.WARM_FLOOR_HUE_MAX
        )
        valid = (
            (sat_dev >= int(settings.SATURATION_DEVIATION_THRESHOLD))
            & (luma_diff >= int(settings.SATURATION_CONTRAST_GATE_MIN))
            & (~is_warm_floor)
        )
        if not np.any(valid):
            return np.zeros((roi_h, roi_w), dtype=np.uint8)
        small_mask = valid.astype(np.uint8) * settings.BINARY_MASK_MAX_VAL
        if sh != roi_h or sw != roi_w:
            return cv2.resize(small_mask, (roi_w, roi_h), interpolation=cv2.INTER_NEAREST)
        return small_mask

    def _extract_markings(
        self,
        roi_gray: np.ndarray,
        road_luma: float,
        polarity: str,
        road_mask: np.ndarray,
        sat_mask: Optional[np.ndarray] = None,
        led_glare_mask: Optional[np.ndarray] = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Extract polarity-symmetric lane markings via shadow-immune local background subtraction and warm-filtered saturation.

        input: roi_gray (np.ndarray blurred V-channel ROI), road_luma (float), polarity (str), road_mask (np.ndarray), sat_mask (Optional[np.ndarray]), led_glare_mask (Optional[np.ndarray])
        output: tuple of (cleaned_dash_mask, border_preserving_wall_mask) uint8 binary masks
        """
        roi_h, roi_w = roi_gray.shape[:2]
        if not np.any(road_mask):
            empty = np.zeros((roi_h, roi_w), dtype=np.uint8)
            return (empty, empty.copy())

        local_thr = int(
            round(
                max(
                    settings.CONTRAST_MIN_THRESHOLD,
                    float(self._profile.adaptive_c_offset) * settings.CONTRAST_OFFSET_GAIN,
                )
            )
        )
        local_thr = max(1, min(int(settings.BINARY_MASK_MAX_VAL) - 1, local_thr))

        # Scale box-filter window proportionally to ROI width so smooth table/leg shadows cancel out completely
        w_scale = float(roi_w) / settings.VISION_REF_WIDTH_PX
        k_w = max(settings.LOCAL_BG_MIN_KERNEL_SIZE, int(round(settings.LOCAL_BG_KERNEL_W_REF * w_scale)))
        k_h = max(settings.LOCAL_BG_MIN_KERNEL_SIZE, int(round(settings.LOCAL_BG_KERNEL_H_REF * w_scale)))
        if k_w % 2 == 0:
            k_w += 1
        if k_h % 2 == 0:
            k_h += 1
        k_w = min(k_w, roi_w if roi_w % 2 == 1 else max(1, roi_w - 1))
        k_h = min(k_h, roi_h if roi_h % 2 == 1 else max(1, roi_h - 1))

        local_bg = cv2.boxFilter(
            roi_gray,
            ddepth=-1,
            ksize=(max(1, k_w), max(1, k_h)),
            borderType=cv2.BORDER_REPLICATE,
        )
        road_ref_u8 = max(0, min(int(settings.BINARY_MASK_MAX_VAL), int(round(road_luma))))
        if polarity == settings.POLARITY_DARK_ON_LIGHT:
            diff = cv2.subtract(local_bg, roi_gray)
            global_diff = cv2.subtract(road_ref_u8, roi_gray)
        else:
            diff = cv2.subtract(roi_gray, local_bg)
            global_diff = cv2.subtract(roi_gray, road_ref_u8)
        _, contrast_mask = cv2.threshold(
            diff, local_thr, settings.BINARY_MASK_MAX_VAL, cv2.THRESH_BINARY
        )
        # Fill solid interiors of wide close-up dashes/borders where the local box filter falls inside the stroke
        global_thr = max(
            settings.GLOBAL_CONTRAST_FILL_MIN_DIFF,
            int(round(float(local_thr) * settings.GLOBAL_CONTRAST_FILL_MULT)),
        )
        global_thr = max(1, min(int(settings.BINARY_MASK_MAX_VAL) - 1, global_thr))
        _, global_fill_mask = cv2.threshold(
            global_diff, global_thr, settings.BINARY_MASK_MAX_VAL, cv2.THRESH_BINARY
        )
        contrast_mask = cv2.bitwise_or(contrast_mask, global_fill_mask)

        if sat_mask is not None and sat_mask.shape[:2] == contrast_mask.shape[:2]:
            strong_markings = cv2.bitwise_or(contrast_mask, sat_mask)
        else:
            strong_markings = contrast_mask

        # Restrict strictly to the isolated road mat surface and suppress bottom purple LED glare
        masked = cv2.bitwise_and(strong_markings, road_mask)
        if led_glare_mask is not None and led_glare_mask.shape[:2] == masked.shape[:2] and np.any(led_glare_mask):
            masked = cv2.bitwise_and(masked, cv2.bitwise_not(led_glare_mask))

        # Clean isolated dust speckles and close minor dash fractures for discrete dash extraction
        cleaned = cv2.morphologyEx(masked, cv2.MORPH_OPEN, self._open_kernel)
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, self._close_kernel)

        # Preserve ONLY already-continuous long thin horizontal corner walls in upper ROI
        # Run horizontal wall morphology at canonical 320px scale for 6x speedup on 640px inputs
        horiz_cut_y = min(roi_h, max(1, int(round(float(roi_h) * settings.BORDER_HORIZ_MAX_Y_RATIO))))
        upper_masked = masked[:horiz_cut_y, :]
        if roi_w > int(settings.VISION_REF_WIDTH_PX):
            stride = settings.VISION_DEBUG_STRIDE
            upper_small = upper_masked[::stride, ::stride]
            horiz_opened = cv2.morphologyEx(
                upper_small, cv2.MORPH_OPEN, self._border_horiz_open_kernel
            )
            if not np.any(horiz_opened):
                return (cleaned, cleaned)
            horiz_small = cv2.morphologyEx(
                horiz_opened, cv2.MORPH_CLOSE, self._border_horiz_close_kernel
            )
            horiz_preserved = cv2.resize(
                horiz_small, (roi_w, horiz_cut_y), interpolation=cv2.INTER_NEAREST
            )
        else:
            horiz_opened = cv2.morphologyEx(
                upper_masked, cv2.MORPH_OPEN, self._border_horiz_open_kernel
            )
            if not np.any(horiz_opened):
                return (cleaned, cleaned)
            horiz_preserved = cv2.morphologyEx(
                horiz_opened, cv2.MORPH_CLOSE, self._border_horiz_close_kernel
            )
        border_mask = cleaned.copy()
        border_mask[:horiz_cut_y, :] = cv2.bitwise_or(
            border_mask[:horiz_cut_y, :], horiz_preserved
        )
        return (cleaned, border_mask)
