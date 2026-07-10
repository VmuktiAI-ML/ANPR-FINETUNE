"""
plate_deblur.py — drop-in deblurring step for ANPR pipeline.

Pipeline position:  YOLO detect -> crop -> deblur_plate(crop) -> OCR

Strategy: plates on moving vehicles have mostly horizontal motion blur,
so we brute-force a small set of motion-blur PSF guesses, deblur each
with Wiener deconvolution, and return the sharpest result.
The original crop is always a candidate, so this NEVER returns
something worse than the input.

Kept deliberately lightweight (~12 candidates on grayscale) so it can
run inside a per-frame video loop without killing FPS.

Usage in your main file:
    from plate_deblur import deblur_plate
    ...
    if is_blurry(crop):
        crop = deblur_plate(crop)
"""

import cv2
import numpy as np

# Small, fast search grid. Widen it (more lengths/angles) for accuracy,
# shrink it for speed.
_LENGTHS = (9, 15, 21, 27)
_ANGLES  = (0, -5, 5)
_NSR     = 0.01

_psf_cache = {}


def _motion_psf(length: int, angle_deg: float, size: int = 48) -> np.ndarray:
    """Linear motion-blur kernel (like MATLAB fspecial('motion'))."""
    key = (length, angle_deg, size)
    if key in _psf_cache:
        return _psf_cache[key]
    psf = np.zeros((size, size), dtype=np.float32)
    center = size // 2
    rad = np.deg2rad(angle_deg)
    for i in range(length):
        t = i - length / 2
        x = int(round(center + t * np.cos(rad)))
        y = int(round(center - t * np.sin(rad)))
        if 0 <= x < size and 0 <= y < size:
            psf[y, x] = 1.0
    s = psf.sum()
    psf = psf / s if s > 0 else psf
    _psf_cache[key] = psf
    return psf


def _wiener_deconv(gray: np.ndarray, psf: np.ndarray, nsr: float) -> np.ndarray:
    """Wiener deconvolution in the frequency domain."""
    img_f = np.fft.fft2(gray.astype(np.float32))
    psf_pad = np.zeros_like(gray, dtype=np.float32)
    ph, pw = psf.shape
    ph = min(ph, psf_pad.shape[0])
    pw = min(pw, psf_pad.shape[1])
    psf_pad[:ph, :pw] = psf[:ph, :pw]
    psf_pad = np.roll(psf_pad, (-ph // 2, -pw // 2), axis=(0, 1))
    H = np.fft.fft2(psf_pad)
    wiener = np.conj(H) / (np.abs(H) ** 2 + nsr)
    out = np.real(np.fft.ifft2(img_f * wiener))
    return np.clip(out, 0, 255).astype(np.uint8)


def _sharpness(gray: np.ndarray) -> float:
    """Variance of Laplacian — higher = sharper. Same metric as is_blurry()."""
    return cv2.Laplacian(gray, cv2.CV_64F).var()


def deblur_plate(crop_bgr: np.ndarray, min_gain: float = 1.15, angle_hint: float = None) -> np.ndarray:
    """
    Try to deblur a plate crop. Returns a BGR image.

    min_gain: a deblurred candidate must be at least this much sharper
    than the original to be accepted (protects against ringing artifacts
    that inflate the Laplacian score without helping OCR).

    angle_hint: estimated motion-blur angle in degrees (e.g. from the
    tracker's frame-to-frame box displacement). When given, the PSF search
    narrows to a small window around this angle instead of brute-forcing
    the whole _ANGLES grid — faster and more accurate than guessing blind.
    """
    if crop_bgr is None or crop_bgr.size == 0:
        return crop_bgr

    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)

    # Upscale tiny crops first — deconvolution needs pixels to work with
    if gray.shape[0] < 60:
        scale = 60 / gray.shape[0]
        gray = cv2.resize(gray, None, fx=scale, fy=scale,
                          interpolation=cv2.INTER_CUBIC)

    base_score = _sharpness(gray)
    best_gray, best_score = gray, base_score * min_gain

    angles = _ANGLES if angle_hint is None else (angle_hint - 5, angle_hint, angle_hint + 5)

    for length in _LENGTHS:
        # PSF longer than the crop width is meaningless
        if length >= gray.shape[1]:
            continue
        for angle in angles:
            psf = _motion_psf(length, angle)
            out = _wiener_deconv(gray, psf, _NSR)
            score = _sharpness(out)
            if score > best_score:
                best_score, best_gray = score, out

    if best_gray is gray:
        # No candidate beat the original — return input unchanged
        return crop_bgr

    return cv2.cvtColor(best_gray, cv2.COLOR_GRAY2BGR)