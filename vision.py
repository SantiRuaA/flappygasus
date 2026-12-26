"""Módulo de visión por computadora para detectar el pájaro y el hueco de las tuberías."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np


@dataclass
class BirdDetection:
    x: float
    y: float
    bbox: tuple[int, int, int, int]  # (x, y, w, h)
    detected: bool = True


@dataclass
class GapDetection:
    pipe_left: int
    pipe_right: int
    gap_top: int
    gap_bottom: int
    gap_center_y: float
    gap_height: float
    single_sided: bool = False


def build_hsv_mask(hsv_frame: np.ndarray, ranges: list[dict[str, Any]]) -> np.ndarray:
    """Crea una máscara binaria combinando uno o más rangos HSV (soporta cruce H=0/179)."""
    if not ranges:
        return np.zeros(hsv_frame.shape[:2], dtype=np.uint8)

    combined = np.zeros(hsv_frame.shape[:2], dtype=np.uint8)
    for r in ranges:
        low = np.array(r["lower"], dtype=np.uint8)
        high = np.array(r["upper"], dtype=np.uint8)
        if low[0] <= high[0]:
            mask = cv2.inRange(hsv_frame, low, high)
        else:
            # Color rojo que cruza el límite 179 -> 0 en OpenCV HSV.
            low1 = np.array([low[0], low[1], low[2]], dtype=np.uint8)
            high1 = np.array([179, high[1], high[2]], dtype=np.uint8)
            low2 = np.array([0, low[1], low[2]], dtype=np.uint8)
            high2 = np.array([high[0], high[1], high[2]], dtype=np.uint8)
            mask = cv2.bitwise_or(
                cv2.inRange(hsv_frame, low1, high1),
                cv2.inRange(hsv_frame, low2, high2),
            )
        combined = cv2.bitwise_or(combined, mask)
    return combined


def get_play_area_bounds(height: int, cfg: dict[str, Any]) -> tuple[int, int]:
    """Devuelve (y_top, y_bottom) del área jugable excluyendo HUD y suelo."""
    play_cfg = cfg["play_area"]
    y_top = int(round(height * float(play_cfg["top_margin_ratio"])))
    y_bottom = int(round(height * (1.0 - float(play_cfg["bottom_margin_ratio"]))))
    y_top = max(0, min(y_top, height - 2))
    y_bottom = max(y_top + 2, min(y_bottom, height))
    return y_top, y_bottom


def find_bird(
    hsv_frame: np.ndarray,
    cfg: dict[str, Any],
    prev_bird: BirdDetection | None = None,
) -> tuple[BirdDetection | None, np.ndarray]:
    """Detecta la posición (x, y) del pájaro usando color HSV."""
    bird_cfg = cfg["bird"]
    h, w = hsv_frame.shape[:2]
    y_top, y_bottom = get_play_area_bounds(h, cfg)

    if not bird_cfg.get("enabled", True):
        return None, np.zeros((h, w), dtype=np.uint8)

    mask = build_hsv_mask(hsv_frame, bird_cfg["ranges"])
    # Recorta fuera del área jugable y fuera de la banda horizontal del pájaro.
    x_min = max(0, int(w * float(bird_cfg.get("search_x_min_ratio", 0.05))))
    x_max = min(w, int(w * float(bird_cfg.get("search_x_max_ratio", 0.55))))

    roi_mask = np.zeros_like(mask)
    roi_mask[y_top:y_bottom, x_min:x_max] = mask[y_top:y_bottom, x_min:x_max]

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    roi_mask = cv2.morphologyEx(roi_mask, cv2.MORPH_OPEN, kernel)
    roi_mask = cv2.morphologyEx(roi_mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(roi_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_area = float(bird_cfg.get("min_area", 80))
    max_area = float(bird_cfg.get("max_area", 25000))

    best_score = -1e18
    best_det: BirdDetection | None = None

    ref_x = prev_bird.x if prev_bird is not None else w * float(bird_cfg.get("fallback_x_ratio", 0.28))

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area or area > max_area:
            continue
        bx, by, bw, bh = cv2.boundingRect(cnt)
        cx = bx + bw * 0.5
        cy = by + bh * 0.5

        # Filtra objetos excesivamente alargados (como partes de una tubería o texto).
        aspect = bw / max(bh, 1)
        if aspect < 0.35 or aspect > 2.8:
            continue

        # Prefiere contornos cercanos a la X esperada y de buen tamaño.
        dist_penalty = abs(cx - ref_x) * 3.0
        if prev_bird is not None:
            dist_penalty += abs(cy - prev_bird.y) * 0.5
        score = area - dist_penalty
        if score > best_score:
            best_score = score
            best_det = BirdDetection(x=cx, y=cy, bbox=(bx, by, bw, bh), detected=True)

    return best_det, roi_mask


def _find_contiguous_runs(boolean_1d: np.ndarray, min_len: int) -> list[tuple[int, int]]:
    """Devuelve pares (inicio, fin_exclusivo) de segmentos True contiguos."""
    padded = np.concatenate(([False], boolean_1d, [False]))
    diffs = np.diff(padded.astype(np.int8))
    starts = np.where(diffs == 1)[0]
    ends = np.where(diffs == -1)[0]
    return [(int(s), int(e)) for s, e in zip(starts, ends) if (e - s) >= min_len]


def _bridge_small_gaps(boolean_1d: np.ndarray, max_hole: int) -> np.ndarray:
    """Une segmentos True separados por pequeños huecos de ruido."""
    out = boolean_1d.copy()
    runs = _find_contiguous_runs(~out, 1)
    for s, e in runs:
        if s > 0 and e < len(out) and (e - s) <= max_hole:
            out[s:e] = True
    return out


def find_next_gap(
    hsv_frame: np.ndarray,
    cfg: dict[str, Any],
    bird_left_x: float,
) -> tuple[GapDetection | None, np.ndarray]:
    """Detecta la próxima tubería que aún no haya salido completamente por detrás del pájaro."""
    pipe_cfg = cfg["pipe"]
    h, w = hsv_frame.shape[:2]
    y_top, y_bottom = get_play_area_bounds(h, cfg)
    play_h = y_bottom - y_top

    mask = build_hsv_mask(hsv_frame, pipe_cfg["ranges"])
    roi = np.zeros_like(mask)
    roi[y_top:y_bottom, :] = mask[y_top:y_bottom, :]

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    roi = cv2.morphologyEx(roi, cv2.MORPH_OPEN, kernel)

    pass_margin = float(pipe_cfg.get("pass_margin_px", 12))
    col_threshold = float(pipe_cfg.get("col_density_threshold", 0.08))
    min_pipe_w = max(4, int(pipe_cfg.get("min_pipe_width_px", 14)))

    # Densidad de píxeles de obstáculo en cada columna.
    col_density = (roi[y_top:y_bottom, :] > 0).mean(axis=0)
    is_pipe_col = col_density >= col_threshold
    is_pipe_col = _bridge_small_gaps(is_pipe_col, max_hole=6)

    pipe_runs = _find_contiguous_runs(is_pipe_col, min_len=min_pipe_w)

    min_gap_h = max(12, int(play_h * float(pipe_cfg.get("min_gap_height_ratio", 0.10))))
    max_gap_h = int(play_h * float(pipe_cfg.get("max_gap_height_ratio", 0.65)))
    est_gap_h = play_h * float(pipe_cfg.get("estimated_gap_height_ratio", 0.24))

    for p_left, p_right in pipe_runs:
        # Solo cambia al siguiente obstáculo cuando todo el cuerpo (borde izquierdo) ya salió.
        if p_right < (bird_left_x - pass_margin):
            continue

        # Proyección vertical dentro de la tubería: True = hay obstáculo en esa fila.
        strip = roi[y_top:y_bottom, p_left:p_right] > 0
        row_density = strip.mean(axis=1)
        is_pipe_row = row_density >= 0.30
        is_pipe_row = _bridge_small_gaps(is_pipe_row, max_hole=4)

        pipe_v_runs = _find_contiguous_runs(is_pipe_row, min_len=6)
        if not pipe_v_runs:
            continue

        # Caso 1: tubería arriba y tubería abajo (el hueco es el mayor espacio entre ellas).
        gap_runs = _find_contiguous_runs(~is_pipe_row, min_len=min_gap_h)
        internal_gaps = [
            (s, e)
            for s, e in gap_runs
            if s > 0 and e < play_h and (e - s) <= max_gap_h
        ]

        if internal_gaps:
            gs, ge = max(internal_gaps, key=lambda pair: pair[1] - pair[0])
            gap_top = y_top + gs
            gap_bottom = y_top + ge
            return (
                GapDetection(
                    pipe_left=p_left,
                    pipe_right=p_right,
                    gap_top=gap_top,
                    gap_bottom=gap_bottom,
                    gap_center_y=(gap_top + gap_bottom) * 0.5,
                    gap_height=float(gap_bottom - gap_top),
                    single_sided=False,
                ),
                roi,
            )

        # Caso 2: solo una tubería visible (ej. pegada al borde superior o inferior).
        if len(pipe_v_runs) == 1:
            ps, pe = pipe_v_runs[0]
            # Si toca o está cerca del borde superior, el hueco está DEBAJO.
            if ps <= int(play_h * 0.08) and (play_h - pe) >= min_gap_h:
                gap_top = y_top + pe
                gap_bottom = int(min(y_bottom, gap_top + est_gap_h))
                return (
                    GapDetection(
                        pipe_left=p_left,
                        pipe_right=p_right,
                        gap_top=gap_top,
                        gap_bottom=gap_bottom,
                        gap_center_y=(gap_top + gap_bottom) * 0.5,
                        gap_height=float(gap_bottom - gap_top),
                        single_sided=True,
                    ),
                    roi,
                )
            # Si toca o está cerca del borde inferior, el hueco está ARRIBA.
            if pe >= int(play_h * 0.92) and ps >= min_gap_h:
                gap_bottom = y_top + ps
                gap_top = int(max(y_top, gap_bottom - est_gap_h))
                return (
                    GapDetection(
                        pipe_left=p_left,
                        pipe_right=p_right,
                        gap_top=gap_top,
                        gap_bottom=gap_bottom,
                        gap_center_y=(gap_top + gap_bottom) * 0.5,
                        gap_height=float(gap_bottom - gap_top),
                        single_sided=True,
                    ),
                    roi,
                )

    return None, roi
