"""Bot en tiempo real para juegos estilo Flappy Bird."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from capture import ScreenCapture
from config import DEFAULT_CONFIG_PATH, enable_dpi_awareness, load_config
from controller import ControlDecision, JumpController
from input_win import HotkeyTracker, send_click, send_key
from vision import BirdDetection, GapDetection, find_bird, find_next_gap, get_play_area_bounds


def _resolve_click_pos(cfg: dict[str, Any]) -> tuple[int, int]:
    pos = cfg["control"].get("click_pos", "center")
    if isinstance(pos, (list, tuple)) and len(pos) == 2:
        return int(pos[0]), int(pos[1])
    reg = cfg["region"]
    return int(reg["left"] + reg["width"] * 0.5), int(reg["top"] + reg["height"] * 0.5)


def _trigger_jump(cfg: dict[str, Any]) -> None:
    ctrl = cfg["control"]
    action = str(ctrl.get("action", "click")).lower()
    if action == "key":
        send_key(str(ctrl.get("key", "space")))
    else:
        cx, cy = _resolve_click_pos(cfg)
        send_click(cx, cy, move_cursor=bool(ctrl.get("move_cursor", True)))


def _draw_overlay(
    frame: np.ndarray,
    play_top: int,
    play_bottom: int,
    bird: BirdDetection | None,
    gap: GapDetection | None,
    decision: ControlDecision | None,
    fps: float,
    active: bool,
    dry_run: bool,
    jump_flash_until: float,
    now: float,
    cfg: dict[str, Any],
) -> np.ndarray:
    vis = frame.copy()
    h, w = vis.shape[:2]

    # Líneas del área jugable (excluye HUD y suelo).
    cv2.line(vis, (0, play_top), (w, play_top), (90, 90, 90), 1)
    cv2.line(vis, (0, play_bottom), (w, play_bottom), (90, 90, 90), 1)

    # Dibuja la tubería y el hueco detectado.
    if gap is not None:
        cv2.rectangle(
            vis,
            (gap.pipe_left, gap.gap_top),
            (gap.pipe_right, gap.gap_bottom),
            (255, 220, 0),
            2,
        )
        cy = int(round(gap.gap_center_y))
        cv2.line(vis, (gap.pipe_left, cy), (gap.pipe_right, cy), (255, 180, 0), 1)
        label = "HUECO*" if gap.single_sided else "HUECO"
        if decision is not None and abs(decision.gap_vy) >= 45.0:
            arrow = "BAJA" if decision.gap_vy > 0 else "SUBE"
            label += f" ({arrow} {abs(decision.gap_vy):.0f}px/s)"
        cv2.putText(
            vis,
            label,
            (gap.pipe_left, max(16, gap.gap_top - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (255, 220, 0),
            1,
        )
        # Muestra el hueco predicho en magenta cuando el obstáculo se mueve rápido.
        if (
            decision is not None
            and decision.pred_gap_top is not None
            and decision.pred_gap_bottom is not None
        ):
            cv2.rectangle(
                vis,
                (gap.pipe_left + 2, decision.pred_gap_top),
                (gap.pipe_right - 2, decision.pred_gap_bottom),
                (255, 80, 255),
                1,
            )

    # Línea objetivo del controlador.
    if decision is not None:
        ty = int(round(decision.target_y))
        cv2.line(vis, (0, ty), (w, ty), (0, 255, 255), 1)
        cv2.putText(vis, "TARGET", (6, max(14, ty - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1)

    # Dibuja el pájaro y su predicción vertical.
    if bird is not None:
        bx, by, bw, bh = bird.bbox
        cv2.rectangle(vis, (bx, by), (bx + bw, by + bh), (0, 255, 0), 2)
        cx, cy = int(round(bird.x)), int(round(bird.y))
        cv2.circle(vis, (cx, cy), 4, (0, 255, 0), -1)
        if decision is not None:
            py = max(0, min(h - 1, int(round(decision.predicted_y))))
            cv2.arrowedLine(vis, (cx, cy), (cx, py), (0, 140, 255), 2, tipLength=0.3)

    # Barra superior de estado sobre un lienzo con ancho mínimo para no cortar texto.
    if dry_run:
        status_text, status_color = "DRY-RUN (solo vista)", (255, 180, 0)
    elif active:
        status_text, status_color = "ACTIVO", (0, 255, 0)
    else:
        status_text, status_color = "PAUSADO", (0, 120, 255)

    pipes_calibrated = bool(cfg.get("pipe", {}).get("ranges"))
    header_h = 74 if not pipes_calibrated else 56
    canvas_w = max(w + 16, 560)
    pad_x = (canvas_w - w) // 2
    canvas = np.full((header_h + h + 8, canvas_w, 3), 24, dtype=np.uint8)
    canvas[header_h : header_h + h, pad_x : pad_x + w] = vis
    cv2.rectangle(canvas, (pad_x - 1, header_h - 1), (pad_x + w, header_h + h), (75, 75, 75), 1)

    cv2.putText(
        canvas,
        f"{status_text} | {fps:5.1f} FPS",
        (12, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        status_color,
        2,
        cv2.LINE_AA,
    )
    if now < jump_flash_until:
        cv2.putText(
            canvas,
            "SALTO!",
            (canvas_w - 102, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.66,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )

    off_ratio = float(cfg["control"].get("target_offset_ratio", 0.22))
    reason = decision.reason if decision else "SIN_PAJARO"
    cv2.putText(
        canvas,
        f"{reason} | offset={off_ratio:+.2f} | F8=activar/pausar | F9=salir | +/- ajusta",
        (12, 44),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        (225, 225, 225),
        1,
        cv2.LINE_AA,
    )
    if not pipes_calibrated:
        cv2.putText(
            canvas,
            "Tuberias sin calibrar: ejecuta 'python calibrate.py --pipe-only'",
            (12, 65),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            (0, 200, 255),
            1,
            cv2.LINE_AA,
        )

    return canvas


def main() -> None:
    parser = argparse.ArgumentParser(description="Bot para juegos tipo Flappy Bird.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--dry-run", action="store_true", help="Detecta y calcula sin hacer clic.")
    parser.add_argument("--start-active", action="store_true", help="Empieza activo inmediatamente.")
    parser.add_argument("--no-preview", action="store_true", help="Desactiva la ventana de depuración.")
    args = parser.parse_args()

    enable_dpi_awareness()

    if not args.config.exists():
        print(f"No se encontró '{args.config}'.")
        print("Ejecuta primero: python calibrate.py")
        return

    cfg = load_config(args.config)
    show_preview = bool(cfg["debug"].get("show_preview", True)) and not args.no_preview
    preview_scale = float(cfg["debug"].get("preview_scale", 1.0))

    toggle_key = str(cfg["hotkeys"].get("toggle", "F8"))
    quit_key = str(cfg["hotkeys"].get("quit", "F9"))

    active = bool(args.start_active) and not args.dry_run
    controller = JumpController()
    hotkeys = HotkeyTracker()
    prev_bird: BirdDetection | None = None
    jump_flash_until = 0.0
    fps = 0.0
    last_t = time.perf_counter()

    cap = ScreenCapture()
    print(f"Bot iniciado | backend={cap.backend} | dry_run={args.dry_run}")
    print(f"Atajos globales: [{toggle_key}] activar/pausar | [{quit_key}] salir")
    if show_preview:
        print("En la ventana debug: [+] / [-] ajusta altura objetivo | [P] pausa | [Q] sale")
    print(f"Estado inicial: {'ACTIVO' if active else 'PAUSADO'}")

    win_name = "Flappy Bot Debug"

    try:
        while True:
            now = time.perf_counter()
            dt = max(now - last_t, 1e-6)
            last_t = now
            fps = 0.88 * fps + 0.12 * (1.0 / dt) if fps > 0 else (1.0 / dt)

            # Atajos globales (funcionan aunque el juego tenga el foco).
            if hotkeys.just_pressed(quit_key):
                print("Saliendo por atajo global...")
                break
            if hotkeys.just_pressed(toggle_key):
                if not args.dry_run:
                    active = not active
                    controller.reset()
                    print(f"Estado: {'ACTIVO' if active else 'PAUSADO'}")

            frame = cap.grab_region(cfg["region"])
            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            play_top, play_bottom = get_play_area_bounds(frame.shape[0], cfg)

            bird, _bird_mask = find_bird(hsv, cfg, prev_bird)
            if bird is not None:
                prev_bird = bird
                bird_left_x = float(bird.bbox[0])
            else:
                if prev_bird is not None:
                    bird_left_x = float(prev_bird.bbox[0])
                else:
                    bird_left_x = frame.shape[1] * float(cfg["bird"].get("fallback_x_ratio", 0.28))

            gap, _pipe_mask = find_next_gap(hsv, cfg, bird_left_x)

            decision: ControlDecision | None = None
            if bird is not None:
                decision = controller.update(
                    now,
                    bird.y,
                    play_top,
                    play_bottom,
                    gap,
                    cfg,
                    bird_bbox=bird.bbox,
                )
                if decision.should_jump:
                    jump_flash_until = now + 0.12
                    if active and not args.dry_run:
                        _trigger_jump(cfg)
                        controller.notify_jump(now, bird_y=bird.y)

            if show_preview:
                overlay = _draw_overlay(
                    frame,
                    play_top,
                    play_bottom,
                    bird,
                    gap,
                    decision,
                    fps,
                    active,
                    args.dry_run,
                    jump_flash_until,
                    now,
                    cfg,
                )
                if preview_scale != 1.0:
                    overlay = cv2.resize(
                        overlay,
                        (
                            max(1, int(overlay.shape[1] * preview_scale)),
                            max(1, int(overlay.shape[0] * preview_scale)),
                        ),
                    )
                cv2.imshow(win_name, overlay)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q"), 27):
                    break
                elif key in (ord("p"), ord("P")) and not args.dry_run:
                    active = not active
                    controller.reset()
                    print(f"Estado: {'ACTIVO' if active else 'PAUSADO'}")
                elif key in (ord("+"), ord("=")):
                    cfg["control"]["target_offset_ratio"] = round(
                        float(cfg["control"].get("target_offset_ratio", 0.22)) + 0.02, 2
                    )
                elif key in (ord("-"), ord("_")):
                    cfg["control"]["target_offset_ratio"] = round(
                        float(cfg["control"].get("target_offset_ratio", 0.22)) - 0.02, 2
                    )
            else:
                # Pequeño respiro de CPU cuando corre sin vista previa.
                time.sleep(0.002)
    finally:
        cap.close()
        if show_preview:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
