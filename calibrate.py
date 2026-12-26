"""Asistente interactivo para calibrar región de juego y colores HSV en segundos."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from capture import ScreenCapture
from config import DEFAULT_CONFIG_PATH, enable_dpi_awareness, load_config, save_config
from vision import build_hsv_mask


def _sample_hsv_range(
    hsv_img: np.ndarray,
    x: int,
    y: int,
    h_tol: int = 12,
    s_tol: int = 65,
    v_tol: int = 65,
) -> dict[str, list[int]]:
    """Toma la mediana HSV de un parche 5x5 y genera un rango [lower, upper]."""
    h_img, w_img = hsv_img.shape[:2]
    x0, x1 = max(0, x - 2), min(w_img, x + 3)
    y0, y1 = max(0, y - 2), min(h_img, y + 3)
    patch = hsv_img[y0:y1, x0:x1].reshape(-1, 3)

    # Mediana circular para el canal Hue (0..179) para soportar rojo correctamente.
    angles = patch[:, 0].astype(np.float64) * (2.0 * np.pi / 180.0)
    mean_angle = np.arctan2(np.mean(np.sin(angles)), np.mean(np.cos(angles)))
    if mean_angle < 0:
        mean_angle += 2.0 * np.pi
    med_h = int(round(mean_angle * 180.0 / (2.0 * np.pi))) % 180
    med_s = int(round(float(np.median(patch[:, 1]))))
    med_v = int(round(float(np.median(patch[:, 2]))))

    low_h = (med_h - h_tol) % 180
    high_h = (med_h + h_tol) % 180
    low_s = max(0 if med_s < 45 else 25, med_s - s_tol)
    high_s = min(255, med_s + s_tol)
    low_v = max(0 if med_v < 45 else 25, med_v - v_tol)
    high_v = min(255, med_v + v_tol)

    return {
        "lower": [low_h, low_s, low_v],
        "upper": [high_h, high_s, high_v],
    }


def _select_region(screen_bgr: np.ndarray, offset_left: int, offset_top: int) -> dict[str, int] | None:
    """Permite arrastrar un rectángulo sobre el área del juego."""
    h, w = screen_bgr.shape[:2]
    max_w, max_h = 1280, 740
    scale = min(1.0, max_w / w, max_h / h)
    display = cv2.resize(screen_bgr, (int(w * scale), int(h * scale))) if scale < 1.0 else screen_bgr.copy()

    header_h = 54
    min_w = max(display.shape[1], 760)
    pad_x = (min_w - display.shape[1]) // 2
    canvas = np.full((display.shape[0] + header_h, min_w, 3), 24, dtype=np.uint8)
    canvas[header_h:, pad_x : pad_x + display.shape[1]] = display

    cv2.putText(
        canvas,
        "PASO 1: Arrastra un rectangulo sobre el area del juego",
        (14, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (0, 255, 255),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        "ENTER o ESPACIO = confirmar | C = cancelar",
        (14, 44),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (225, 225, 225),
        1,
        cv2.LINE_AA,
    )

    win = "Calibracion - Area del juego"
    roi = cv2.selectROI(win, canvas, showCrosshair=True, fromCenter=False)
    cv2.destroyWindow(win)

    rx, ry, rw, rh = roi
    if rw <= 10 or rh <= 10:
        return None

    # Convierte coordenadas restando el encabezado y el margen lateral.
    ix0 = max(0, min(display.shape[1], rx - pad_x))
    iy0 = max(0, min(display.shape[0], ry - header_h))
    ix1 = max(0, min(display.shape[1], rx - pad_x + rw))
    iy1 = max(0, min(display.shape[0], ry - header_h + rh))
    if (ix1 - ix0) <= 10 or (iy1 - iy0) <= 10:
        return None

    return {
        "left": offset_left + int(round(ix0 / scale)),
        "top": offset_top + int(round(iy0 / scale)),
        "width": int(round((ix1 - ix0) / scale)),
        "height": int(round((iy1 - iy0) / scale)),
    }


def _pick_color_ranges(
    crop_bgr: np.ndarray,
    title: str,
    instructions: str,
    cap: ScreenCapture,
    region: dict[str, Any],
    allow_skip: bool = True,
    recapture_delay_s: float = 2.0,
) -> tuple[list[dict[str, Any]] | None, tuple[int, int] | None, np.ndarray]:
    """Permite muestrear colores del objeto, recapturar el área y ver toda la ayuda sin cortes."""
    current_crop = crop_bgr.copy()
    hsv = cv2.cvtColor(current_crop, cv2.COLOR_BGR2HSV)
    ch, cw = current_crop.shape[:2]
    scale = min(2.4, 860 / max(cw, 1), 620 / max(ch, 1))
    disp_w, disp_h = max(1, int(cw * scale)), max(1, int(ch * scale))

    # Garantiza ancho mínimo de ventana para que nunca se corte el texto de ayuda.
    win_w = max(disp_w + 24, 760)
    pad_x = (win_w - disp_w) // 2
    header_h = 84

    ranges: list[dict[str, Any]] = []
    first_click: tuple[int, int] | None = None
    win = f"Calibracion - {title}"

    def on_mouse(event: int, x: int, y: int, _flags: int, _param: Any) -> None:
        nonlocal first_click
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        # Ignora clics fuera de la imagen (en el encabezado o los márgenes laterales).
        if y < header_h or x < pad_x or x >= pad_x + disp_w or y >= header_h + disp_h:
            return
        ox = max(0, min(cw - 1, int((x - pad_x) / scale)))
        oy = max(0, min(ch - 1, int((y - header_h) / scale)))
        if first_click is None:
            first_click = (ox, oy)
        ranges.append(_sample_hsv_range(hsv, ox, oy))
        print(f"  + Muestra #{len(ranges)} en ({ox}, {oy}) -> {ranges[-1]}")

    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(win, on_mouse)

    while True:
        mask = build_hsv_mask(hsv, ranges)
        overlay = current_crop.copy()
        if ranges:
            # Resalta en verde brillante los píxeles detectados.
            highlight = np.zeros_like(overlay)
            highlight[:, :] = (0, 255, 0)
            matched = mask > 0
            overlay[matched] = (overlay[matched] * 0.35 + highlight[matched] * 0.65).astype(np.uint8)

        view = cv2.resize(overlay, (disp_w, disp_h), interpolation=cv2.INTER_NEAREST)

        canvas = np.full((header_h + disp_h + 12, win_w, 3), 24, dtype=np.uint8)
        canvas[header_h : header_h + disp_h, pad_x : pad_x + disp_w] = view
        cv2.rectangle(canvas, (pad_x - 1, header_h - 1), (pad_x + disp_w, header_h + disp_h), (80, 80, 80), 1)

        cv2.putText(canvas, instructions, (14, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (0, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(
            canvas,
            f"Muestras: {len(ranges)} | Clic=agregar color | R=reiniciar | ENTER=guardar",
            (14, 48),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (235, 235, 235),
            1,
            cv2.LINE_AA,
        )
        line3 = f"N=nueva captura en {recapture_delay_s:.1f}s (para esperar la tuberia)"
        if allow_skip:
            line3 += " | S=omitir"
        line3 += " | ESC=cancelar"
        cv2.putText(canvas, line3, (14, 71), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (180, 220, 255), 1, cv2.LINE_AA)

        cv2.imshow(win, canvas)
        key = cv2.waitKey(30) & 0xFF

        if key in (13, 10):  # ENTER
            if ranges:
                cv2.destroyWindow(win)
                return ranges, first_click, current_crop
            print("  ! Haz al menos un clic sobre el objeto (o pulsa S para omitir).")
        elif key in (ord("r"), ord("R")):
            ranges.clear()
            first_click = None
            print("  - Muestras reiniciadas.")
        elif key in (ord("n"), ord("N")):
            print(f"  > Recapturando el area del juego en {recapture_delay_s:.1f}s...")
            countdown_end = time.perf_counter() + recapture_delay_s
            while time.perf_counter() < countdown_end:
                rem = max(0.0, countdown_end - time.perf_counter())
                msg_canvas = canvas.copy()
                cv2.rectangle(msg_canvas, (0, 0), (win_w, header_h), (20, 40, 80), -1)
                cv2.putText(
                    msg_canvas,
                    f"Cambia al juego... nueva captura en {rem:.1f}s",
                    (14, 48),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.62,
                    (0, 255, 255),
                    2,
                    cv2.LINE_AA,
                )
                cv2.imshow(win, msg_canvas)
                cv2.waitKey(40)
            current_crop = cap.grab_region(region)
            hsv = cv2.cvtColor(current_crop, cv2.COLOR_BGR2HSV)
            ch, cw = current_crop.shape[:2]
            print("  + Nueva captura lista. Ahora haz clic sobre el objeto.")
        elif allow_skip and key in (ord("s"), ord("S")):
            cv2.destroyWindow(win)
            return [], None, current_crop
        elif key == 27:  # ESC
            cv2.destroyWindow(win)
            return None, None, current_crop


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibra el area del juego y colores del bot.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--delay", type=float, default=1.5, help="Segundos antes de la primera captura.")
    parser.add_argument("--recapture-delay", type=float, default=2.0, help="Segundos de cuenta regresiva con tecla N.")
    parser.add_argument("--colors-only", action="store_true", help="Reutiliza la region guardada y calibra colores.")
    parser.add_argument("--pipe-only", action="store_true", help="Calibra solo el color de los obstaculos/tuberias.")
    parser.add_argument("--bird-only", action="store_true", help="Calibra solo el color del pajaro.")
    args = parser.parse_args()

    enable_dpi_awareness()
    cfg = load_config(args.config)

    reuse_region = args.colors_only or args.pipe_only or args.bird_only
    do_bird = not args.pipe_only
    do_pipe = not args.bird_only

    print(f"Abriendo captura en {args.delay:.1f}s... pon visible la ventana del juego.")
    time.sleep(max(0.0, args.delay))

    cap = ScreenCapture()
    try:
        print(f"Backend de captura: {cap.backend}")
        if reuse_region:
            region = cfg["region"]
            crop = cap.grab_region(region)
        else:
            screen, off_l, off_t = cap.grab_fullscreen()
            region = _select_region(screen, off_l, off_t)
            if region is None:
                print("Calibración cancelada.")
                return
            x0 = region["left"] - off_l
            y0 = region["top"] - off_t
            crop = screen[y0 : y0 + region["height"], x0 : x0 + region["width"]]
            cfg["region"] = region
            print(f"Región seleccionada: {region}")

        if do_bird:
            print("\nPASO 2: Haz clic sobre el pájaro (puedes omitir con S o recapturar con N).")
            bird_ranges, bird_click, crop = _pick_color_ranges(
                crop,
                "Pajaro",
                "PASO 2: Haz clic sobre el PAJARO (varios clics si tiene varios tonos)",
                cap,
                cfg["region"],
                allow_skip=True,
                recapture_delay_s=args.recapture_delay,
            )
            if bird_ranges is None:
                print("Calibración cancelada.")
                return
            if bird_ranges:
                cfg["bird"]["ranges"] = bird_ranges
                if bird_click is not None:
                    cfg["bird"]["fallback_x_ratio"] = round(bird_click[0] / max(crop.shape[1], 1), 3)

        if do_pipe:
            print("\nPASO 3: Si aun no sale la tuberia, pulsa N para recapturar cuando aparezca, o S para omitir.")
            pipe_ranges, _pipe_click, crop = _pick_color_ranges(
                crop,
                "Obstaculos",
                "PASO 3: Haz clic en la TUBERIA (parte clara + oscura). Pulsa N si aun no sale.",
                cap,
                cfg["region"],
                allow_skip=True,
                recapture_delay_s=args.recapture_delay,
            )
            if pipe_ranges is None:
                print("Calibración cancelada.")
                return
            if pipe_ranges:
                cfg["pipe"]["ranges"] = pipe_ranges
            elif not args.pipe_only and not reuse_region:
                # Si se omite en la calibración inicial, deja vacío para avisar claramente en el bot.
                cfg["pipe"]["ranges"] = []
    finally:
        cap.close()

    save_config(cfg, args.config)
    print(f"\nConfiguración guardada en: {args.config}")
    if not cfg["pipe"].get("ranges"):
        print("Nota: Omitiste las tuberías. Cuando aparezca la primera, ejecuta:")
        print("      python calibrate.py --pipe-only")
    print("Para probar detección: python bot.py --dry-run")
    print("Para iniciar el bot:   python bot.py   (F8 activa/pausa, F9 sale)")


if __name__ == "__main__":
    main()
