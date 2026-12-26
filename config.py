"""Configuración, lectura/escritura JSON y ajuste DPI para Windows."""

from __future__ import annotations

import copy
import ctypes
import json
from pathlib import Path
from typing import Any

DEFAULT_CONFIG_PATH = Path(__file__).with_name("config.json")

DEFAULT_CONFIG: dict[str, Any] = {
    # Región de la pantalla a capturar (en píxeles reales).
    "region": {
        "left": 100,
        "top": 100,
        "width": 480,
        "height": 720,
    },
    # Fracción vertical a ignorar arriba/abajo (HUD, marcador, suelo).
    "play_area": {
        "top_margin_ratio": 0.03,
        "bottom_margin_ratio": 0.14,
    },
    # Rangos HSV (OpenCV: H 0..179, S 0..255, V 0..255) para el pájaro.
    # Puedes tener múltiples rangos en "ranges" si el pájaro tiene varios tonos.
    "bird": {
        "enabled": True,
        "ranges": [
            {"lower": [15, 110, 120], "upper": [35, 255, 255]},
        ],
        "min_area": 80,
        "max_area": 25000,
        # Fracción horizontal aproximada del pájaro (se actualiza al detectarlo).
        "fallback_x_ratio": 0.28,
        # Limitar búsqueda del pájaro a una banda horizontal (evita falsos positivos).
        "search_x_min_ratio": 0.05,
        "search_x_max_ratio": 0.55,
    },
    # Rangos HSV para los obstáculos / tuberías.
    "pipe": {
        "ranges": [
            {"lower": [38, 70, 60], "upper": [85, 255, 255]},
        ],
        # Porcentaje mínimo de píxeles del obstáculo en una columna para contar como tubería.
        "col_density_threshold": 0.08,
        # Ancho mínimo en píxeles de una tubería válida (filtra ruido).
        "min_pipe_width_px": 14,
        # Altura mínima y máxima del hueco válido (como fracción de la altura jugable).
        "min_gap_height_ratio": 0.10,
        "max_gap_height_ratio": 0.65,
        # Altura estimada del hueco cuando solo se ve una tubería (arriba o abajo).
        "estimated_gap_height_ratio": 0.24,
        # Margen horizontal extra tras el borde izquierdo del personaje antes de cambiar de tubo.
        "pass_margin_px": 16,
    },
    # Parámetros del controlador predictivo de salto.
    "control": {
        # Acción: "click" (clic izquierdo) o "key" (pulsar tecla).
        "action": "click",
        # Tecla si action == "key": "space", "up", "w", "enter".
        "key": "space",
        # Si action == "click": "center" usa el centro de la región o [x, y] absoluto.
        "click_pos": "center",
        # Si true, mueve el cursor a click_pos antes de hacer clic.
        "move_cursor": True,
        # Tiempo mínimo entre saltos (segundos). Evita dobles saltos por latencia.
        "cooldown_s": 0.13,
        # Horizonte de predicción (segundos): compensa la latencia del clic/pantalla.
        "lookahead_s": 0.025,
        # Gravedad estimada en px/s^2 (se usa junto con la velocidad vertical suavizada).
        "gravity_px_s2": 1400.0,
        # Ajuste vertical dentro del hueco (positivo = apunta en la mitad inferior).
        # Como cada toque impulsa hacia arriba, 0.24 - 0.30 evita golpear el borde superior.
        "target_offset_ratio": 0.26,
        # Margen extra sobre el borde superior real del cuerpo (cubre alas/orejas).
        "top_safety_margin_px": 20,
        # Margen inferior respecto al borde bajo del hueco (px).
        "bottom_safety_margin_px": 12,
        # Altura inicial estimada por salto (px); el controlador se ajusta automáticamente.
        "flap_rise_px": 65,
        # Horizonte máximo de predicción para obstáculos que se mueven arriba/abajo (s).
        "moving_pipe_lead_s": 0.13,
        # Altura objetivo cuando aún no hay obstáculos visibles (fracción desde arriba).
        "idle_target_ratio": 0.50,
    },
    # Teclas globales (Windows VK codes): F8 pausa/reanuda, F9 sale.
    "hotkeys": {
        "toggle": "F8",
        "quit": "F9",
    },
    "debug": {
        "show_preview": True,
        "preview_scale": 1.0,
    },
}


def enable_dpi_awareness() -> None:
    """Activa conciencia DPI en Windows para que captura y clics coincidan 1:1."""
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)  # Per-monitor DPI aware
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def load_config(path: Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """Carga config.json y rellena campos faltantes con valores por defecto."""
    if not path.exists():
        return copy.deepcopy(DEFAULT_CONFIG)
    with path.open("r", encoding="utf-8") as f:
        user_cfg = json.load(f)
    return _deep_merge(DEFAULT_CONFIG, user_cfg)


def save_config(cfg: dict[str, Any], path: Path = DEFAULT_CONFIG_PATH) -> None:
    """Guarda la configuración en JSON legible."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)
