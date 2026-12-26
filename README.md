# Flappy Bot (Python + OpenCV)

Bot para Windows que lee la pantalla en tiempo real, detecta el pájaro y el hueco del siguiente obstáculo, calcula la velocidad vertical y hace clic (o pulsa una tecla) en el momento exacto para pasar limpio.

## Archivos

- `calibrate.py` — Asistente visual para seleccionar el área del juego y los colores del pájaro y las tuberías. Guarda `config.json`.
- `bot.py` — Bucle principal en tiempo real con ventana de depuración y atajos globales (`F8` / `F9`).
- `vision.py` — Detección HSV del pájaro (incluye soporte para rojo que cruza H=179→0) y del hueco entre tuberías (incluye tuberías de un solo lado).
- `controller.py` — Controlador predictivo con estimación de velocidad vertical, `cooldown`, horizonte `lookahead` y margen superior de seguridad.
- `capture.py` — Captura rápida con `mss` y respaldo automático con `PIL.ImageGrab`.
- `input_win.py` — Clics/teclas rápidos nativos de Windows (`SendInput`) y atajos globales sin permisos de administrador.
- `config.py` — Valores por defecto y ajuste automático de DPI en Windows.

## 1. Instalación

En tu equipo ya tienes `opencv-python`, `numpy` y `pillow`, así que funciona de inmediato. Para obtener muchos más FPS al capturar pantalla, instala `mss`:

```powershell
cd C:\Users\USER\.gemini\antigravity\scratch\flappy-bot
pip install mss
```

(O `pip install -r requirements.txt` en otro equipo.)

## 2. Calibración (solo la primera vez)

Con el juego visible en pantalla:

```powershell
python calibrate.py
```

1. **Paso 1:** Arrastra un rectángulo sobre el área del juego y pulsa `ENTER`.
2. **Paso 2:** Haz clic sobre el pájaro (varios clics si tiene varios tonos) y pulsa `ENTER`.
3. **Paso 3:** Haz clic sobre la tubería/obstáculo (claro y oscuro) y pulsa `ENTER`.
   - **Si al principio solo sale el pájaro y todavía no aparece la primera tubería:**
     - Pulsa **`N`** para hacer una nueva captura del juego en 2 segundos cuando ya salga la tubería (puedes cambiar el tiempo con `--recapture-delay 4`), **o**
     - Pulsa **`S`** para omitir ese paso, guarda la calibración del área y del pájaro, y cuando salga la primera tubería ejecuta:

```powershell
python calibrate.py --pipe-only
```

También puedes usar `--bird-only` o `--colors-only` para recalibrar sin volver a elegir el área.

## 3. Probar detección sin hacer clic

```powershell
python bot.py --dry-run
```

Verifica en la ventana `Flappy Bot Debug`:
- El cuadro verde sigue al pájaro.
- El cuadro azul/amarillo marca el **HUECO** del siguiente obstáculo.
- La línea `TARGET` está dentro de la mitad inferior del hueco.

## 4. Ejecutar el bot

```powershell
python bot.py
```

- Empieza en modo `PAUSADO` por seguridad.
- **`F8`** (global, funciona con el juego enfocado): activar / pausar.
- **`F9`** (global): salir.
- En la ventana debug: **`+` / `-`** ajusta en vivo `target_offset_ratio`, **`P`** pausa, **`Q`** sale.
- Opcional: `python bot.py --start-active` o `--no-preview` (máxima velocidad).

## 5. Ajuste fino en `config.json`

| Parámetro (`control`) | Qué hace | Si el bot... |
|---|---|---|
| `action` | `"click"` o `"key"` | Cambia a `"key"` + `"key": "space"` si tu juego usa barra espaciadora. |
| `click_pos` | `"center"` o `[x, y]` | Pon `[x, y]` fijo si quieres tocar una zona concreta (ej. emulador). |
| `target_offset_ratio` | `0.22` por defecto | **Golpea arriba:** súbelo (`0.26`–`0.32`). **Golpea abajo:** bájalo (`0.12`–`0.18`). |
| `cooldown_s` | `0.13` s | **Salta dos veces seguido:** súbelo (`0.16`–`0.20`). **No responde rápido:** bájalo (`0.09`–`0.11`). |
| `lookahead_s` | `0.025` s | **Cae tarde por lag:** súbelo (`0.04`). **Salta muy pronto y choca arriba:** bájalo (`0.015`). |
| `top_safety_margin_px` | `18` px | Margen para no saltar cuando ya está muy pegado al borde superior del hueco. |

Si los bordes superior/inferior incluyen marcador o suelo que confunden a la detección, ajusta `play_area.top_margin_ratio` y `play_area.bottom_margin_ratio`.
