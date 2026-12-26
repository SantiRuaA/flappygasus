"""Controlador predictivo de salto con soporte para obstáculos fijos y móviles."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from vision import GapDetection


@dataclass
class ControlDecision:
    should_jump: bool
    target_y: float
    predicted_y: float
    vy: float
    reason: str
    flap_rise_px: float = 0.0
    gap_vy: float = 0.0
    pred_gap_top: int | None = None
    pred_gap_bottom: int | None = None


class JumpController:
    """Estima velocidad del personaje, altura real de salto y movimiento vertical del obstáculo."""

    def __init__(self) -> None:
        self._last_y: float | None = None
        self._last_t: float | None = None
        self._vy: float = 0.0
        self._last_jump_t: float = -1e9

        # Estimación adaptativa de cuántos px sube el cuerpo en cada salto.
        self._flap_rise_px: float = 65.0
        self._tracking_jump: bool = False
        self._jump_start_y: float = 0.0
        self._jump_min_y: float = 0.0

        # Seguimiento del movimiento vertical y horizontal del obstáculo actual.
        self._last_pipe_right: int | None = None
        self._last_gap_center: float | None = None
        self._last_gap_t: float | None = None
        self._gap_vy: float = 0.0
        self._pipe_vx: float = 175.0  # px/s hacia la izquierda

    def reset(self) -> None:
        self._last_y = None
        self._last_t = None
        self._vy = 0.0
        self._last_jump_t = -1e9
        self._tracking_jump = False
        self._last_pipe_right = None
        self._last_gap_center = None
        self._last_gap_t = None
        self._gap_vy = 0.0

    def notify_jump(self, now: float, bird_y: float | None = None) -> None:
        self._last_jump_t = now
        if bird_y is not None:
            self._tracking_jump = True
            self._jump_start_y = bird_y
            self._jump_min_y = bird_y

    def _update_pipe_motion(self, now: float, gap: GapDetection | None) -> None:
        if gap is None:
            self._last_pipe_right = None
            self._last_gap_center = None
            self._last_gap_t = None
            self._gap_vy = 0.0
            return

        # Si pipe_right salta hacia la derecha (> 35 px), cambiamos a un obstáculo nuevo.
        is_new_pipe = (
            self._last_pipe_right is None
            or self._last_gap_t is None
            or (gap.pipe_right - self._last_pipe_right) > 35
            or (now - self._last_gap_t) > 0.25
        )
        if is_new_pipe:
            self._last_pipe_right = gap.pipe_right
            self._last_gap_center = gap.gap_center_y
            self._last_gap_t = now
            self._gap_vy = 0.0
            return

        dt = now - self._last_gap_t
        if dt >= 0.008:
            # Velocidad horizontal hacia la izquierda (px/s).
            dx = self._last_pipe_right - gap.pipe_right
            if dx > 0:
                inst_vx = dx / dt
                if 40.0 <= inst_vx <= 800.0:
                    self._pipe_vx = 0.25 * inst_vx + 0.75 * self._pipe_vx

            # Velocidad vertical del hueco (positiva = bajando, negativa = subiendo).
            inst_gap_vy = (gap.gap_center_y - self._last_gap_center) / dt
            if abs(inst_gap_vy) <= 800.0:
                self._gap_vy = 0.45 * inst_gap_vy + 0.55 * self._gap_vy

            self._last_pipe_right = gap.pipe_right
            self._last_gap_center = gap.gap_center_y
            self._last_gap_t = now

    def update(
        self,
        now: float,
        bird_y: float,
        play_top: int,
        play_bottom: int,
        gap: GapDetection | None,
        cfg: dict[str, Any],
        bird_bbox: tuple[int, int, int, int] | None = None,
    ) -> ControlDecision:
        ctrl = cfg["control"]
        cooldown = float(ctrl.get("cooldown_s", 0.13))
        lookahead = float(ctrl.get("lookahead_s", 0.025))
        gravity = float(ctrl.get("gravity_px_s2", 1400.0))
        offset_ratio = float(ctrl.get("target_offset_ratio", 0.26))
        top_safety = float(ctrl.get("top_safety_margin_px", 20))
        bottom_safety = float(ctrl.get("bottom_safety_margin_px", 12))
        idle_ratio = float(ctrl.get("idle_target_ratio", 0.50))
        max_pipe_lead = float(ctrl.get("moving_pipe_lead_s", 0.13))

        cfg_flap_rise = float(ctrl.get("flap_rise_px", self._flap_rise_px))
        if self._last_jump_t < -1e8:
            self._flap_rise_px = cfg_flap_rise

        if bird_bbox is not None:
            bx, by, bw, bh = bird_bbox
            bird_left = float(bx)
            bird_right = float(bx + bw)
            bird_top = float(by)
            bird_bottom = float(by + bh)
            half_h = bh * 0.5
        else:
            bird_left = bird_right = 0.0
            bird_top = bird_y - 18.0
            bird_bottom = bird_y + 18.0
            half_h = 18.0

        # Estimación suavizada de velocidad vertical del personaje.
        if self._last_y is not None and self._last_t is not None:
            dt = now - self._last_t
            if 0.001 <= dt <= 0.20:
                inst_vy = (bird_y - self._last_y) / dt
                if abs(inst_vy) < 3500.0:
                    self._vy = 0.55 * inst_vy + 0.45 * self._vy
                else:
                    self._vy = 0.0
            elif dt > 0.20:
                self._vy = 0.0
        self._last_y = bird_y
        self._last_t = now

        # Aprende cuánto sube un salto real al llegar a la cúspide.
        if self._tracking_jump:
            if bird_y < self._jump_min_y:
                self._jump_min_y = bird_y
            elif (now - self._last_jump_t) > 0.08 and self._vy > 35.0:
                observed = self._jump_start_y - self._jump_min_y
                if 20.0 <= observed <= 140.0:
                    self._flap_rise_px = 0.72 * self._flap_rise_px + 0.28 * observed
                self._tracking_jump = False

        # Actualiza velocidad del obstáculo actual.
        self._update_pipe_motion(now, gap)
        pipe_moving_fast = abs(self._gap_vy) >= 45.0

        pred_gap_top: int | None = None
        pred_gap_bottom: int | None = None
        eff_gap_top = 0.0
        eff_gap_bottom = 0.0

        # Calcula el punto objetivo (compensando movimiento vertical si el tubo se mueve).
        if gap is not None:
            if pipe_moving_fast:
                # Tiempo estimado hasta cruzar (acotado para no pasarse cuando el tubo invierte sentido).
                if bird_bbox is not None and gap.pipe_left > bird_right:
                    t_to_entry = (gap.pipe_left - bird_right) / max(self._pipe_vx, 80.0)
                    lead_s = min(max(0.06, t_to_entry * 0.55), max_pipe_lead)
                else:
                    # Ya dentro o saliendo: horizonte corto para reaccionar instantáneamente.
                    lead_s = min(0.075, max_pipe_lead)

                delta_y = max(-85.0, min(85.0, self._gap_vy * lead_s))
                eff_gap_top = max(float(play_top), gap.gap_top + delta_y)
                eff_gap_bottom = min(float(play_bottom), gap.gap_bottom + delta_y)
                if eff_gap_bottom - eff_gap_top < 40.0:
                    eff_gap_top = float(gap.gap_top)
                    eff_gap_bottom = float(gap.gap_bottom)
                pred_gap_top = int(round(eff_gap_top))
                pred_gap_bottom = int(round(eff_gap_bottom))
            else:
                eff_gap_top = float(gap.gap_top)
                eff_gap_bottom = float(gap.gap_bottom)

            eff_center = (eff_gap_top + eff_gap_bottom) * 0.5
            eff_height = eff_gap_bottom - eff_gap_top

            # Ajuste dinámico de altura dentro del hueco según dirección del obstáculo:
            # - Subiendo rápido: apunta un poco más arriba para alcanzarlo antes.
            # - Bajando rápido: apunta más abajo para que el borde superior no golpee la cabeza.
            dyn_offset = offset_ratio
            if self._gap_vy < -80.0:
                dyn_offset = max(0.02, offset_ratio - 0.16)
            elif self._gap_vy > 60.0:
                dyn_offset = min(0.38, offset_ratio + 0.12)

            target_y = eff_center + eff_height * dyn_offset
            min_target = eff_gap_top + half_h + top_safety
            max_target = eff_gap_bottom - half_h - bottom_safety
            if min_target < max_target:
                target_y = max(min_target, min(target_y, max_target))
            else:
                target_y = eff_center
            mode_label = "GAP"
        else:
            target_y = play_top + (play_bottom - play_top) * idle_ratio
            mode_label = "IDLE"

        # Predicción física simple: y(t + dt) = y + vy*dt + 0.5*g*dt^2
        predicted_y = bird_y + self._vy * lookahead + 0.5 * gravity * (lookahead ** 2)
        predicted_bottom = bird_bottom + (predicted_y - bird_y)

        # Permite saltos ligeramente más ágiles si el obstáculo sube rápido y debemos alcanzarlo.
        eff_cooldown = cooldown
        if gap is not None and self._gap_vy < -100.0 and predicted_y >= target_y:
            eff_cooldown = max(0.08, cooldown * 0.78)

        elapsed_since_jump = now - self._last_jump_t
        if elapsed_since_jump < eff_cooldown:
            return ControlDecision(
                should_jump=False,
                target_y=target_y,
                predicted_y=predicted_y,
                vy=self._vy,
                reason="COOLDOWN",
                flap_rise_px=self._flap_rise_px,
                gap_vy=self._gap_vy,
                pred_gap_top=pred_gap_top,
                pred_gap_bottom=pred_gap_bottom,
            )

        # Emergencia: si el suelo del hueco (actual o predicho) nos va a alcanzar, salta igual.
        if gap is not None:
            floor_limit = min(float(gap.gap_bottom), eff_gap_bottom) - bottom_safety
            ceil_limit = max(float(gap.gap_top), eff_gap_top) if self._gap_vy > 45.0 else eff_gap_top
            if predicted_bottom >= floor_limit and bird_top > ceil_limit + 4.0:
                return ControlDecision(
                    should_jump=True,
                    target_y=target_y,
                    predicted_y=predicted_y,
                    vy=self._vy,
                    reason="JUMP_FLOOR",
                    flap_rise_px=self._flap_rise_px,
                    gap_vy=self._gap_vy,
                    pred_gap_top=pred_gap_top,
                    pred_gap_bottom=pred_gap_bottom,
                )

            # Protección de techo y arco de salida (usa también el techo futuro si baja rápido).
            pass_margin = float(cfg.get("pipe", {}).get("pass_margin_px", 16))
            near_or_inside = (
                bird_bbox is not None
                and bird_right >= (gap.pipe_left - 75.0)
                and bird_left <= (gap.pipe_right + pass_margin)
            )
            rise_guard = self._flap_rise_px * (1.0 if near_or_inside else 0.50)
            upward_momentum = max(0.0, -self._vy * 0.08)
            projected_peak_top = bird_top - top_safety - rise_guard - upward_momentum

            # Cuando el tubo baja rápido, se protege contra la posición más baja esperada del techo.
            guard_ceil = eff_gap_top if self._gap_vy > 45.0 else float(gap.gap_top)
            if self._gap_vy > 120.0 and near_or_inside:
                guard_ceil = max(guard_ceil, gap.gap_top + self._gap_vy * 0.09)

            if projected_peak_top < guard_ceil and self._vy < 420.0:
                return ControlDecision(
                    should_jump=False,
                    target_y=target_y,
                    predicted_y=predicted_y,
                    vy=self._vy,
                    reason="TOP_ARC_SAFE",
                    flap_rise_px=self._flap_rise_px,
                    gap_vy=self._gap_vy,
                    pred_gap_top=pred_gap_top,
                    pred_gap_bottom=pred_gap_bottom,
                )
        else:
            if bird_top < (play_top + top_safety) and self._vy < 250.0:
                return ControlDecision(
                    should_jump=False,
                    target_y=target_y,
                    predicted_y=predicted_y,
                    vy=self._vy,
                    reason="TOP_SAFE",
                    flap_rise_px=self._flap_rise_px,
                    gap_vy=self._gap_vy,
                    pred_gap_top=pred_gap_top,
                    pred_gap_bottom=pred_gap_bottom,
                )

        if predicted_y >= target_y:
            return ControlDecision(
                should_jump=True,
                target_y=target_y,
                predicted_y=predicted_y,
                vy=self._vy,
                reason=f"JUMP_{mode_label}",
                flap_rise_px=self._flap_rise_px,
                gap_vy=self._gap_vy,
                pred_gap_top=pred_gap_top,
                pred_gap_bottom=pred_gap_bottom,
            )

        return ControlDecision(
            should_jump=False,
            target_y=target_y,
            predicted_y=predicted_y,
            vy=self._vy,
            reason=f"WAIT_{mode_label}",
            flap_rise_px=self._flap_rise_px,
            gap_vy=self._gap_vy,
            pred_gap_top=pred_gap_top,
            pred_gap_bottom=pred_gap_bottom,
        )
