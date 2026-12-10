"""Simulador sintético de un circuito de flotación de cobre.

El modelo reproduce el flujo de la Fig. 7 del artículo con datos simulados.
No contiene ni pretende reconstruir los datos DCS confidenciales de la planta.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, RBF, WhiteKernel


@dataclass(frozen=True)
class SimulationConfig:
    """Parámetros principales del experimento sintético."""

    n_samples: int = 60
    sample_minutes: int = 12
    seed: int = 42
    setpoint_min: float = 330.0
    setpoint_max: float = 380.0
    initial_setpoint: float = 350.0
    actions: tuple[int, ...] = (-40, -30, -20, -10, 0, 10, 20, 30, 40)
    uncertainty_threshold: float = 2.0
    calibrate_to_paper: bool = True


class TransitionSurrogate:
    """GPR sustituto para el siguiente nivel de pulpa.

    La desviación estándar predictiva se usa como indicador de incertidumbre.
    Los predictores están normalizados para que las tres dimensiones tengan
    escalas comparables: nivel actual, ajuste aplicado y proxy de espuma.
    """

    def __init__(self, config: SimulationConfig) -> None:
        self.config = config
        # La amplitud/longitudes fijas conservan incertidumbre fuera del
        # dominio normal; el WhiteKernel modela ruido residual de medición.
        kernel = (
            ConstantKernel(16.0, constant_value_bounds="fixed")
            * RBF(length_scale=[0.55, 0.55, 0.30], length_scale_bounds="fixed")
            + WhiteKernel(noise_level=0.04, noise_level_bounds="fixed")
        )
        self.model = GaussianProcessRegressor(
            kernel=kernel,
            normalize_y=False,
            n_restarts_optimizer=0,
            random_state=config.seed,
        )
        self.is_fitted = False

    @staticmethod
    def _scale_features(x: np.ndarray) -> np.ndarray:
        """Lleva las entradas a rangos numéricos estables para el kernel."""
        scaled = np.asarray(x, dtype=float).copy()
        scaled[..., 0] = (scaled[..., 0] - 355.0) / 25.0
        scaled[..., 1] = scaled[..., 1] / 40.0
        scaled[..., 2] = scaled[..., 2] / 1.2
        return scaled

    def fit_synthetic_history(self) -> "TransitionSurrogate":
        """Ajusta el GPR con una historia sintética dentro de operación normal."""
        current_levels = np.arange(330.0, 381.0, 10.0)
        proxy_values = np.linspace(-0.8, 0.8, 13)
        rows: list[tuple[float, float, float]] = []
        next_levels: list[float] = []

        for current in current_levels:
            for action in self.config.actions:
                for proxy in proxy_values:
                    next_level = np.clip(
                        current + action + 1.8 * proxy - 0.25 * proxy**2,
                        self.config.setpoint_min,
                        self.config.setpoint_max,
                    )
                    rows.append((current, float(action), float(proxy)))
                    next_levels.append(float(next_level))

        x = np.asarray(rows, dtype=float)
        # Ruido leve de medición para evitar una transición sintética perfecta.
        y = np.asarray(next_levels) + np.random.normal(0.0, 0.18, len(next_levels))
        self.model.fit(self._scale_features(x), y)
        self.is_fitted = True
        return self

    def predict_next_state(
        self, current_level: float, action: float, froth_proxy: float
    ) -> tuple[float, float]:
        """Devuelve el nivel siguiente esperado y su incertidumbre GPR en mm."""
        if not self.is_fitted:
            raise RuntimeError("Ajusta el TransitionSurrogate antes de predecir.")
        x = np.asarray([[current_level, action, froth_proxy]], dtype=float)
        mean, std = self.model.predict(self._scale_features(x), return_std=True)
        return float(mean[0]), float(std[0])


def build_transition_surrogate(config: SimulationConfig) -> TransitionSurrogate:
    """Crea y entrena el sustituto con la semilla configurada."""
    return TransitionSurrogate(config).fit_synthetic_history()


def generate_scenario(
    config: SimulationConfig, surrogate: TransitionSurrogate
) -> pd.DataFrame:
    """Genera 60 observaciones de prueba y tres perturbaciones no medidas.

    La perturbación metalúrgica latente no se entrega al GPR. Una variación
    asociada del aspecto de espuma sí aparece en el proxy observado, lo que
    lleva el estado fuera del dominio de entrenamiento y produce picos en u.
    """
    t = np.arange(config.n_samples)
    base_froth = 0.48 * np.sin(2 * np.pi * t / 19.0) + np.random.normal(
        0.0, 0.14, config.n_samples
    )

    hidden_ore_shift = np.zeros(config.n_samples, dtype=float)
    pulse = np.asarray([1.0, 1.8, 2.6, 1.8, 1.0])
    hidden_ore_shift[12:17] = pulse
    hidden_ore_shift[29:34] = -0.9 * pulse
    hidden_ore_shift[45:50] = 1.15 * pulse

    froth_proxy = base_froth + 0.88 * hidden_ore_shift
    feed_grade = (
        0.55
        + 0.014 * np.sin(2 * np.pi * t / 33.0)
        + np.random.normal(0.0, 0.004, config.n_samples)
        - 0.003 * hidden_ore_shift
    )
    feed_flow = (
        90_000.0
        + 520.0 * np.sin(2 * np.pi * t / 27.0)
        + np.random.normal(0.0, 130.0, config.n_samples)
    )

    # Señal de estado inferible a partir del proceso; no revela la perturbación
    # mineralógica latente completa.
    target_level_signal = (
        350.0
        + 7.0 * np.sin(2 * np.pi * t / 29.0)
        + 3.5 * np.sin(2 * np.pi * t / 13.0)
        + 2.0 * froth_proxy
    )
    true_target_level = target_level_signal + 2.8 * hidden_ore_shift

    uncertainty: list[float] = []
    predicted_next_level: list[float] = []
    for proxy in froth_proxy:
        mean, std = surrogate.predict_next_state(
            config.initial_setpoint, 0.0, float(proxy)
        )
        predicted_next_level.append(mean)
        uncertainty.append(std)

    return pd.DataFrame(
        {
            "sample": t + 1,
            "time_min": t * config.sample_minutes,
            "feed_grade_pct": feed_grade,
            "feed_flow_tpd": feed_flow,
            "froth_proxy": froth_proxy,
            "hidden_ore_shift": hidden_ore_shift,
            "target_level_signal_mm": target_level_signal,
            "true_target_level_mm": true_target_level,
            "predicted_next_level_mm": predicted_next_level,
            "uncertainty_mm": uncertainty,
            "grade_noise": np.random.normal(0.0, 1.0, config.n_samples),
            "recovery_noise": np.random.normal(0.0, 1.0, config.n_samples),
        }
    )


def theoretical_recovery(
    concentrate_grade: np.ndarray | float,
    feed_grade: np.ndarray | float,
    tailings_grade: np.ndarray | float,
) -> np.ndarray:
    """Calcula la recuperación teórica con la ecuación (24) del artículo."""
    gh = np.asarray(concentrate_grade, dtype=float)
    grc = np.asarray(feed_grade, dtype=float)
    gs2 = np.asarray(tailings_grade, dtype=float)
    denominator = grc * (gh - gs2)
    return 100.0 * gh * (grc - gs2) / denominator


def tailings_grade_for_recovery(
    concentrate_grade: np.ndarray, feed_grade: np.ndarray, recovery_pct: np.ndarray
) -> np.ndarray:
    """Invierte la ecuación de recuperación para calibrar el sustituto sintético."""
    gh = np.asarray(concentrate_grade, dtype=float)
    grc = np.asarray(feed_grade, dtype=float)
    q = np.asarray(recovery_pct, dtype=float) / 100.0
    denominator = gh - q * grc
    return gh * grc * (1.0 - q) / denominator

