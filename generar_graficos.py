"""Genera las tres figuras de la demo y muestra la tabla de métricas."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
from typing import Iterable

os.environ.setdefault(
    "MPLCONFIGDIR", str(Path(__file__).resolve().parent / ".matplotlib-cache")
)

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import gaussian_kde

from modelos_control import ComparisonResult, simulate_comparison
from simulador_planta import SimulationConfig


def _plot_density(ax: plt.Axes, values: Iterable[float], label: str, color: str) -> None:
    data = np.asarray(list(values), dtype=float)
    low, high = float(data.min()), float(data.max())
    padding = max((high - low) * 0.18, 0.02)
    x = np.linspace(low - padding, high + padding, 240)
    if np.std(data, ddof=1) > 1e-8:
        density = gaussian_kde(data)(x)
        ax.plot(x, density, color=color, linewidth=2.2, label=label)
        ax.fill_between(x, density, color=color, alpha=0.10)
    else:
        ax.hist(data, bins=12, density=True, histtype="step", color=color, label=label)


def build_figures(result: ComparisonResult) -> tuple[plt.Figure, plt.Figure, plt.Figure]:
    """Construye Fig. 7, Fig. 8 y Fig. 9 con las salidas de una simulación."""
    # Figura 7: trayectorias y eje secundario para la incertidumbre epistémica.
    fig7, ax = plt.subplots(figsize=(11.5, 5.8))
    x = result.expert["sample"].to_numpy()
    ax.plot(
        x,
        result.expert["setpoint_mm"],
        color="black",
        linewidth=1.8,
        marker="o",
        markersize=2.7,
        label="Ajuste experto de referencia",
    )
    ax.plot(
        x,
        result.flotgail["setpoint_mm"],
        color="#1769ff",
        linewidth=1.8,
        marker=".",
        markersize=4,
        label="FlotGAIL aplicado",
    )
    ax.plot(
        x,
        result.gail["setpoint_mm"],
        color="#34a853",
        linewidth=1.6,
        marker=".",
        markersize=4,
        label="GAIL estándar aplicado",
    )
    fig7.suptitle("Fig. 7 · Ajuste de pulpa e incertidumbre simulada", y=0.985)
    ax.set_xlabel("Muestra de prueba (intervalo de 12 min)")
    ax.set_ylabel("Setpoint Roughing II (mm)")
    ax.set_ylim(328, 382)
    ax.grid(True, alpha=0.24)

    ax2 = ax.twinx()
    uncertainty = result.scenario["uncertainty_mm"].to_numpy()
    ax2.plot(
        x,
        uncertainty,
        color="#f28e2b",
        linestyle="--",
        linewidth=1.7,
        label="u: desviación estándar GPR",
    )
    ax2.axhline(
        result.surrogate.config.uncertainty_threshold,
        color="#b35c00",
        linestyle=":",
        linewidth=1.1,
        label=f"Umbral u ({result.surrogate.config.uncertainty_threshold:.1f} mm)",
    )
    ax2.set_ylabel("Incertidumbre u (mm)", color="#b35c00")
    ax2.tick_params(axis="y", labelcolor="#b35c00")

    for label, sample in (("A", 15), ("B", 32), ("C", 48)):
        ax.axvline(sample, color="#777777", linestyle=":", linewidth=0.9, alpha=0.7)
        ax.text(sample, 380.2, label, ha="center", va="top", fontweight="bold")

    handles1, labels1 = ax.get_legend_handles_labels()
    handles2, labels2 = ax2.get_legend_handles_labels()
    fig7.legend(
        handles1 + handles2,
        labels1 + labels2,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.91),
        ncol=2,
        fontsize=8,
    )
    fig7.subplots_adjust(top=0.78, bottom=0.12, left=0.10, right=0.90)

    # Figura 8: distribución de ley de concentrado.
    fig8, ax = plt.subplots(figsize=(8.8, 5.4), constrained_layout=True)
    _plot_density(
        ax,
        result.flotgail["concentrate_grade_pct"],
        f"FlotGAIL (μ={result.flotgail['concentrate_grade_pct'].mean():.3f}%)",
        "#1769ff",
    )
    _plot_density(
        ax,
        result.gail["concentrate_grade_pct"],
        f"GAIL estándar (μ={result.gail['concentrate_grade_pct'].mean():.3f}%)",
        "#f28e2b",
    )
    ax.axvline(9.0, color="#555555", linestyle="--", linewidth=1.2, label="Objetivo: 9%")
    ax.set_title("Fig. 8 · Distribución simulada de ley de concentrado")
    ax.set_xlabel("Ley de concentrado (%)")
    ax.set_ylabel("Densidad de probabilidad")
    ax.grid(True, alpha=0.22)
    ax.legend()

    # Figura 9: distribución de recuperación teórica.
    fig9, ax = plt.subplots(figsize=(8.8, 5.4), constrained_layout=True)
    flot_recovery = result.flotgail["theoretical_recovery_pct"]
    gail_recovery = result.gail["theoretical_recovery_pct"]
    _plot_density(
        ax,
        flot_recovery,
        f"FlotGAIL (μ={flot_recovery.mean():.3f}%, σ={flot_recovery.std(ddof=1):.3f})",
        "#1769ff",
    )
    _plot_density(
        ax,
        gail_recovery,
        f"GAIL estándar (μ={gail_recovery.mean():.3f}%, σ={gail_recovery.std(ddof=1):.3f})",
        "#f28e2b",
    )
    ax.set_title("Fig. 9 · Distribución de recuperación teórica")
    ax.set_xlabel("Recuperación teórica (%)")
    ax.set_ylabel("Densidad de probabilidad")
    ax.grid(True, alpha=0.22)
    ax.legend()

    return fig7, fig8, fig9


def save_figures(
    result: ComparisonResult,
    output_dir: str | Path = "resultados",
    dpi: int = 300,
) -> list[Path]:
    """Guarda automáticamente los PNG de alta resolución."""
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    names = (
        "figura_7_trayectorias_incertidumbre.png",
        "figura_8_distribucion_ley.png",
        "figura_9_distribucion_recuperacion.png",
    )
    paths: list[Path] = []
    for fig, name in zip(build_figures(result), names):
        path = destination / name
        fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
        paths.append(path)
        plt.close(fig)
    return paths


def print_metrics(result: ComparisonResult) -> None:
    """Imprime d_JS, RMSE, MAPE y métricas metalúrgicas en consola."""
    display = result.metrics.rename(
        columns={
            "d_JS": "d_JS",
            "RMSE_mm": "RMSE (mm)",
            "MAPE_pct": "MAPE (%)",
            "Ley_media_pct": "Ley media (%)",
            "Ley_sd_pp": "Desv. ley (pp)",
            "Recuperacion_media_pct": "Recup. media (%)",
            "Recuperacion_sd_pp": "Desv. recup. (pp)",
        }
    )
    print("\nTabla comparativa de métricas")
    print(display.to_string(float_format=lambda value: f"{value:.3f}"))
    high_count = int(
        (result.scenario["uncertainty_mm"] >= result.surrogate.config.uncertainty_threshold).sum()
    )
    print(
        f"\nMuestras: {len(result.scenario)} | "
        f"intervalo: {result.surrogate.config.sample_minutes} min | "
        f"picos de u sobre umbral: {high_count}"
    )


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42, help="Semilla aleatoria (por defecto: 42).")
    parser.add_argument(
        "--umbral-u",
        type=float,
        default=2.0,
        help="Umbral en mm para activar la política conservadora.",
    )
    parser.add_argument(
        "--output-dir",
        default="resultados",
        help="Carpeta donde guardar las figuras PNG.",
    )
    parser.add_argument(
        "--sin-calibracion",
        action="store_true",
        help="Usa la salida metalúrgica sintética sin anclarla a los agregados del paper.",
    )
    args = parser.parse_args()
    config = SimulationConfig(
        seed=args.seed,
        uncertainty_threshold=args.umbral_u,
        calibrate_to_paper=not args.sin_calibracion,
    )
    result = simulate_comparison(config)
    paths = save_figures(result, args.output_dir, dpi=300)
    print_metrics(result)
    print("\nFiguras guardadas:")
    for path in paths:
        print(f"- {path.resolve()}")


if __name__ == "__main__":
    main()

