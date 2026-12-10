"""Aplicación interactiva Streamlit para la demo sintética FlotGAIL."""

from __future__ import annotations

import streamlit as st

from generar_graficos import build_figures
from modelos_control import simulate_comparison
from simulador_planta import SimulationConfig


st.set_page_config(page_title="Demo FlotGAIL", page_icon="🫧", layout="wide")
st.title("FlotGAIL · simulación de ajuste de pulpa")
st.caption(
    "Comparación sintética entre una política GAIL reactiva y una política "
    "conservadora guiada por incertidumbre. Cada muestra representa 12 minutos."
)

with st.sidebar:
    st.header("Parámetros de simulación")
    seed = st.number_input("Semilla aleatoria", min_value=0, max_value=99_999, value=42, step=1)
    threshold = st.slider(
        "Umbral de incertidumbre u (mm)",
        min_value=0.2,
        max_value=10.0,
        value=2.0,
        step=0.1,
    )
    calibrate = st.checkbox(
        "Anclar agregados metalúrgicos a la tabla 6 del paper",
        value=True,
        help=(
            "Ancla ley y recuperación sintéticas a medias y desviaciones "
            "de las tablas 5 y 6 del artículo."
        ),
    )
    st.divider()
    st.markdown(
        "**Controles simulados**\n\n"
        "Roughing II · 330–380 mm · pasos de 10 mm · acción máxima ±40 mm."
    )

config = SimulationConfig(
    seed=int(seed),
    uncertainty_threshold=float(threshold),
    calibrate_to_paper=bool(calibrate),
)


@st.cache_resource(show_spinner="Simulando la planta sintética…")
def cached_simulation(seed_value: int, threshold_value: float, calibrate_value: bool):
    """Evita volver a ajustar el GPR en cada rerun de Streamlit."""
    cached_config = SimulationConfig(
        seed=seed_value,
        uncertainty_threshold=threshold_value,
        calibrate_to_paper=calibrate_value,
    )
    return simulate_comparison(cached_config)


result = cached_simulation(int(seed), float(threshold), bool(calibrate))

col1, col2, col3 = st.columns(3)
col1.metric("Muestras", len(result.scenario))
col2.metric("Intervalo", f"{config.sample_minutes} min")
high_count = int((result.scenario["uncertainty_mm"] >= threshold).sum())
col3.metric("Muestras sobre umbral u", high_count)

st.subheader("Métricas comparativas")
st.dataframe(
    result.metrics.style.format(
        {
            "d_JS": "{:.3f}",
            "RMSE_mm": "{:.3f}",
            "MAPE_pct": "{:.3f}",
            "Ley_media_pct": "{:.3f}",
            "Ley_sd_pp": "{:.3f}",
            "Recuperacion_media_pct": "{:.3f}",
            "Recuperacion_sd_pp": "{:.3f}",
            "Setpoint_aplicado_medio_mm": "{:.1f}",
        }
    ),
    use_container_width=True,
)

fig7, fig8, fig9 = build_figures(result)
st.subheader("Trayectorias e incertidumbre")
st.pyplot(fig7, use_container_width=True)
left, right = st.columns(2)
with left:
    st.subheader("Ley de concentrado")
    st.pyplot(fig8, use_container_width=True)
with right:
    st.subheader("Recuperación teórica")
    st.pyplot(fig9, use_container_width=True)

st.info(
    "Demo sintética: se usa GaussianProcessRegressor con RBF + WhiteKernel, "
    "no la BNN del artículo. Al activar el anclaje, los agregados de recuperación "
    "se calibran a los valores publicados; esto no valida el desempeño en una planta real."
)

