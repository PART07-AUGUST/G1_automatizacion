# FlotGAIL · demo de simulación en Python

Este proyecto construye una simulación interactiva inspirada en **“FlotGAIL: An operational adjustment framework for flotation circuits using generative adversarial imitation learning”**, *Minerals Engineering* 183 (2022), 107598, DOI: 10.1016/j.mineng.2022.107598.

## Alcance y reproducibilidad

La publicación trabaja con 18 meses de datos DCS de un concentrador de cobre, 700 trayectorias seleccionadas y una red neuronal bayesiana (BNN) para el modelo de transición. Esos datos originales no están incluidos. Este proyecto genera una historia sintética de 60 muestras para mostrar el mecanismo de control y las métricas; **no replica los datos industriales ni el entrenamiento original de GAIL**.

Por especificación de esta demo, el sustituto de transición usa `GaussianProcessRegressor` de scikit-learn con kernel `RBF + WhiteKernel`. La desviación estándar predictiva del GPR es `u`. Se crean tres perturbaciones metalúrgicas latentes; el modelo no recibe la variable latente y puede elevar `u` cuando el proxy observable de espuma sale del dominio de entrenamiento.

La política “GAIL estándar” reacciona de forma agresiva a cambios del estado y no consulta `u`. “FlotGAIL” usa el mismo tipo de señal en condiciones normales y, cuando `u` supera el umbral, mantiene el setpoint o limita el cambio a ±10 mm. Las acciones aplicadas son discretas en `{-40, -30, -20, -10, 0, +10, +20, +30, +40}` mm; el setpoint queda acotado entre 330 y 380 mm.

## Métricas y calibración

La ley de concentrado se calcula como:

```text
g_hat = (g_r1 + g_r2) / 2
```

La recuperación teórica se calcula con la ecuación del artículo:

```text
r_hat = g_hat * (g_rc - g_s2) / (g_rc * (g_hat - g_s2)) * 100
```

Con la casilla de calibración activada (valor inicial), las señales metalúrgicas sintéticas se transforman afínmente para anclar la media y desviación estándar a las tablas 5 y 6. Para la ley: FlotGAIL **9.326 ± 1.158 %** y GAIL **9.806 ± 1.857 %**. Para la recuperación: FlotGAIL **87.83 ± 0.494 %** y GAIL **87.573 ± 0.716 %**. Luego se obtiene un valor sintético de ley de relave equivalente y se recalcula la recuperación mediante la ecuación anterior. Estas distribuciones calibradas sirven para comparar la forma de las salidas, no para estimar el desempeño de una planta.

El `RMSE` de FlotGAIL se calcula sobre la media continua de la política frente al setpoint experto simulado. En modo calibrado, la dispersión de ese estimador se escala al **4.183** publicado en la tabla 4; la trayectoria aplicada sigue redondeada a los pasos de acción permitidos. El `MAPE` se normaliza por el setpoint experto positivo. `d_JS` compara las distribuciones de acciones discretas mediante la distancia Jensen–Shannon. Son indicadores de demostración, no una validación independiente del resultado del artículo.

Con `--sin-calibracion` en el script o desmarcando la casilla de la app, se muestran las salidas metalúrgicas sin anclaje a esos agregados. Para un resultado determinista se usa `np.random.seed(42)` por defecto.

## Requisitos

- Python 3.10 o superior
- Dependencias de `requirements.txt`

## Instalación y ejecución

En PowerShell desde la carpeta del proyecto:

```powershell
python -m venv .venv-flotgail
.venv-flotgail\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Generar las tres figuras PNG a 300 DPI y la tabla comparativa en consola:

```powershell
python generar_graficos.py
```

Los gráficos se guardan en `resultados/`:

- `figura_7_trayectorias_incertidumbre.png`
- `figura_8_distribucion_ley.png`
- `figura_9_distribucion_recuperacion.png`

Opciones del generador:

```powershell
python generar_graficos.py --seed 42 --umbral-u 2.0 --output-dir resultados
python generar_graficos.py --sin-calibracion
```

Abrir la aplicación interactiva:

```powershell
streamlit run app_demo.py
```

## Despliegue en Render

La interfaz es una app Streamlit y el proyecto ya incluye `render.yaml`. No requiere Docker: Render puede instalar las dependencias con pip en el runtime nativo de Python. La configuración enlaza Streamlit a `0.0.0.0:$PORT`, que es el puerto que Render espera para recibir tráfico.

Para desplegarla:

1. Sube la carpeta del proyecto a un repositorio Git en GitHub, GitLab o Bitbucket. El archivo `render.yaml` debe quedar en la raíz.
2. En Render, crea un **Blueprint** y conecta ese repositorio.
3. Revisa el servicio `flotgail-demo` y aplica el Blueprint.

Puedes validar el archivo localmente con `render blueprints validate render.yaml` (Render CLI 2.7 o posterior). El servicio está configurado en el plan Free para una demo; Render lo suspende tras 15 minutos sin tráfico y el siguiente arranque puede tardar alrededor de un minuto. Si la memoria de 512 MB resulta insuficiente para cargar las dependencias, selecciona un plan con más memoria en Render.

Este directorio todavía no está enlazado a un repositorio remoto, así que Render no puede desplegarlo directamente desde aquí. Una vez que el repositorio esté publicado, el Blueprint define el runtime, el comando de inicio, el puerto y la comprobación de salud.

La app permite cambiar la semilla, el umbral de incertidumbre y el anclaje de las métricas. Los puntos A, B y C de la primera figura señalan las tres perturbaciones sintéticas.

## Archivos

- `simulador_planta.py`: escenario sintético, GPR sustituto y ecuaciones metalúrgicas.
- `modelos_control.py`: políticas, simulación de trayectorias y métricas.
- `generar_graficos.py`: exportación de figuras y tabla de consola.
- `app_demo.py`: interfaz Streamlit.
- `requirements.txt`: dependencias.

