# Modelos de Regresión con Datos Reales — Portafolio de Actuaría

Portafolio de egresado de **Actuaría** con 5 ejercicios aplicados de modelos de regresión sobre
datos reales obtenidos vía **API de Kaggle**, repositorio **UCI** y **Banco Mundial**.

Cada notebook ejecuta el flujo profesional completo: análisis exploratorio con visualizaciones,
formulación teórica con notación matemática rigurosa, estimación e inferencia, diagnóstico del
ajuste e interpretación aplicada con implicaciones actuariales.

| # | Modelo | Problema | Dataset | Métrica clave |
|---|--------|----------|---------|---------------|
| 1 | [Regresión lineal simple](notebooks/01_regresion_lineal_precio_vivienda.ipynb) | Predicción del precio de vivienda | Austin, TX House Listings (Kaggle) | R² = 0.218 |
| 2 | [Regresión logística](notebooks/02_regresion_logistica_enfermedad_cardiaca.ipynb) | Probabilidad de enfermedad cardiaca | Heart Disease UCI (Cleveland, UCI) | AUC = 0.785 |
| 3 | [Regresión probit](notebooks/03_regresion_probit_credito.ipynb) | Probabilidad de buen riesgo crediticio | German Credit Data (UCI) | AUC = 0.798 |
| 4 | [Regresión de Poisson](notebooks/04_regresion_poisson_siniestros_seguro.ipynb) | Frecuencia de siniestros de seguros de auto | Insurance Claims (Kaggle, 58 592 pólizas) | Poisson con offset de exposición, NB2 |
| 5 | [Modelo no lineal](notebooks/05_modelo_no_lineal_crecimiento_economico.ipynb) | Curva de crecimiento económico | Economic Freedom (Kaggle) + Banco Mundial | NLS con saturación vs log-lineal |

## Estructura

```
├── notebooks/          # 5 notebooks ejecutados (Python)
├── scripts/
│   ├── descargar_datos.py      # Descarga replicable (Kaggle API + UCI + Banco Mundial)
│   └── generar_informe_pdf.py  # Genera el informe PDF con conclusiones globales
├── data/
│   ├── raw/            # Datos originales por ejercicio
│   └── processed/metrics/  # Métricas JSON generadas por cada notebook
├── figures/            # Gráficas PNG exportadas por los notebooks
└── informe/            # Informe_Modelos_de_Regresion.pdf
```

## Reproducir

```bash
# 1. Entorno
python -m pip install -r requirements.txt

# 2. Datos (requiere cuenta y credenciales de Kaggle: ~/.kaggle/kaggle.json o
#    token de acceso KAGGLE_API_TOKEN)
python scripts/descargar_datos.py

# 3. Ejecutar los notebooks en orden (numerados 01-05) con JupyterLab,
#    o ejecutar todos desde consola:
jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb

# 4. Generar el informe PDF de conclusiones
python scripts/generar_informe_pdf.py
```

Los datasets quedan localmente en `data/raw/` para que los notebooks funcionen sin red.
Notas de fuente documentadas: el dataset `ronitf/heart-disease-uci` fue retirado de Kaggle y
se usa su archivo canónico de la UCI; la versión Kaggle de *german-credit* no incluye la etiqueta
y se usa `german.data` de UCI; el PIB per cápita se integra desde el Banco Mundial
(`NY.GDP.PCAP.CD`).

## Principales resultados

- **Lineal (vivienda):** β₁ ≈ 153.5 USD/pie² (t = 65.1); R² = 0.218; predicción útil para tasar
  viviendas comparables. Diagnóstico: heterocedasticidad (se sugiere errores robustos HC).
- **Logística (cardiopatía):** AUC ≈ 0.79 en prueba; angina (`exang`) casi duplica las odds (OR ≈ 2.0),
  mayor frecuencia cardiaca máxima reduce el riesgo (OR ≈ 0.56) — efectos clínicamente coherentes.
- **Probit (crédito):** AUC ≈ 0.80; efectos marginales promedio (AME) por factor; la razón
  logit/probit ≈ 1.7 confirma la equivalencia teórica entre ambas ligas.
- **Poisson (siniestros):** tabla de frecuencia por perfil con offset de exposición (enfoque
  actuarial); χ²/gl ≈ 1.22 (sobredispersión leve); la NB2 no mejora el AIC en esta especificación;
  los coeficientes exp(β) son relatividades de tarifa.
- **No lineal (crecimiento):** curva de saturación Y = α(1 − e^{−βX}) por NLS; el modelo
  log-lineal domina por AIC (493.7 vs 3 547 lineal y 3 138 no lineal), validando la no linealidad.

## Aplicaciones profesionales

Modelado de frecuencias para **tarificación de seguros**, *scorecards* de **riesgo crediticio** y
**suscripción médica**, tasación inmobiliaria y proyección de mercados — todo con el flujo
riguroso (EDA → formulación → estimación → diagnóstico → interpretación) que se exige en la
industria.

## Licencia

MIT. Los datasets conservan la licencia de sus fuentes originales (Kaggle/UCI/Banco Mundial).