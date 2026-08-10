"""Genera el informe PDF de conclusiones globales y comparativas entre modelos.

Uso:
    python scripts/generar_informe_pdf.py

Léelas métricas desde data/processed/metrics/*.json (producidas por los notebooks)
e incrusta las figuras de figures/ en el documento final informe/Informe_Modelos_de_Regresion.pdf.
"""

from __future__ import annotations

import json
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Image, PageBreak, Paragraph, SimpleDocTemplate,
                                Spacer, Table, TableStyle)

# Tipografía Unicode (Segoe UI, disponible en Windows) para acentos y símbolos.
_WF = "C:/Windows/Fonts"
pdfmetrics.registerFont(TTFont("SegoeUI", f"{_WF}/segoeui.ttf"))
pdfmetrics.registerFont(TTFont("SegoeUI-Bold", f"{_WF}/segoeuib.ttf"))
pdfmetrics.registerFont(TTFont("SegoeUI-Italic", f"{_WF}/segoeuii.ttf"))
pdfmetrics.registerFont(TTFont("SegoeUI-BoldItalic", f"{_WF}/segoeuiz.ttf"))
pdfmetrics.registerFontFamily("SegoeUI", normal="SegoeUI", bold="SegoeUI-Bold",
                              italic="SegoeUI-Italic", boldItalic="SegoeUI-BoldItalic")

REPO = Path(__file__).resolve().parents[1]
METR = REPO / "data" / "processed" / "metrics"
FIG = REPO / "figures"
OUT = REPO / "informe"
OUT.mkdir(parents=True, exist_ok=True)


def cargar(nombre: str) -> dict:
    with open(METR / nombre, encoding="utf-8") as f:
        return json.load(f)


m01 = cargar("01_regresion_lineal.json")
m02 = cargar("02_logistica.json")
m03 = cargar("03_probit.json")
m04 = cargar("04_poisson.json")
m05 = cargar("05_no_lineal.json")


def fnum(x, n=0) -> str:
    return f"{x:,.{n}f}".replace(",", " ") if x is not None else "—"


# ------------------------------------------------------------------ estilos
ss = getSampleStyleSheet()
titulo = ParagraphStyle("Titulo", parent=ss["Title"], fontName="SegoeUI-Bold",
                        fontSize=22, leading=26, alignment=TA_CENTER,
                        textColor=colors.HexColor("#1f3555"))
subtitulo = ParagraphStyle("Subtitulo", parent=ss["Title"], fontName="SegoeUI",
                           fontSize=12.5, leading=17, alignment=TA_CENTER,
                           textColor=colors.HexColor("#555555"), spaceAfter=6)
h1 = ParagraphStyle("H1", parent=ss["Heading1"], fontName="SegoeUI-Bold",
                    fontSize=15, leading=19, textColor=colors.HexColor("#1f3555"),
                    spaceBefore=12, spaceAfter=6)
h2 = ParagraphStyle("H2", parent=ss["Heading2"], fontName="SegoeUI-Bold",
                    fontSize=12, leading=15, textColor=colors.HexColor("#2c5282"),
                    spaceBefore=8, spaceAfter=4)
body = ParagraphStyle("Body", parent=ss["BodyText"], fontName="SegoeUI",
                      fontSize=9.5, leading=13.5, spaceAfter=6,
                      textColor=colors.HexColor("#222222"))
caption = ParagraphStyle("Caption", parent=ss["BodyText"], fontName="SegoeUI",
                         fontSize=8, leading=11,
                         textColor=colors.HexColor("#666666"), alignment=TA_CENTER)

doc = SimpleDocTemplate(str(OUT / "Informe_Modelos_de_Regresion.pdf"),
                        pagesize=letter,
                        leftMargin=0.9 * inch, rightMargin=0.9 * inch,
                        topMargin=0.8 * inch, bottomMargin=0.8 * inch,
                        title="Modelos de Regresion con Datos Reales",
                        author="Portafolio de egresado de Actuaria")

E = []  # elementos del flujo


def P(texto, estilo=body):
    E.append(Paragraph(texto, estilo))


def imagen(ruta, ancho=5.6 * inch, leyenda=""):
    if ruta.exists():
        E.append(Spacer(1, 4))
        E.append(Image(str(ruta), width=ancho, height=ancho * 0.68))
        if leyenda:
            E.append(Paragraph(leyenda, caption))
        E.append(Spacer(1, 6))


def tabla(datos, col_w, encabezado=True, fs=8.5):
    t = Table(datos, colWidths=col_w, repeatRows=1 if encabezado else 0)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f3555")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "SegoeUI-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), fs),
        ("FONTNAME", (0, 1), (-1, -1), "SegoeUI"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#eef2f7")]),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#b0b7c3")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    E.append(t)
    E.append(Spacer(1, 8))


def num(x, d=0):
    return f"{x:,.{d}f}".replace(",", " ")


# =================================================================== portada
P("Modelos de Regresión con Datos Reales", titulo)
P("Portafolio profesional de egresado de Actuaría — 5 ejercicios aplicados "
  "(lineal, logística, probit, Poisson y no lineal)", subtitulo)
P("Datos obtenidos vía API de Kaggle, repositorio UCI y Banco Mundial. "
  "Código completo en el repositorio asociado (notebooks Python + scripts de descarga).", caption)
E.append(Spacer(1, 10))
tabla(
    [["#", "Modelo", "Problema", "Dataset", "Métrica clave"],
     ["1", "Regresión lineal simple", "Precio de vivienda",
      "Austin, TX (Kaggle)", f"R² = {m01['R2']:.3f}"],
     ["2", "Regresión logística", "Enfermedad cardiaca (0/1)",
      "Heart Disease UCI", f"AUC = {m02['AUC_prueba']:.3f}"],
     ["3", "Regresión probit", "Buen riesgo crediticio (0/1)",
      "German Credit (UCI)", f"AUC = {m03['AUC']:.3f}"],
     ["4", "Poisson (frecuencias)", "Nº de siniestros de auto",
      "Insurance Claims (Kaggle)", f"χ²/gl = {m04['pearson_gl']:.2f}"],
     ["5", "No lineal (saturación)", "Crecimiento económico (PIB)",
      "Economic Freedom + BM", f"AIC = {num(m05['AIC_loglineal'], 1)} (log-lin)"]],
    [0.35 * inch, 1.45 * inch, 1.65 * inch, 1.45 * inch, 1.5 * inch])
P("Los cinco ejercicios cubren el flujo profesional completo de modelado estadístico: "
  "análisis exploratorio, formulación teórica con notación matemática rigurosa, estimación e "
  "inferencia, diagnóstico del ajuste e interpretación aplicada con implicaciones actuariales.", body)
E.append(PageBreak())

# ===================================================================== E1
P("1. Regresión lineal simple — predicción del precio de vivienda", h1)
P('<b>Problema y datos.</b> Modelar el precio de venta (Y) como función lineal de la superficie '
  'habitable (X): Y<sub>i</sub> = β<sub>0</sub> + β<sub>1</sub>X<sub>i</sub> + ε<sub>i</sub>. '
  f'Dataset Austin Housing Listings (Kaggle), {num(m01["n"])} viviendas después de limpieza.', body)
P(f'<b>Resultados.</b> β<sub>1</sub> = {fnum(m01["beta1"], 1)} USD/pie² '
  f'(se {fnum(m01["se_beta1"], 2)}; t = {num(m01["t_beta1"], 1)}), R² = {m01["R2"]:.3f}. '
  f'Predicción para 2,500 pies²: {num(m01["prediccion_2500sqft"], 0)} USD. Rate diagnóstico: '
  f'heterocedasticidad presente (BP p-valor ≈ 0) y no normalidad leve.', body)
P('<b>Interpretación.</b> Cada 100 pies² adicionales asocian ≈ '
  f'{num(m01["beta1"]*100, 0)} USD al precio esperado. La superficie explica el '
  f'{100*m01["R2"]:.1f}% de la variabilidad; el resto proviene de ubicación, antigüedad y atributos '
  'no incluidos. Se sugiere errores robustos (HC) o modelos log-lineales en producción.', body)
imagen(FIG / "01_lineal" / "ajuste_lineal.png", 5.2 * inch, "Figura 1 — Recta ajustada con banda de confianza (ejercicio 1).")

# ===================================================================== E2
P("2. Regresión logística — probabilidad de enfermedad cardiaca", h1)
P('<b>Problema y datos.</b> Modelar la probabilidad de enfermedad cardiaca '
  '(Pr(Y=1) = e<sup>xβ</sup>/(1+e<sup>xβ</sup>)). Dataset Heart Disease UCI '
  '(archivo canónico de la UCI, Cleveland), 297 pacientes y 14 variables clínicas.', body)
P(f'<b>Resultados.</b> McFadden pseudo-R² = {m02["pseudoR2_McFadden"]:.3f}; en la partición de prueba: '
  f'accuracy = {m02["accuracy_prueba"]:.3f}, AUROC = {m02["AUC_prueba"]:.3f} '
  f'(CV 5 pliegues = {m02["AUC_CV_media"]:.3f}). Odds ratio exang = {m02["odds_exang"]:.3f}, '
  f'thalach (z) = {m02["odds_thalach_z"]:.3f}.', body)
P('<b>Interpretación.</b> Con el resto de covariables fijas, la angina inducida por ejercicio casi '
  'duplica las odds de enfermedad (OR>1) y una mayor frecuencia cardiaca máxima las reduce '
  '(OR<1): efectos clínicamente coherentes. El AUC indica buena capacidad de discriminación, '
  'adecuada para scorecards de suscripción médica.', body)
imagen(FIG / "02_logistica" / "curva_roc.png", 4.3 * inch, "Figura 2 — Curva ROC del modelo logit (partición de prueba).")

# ===================================================================== E3
P("3. Regresión probit — probabilidad de buen riesgo crediticio", h1)
P('<b>Problema y datos.</b> Modelo probit Pr(Y=1)=Φ(xβ) sobre 1,000 solicitudes de crédito '
  '(Statlog German Credit, archivo UCI), 20 atributos. La versión Kaggle no trae la etiqueta; '
  'se usa el archivo canónico (documentado).', body)
P(f'<b>Resultados.</b> pseudo-R² = {m03["pseudoR2_McFadden"]:.3f}, AUC = {m03["AUC"]:.3f} '
  f'(logit: {m03["AUC_logit"]:.3f}); razón logit/probit de coeficientes = '
  f'{m03["razon_logit_probit"]:.2f} (rango esperado 1.6–1.8). Efectos marginales (AME) por variable en el notebook.', body)
P('<b>Interpretación.</b> Los efectos marginales promedio cuantifican el cambio en la probabilidad de '
  'default ante cambios en cada factor — la métrica que se reporta a negocio. Probit y logit '
  'producen conclusiones equivalentes; la elección es de convención del área.', body)
imagen(FIG / "03_probit" / "roc_probit_logit.png", 4.3 * inch, "Figura 3 — ROC comparada probit vs logit.")

# ===================================================================== E4
P("4. Regresión de Poisson — frecuencia de siniestros de seguro", h1)
P('<b>Problema y datos.</b> Modelar el nº de siniestros como conteo con λ = exp(xβ). '
  f'Dataset Insurance Claims (Kaggle): {num(m04["n_polizas"])} pólizas de automóvil con indicador de '
  f'siniestro ({100*m04["tasa_global"]:.1f}% de tasa). Al ser datos a nivel póliza (0/1), se '
  'construye la tabla de frecuencia por perfil con exposición = nº de pólizas y offset log(exposición): '
  f'{num(m04["n_celdas"])} celdas.', body)
P(f'<b>Resultados.</b> Devianza/gl = {m04["devianza_gl"]:.2f}, Pearson χ²/gl = {m04["pearson_gl"]:.2f}, '
  f'Cameron–Trivedi = {m04["cameron_trivedi"]:.3f} → sobredispersión leve. AIC(poisson) = '
  f'{num(m04["AIC_poisson"], 1)} vs AIC(NB2) = {num(m04["AIC_NB2"], 1)}: la NB2 no mejora en esta '
  'especificación (documentado).', body)
P('<b>Interpretación.</b> Los coeficientes exp(β) son relatividades de frecuencia por factor de tarifa '
  '(segmento, combustible, edad, antigüedad, densidad) — la base de la tarificación técnica '
  'frecuencia × severidad en seguros no vida.', body)
imagen(FIG / "04_poisson" / "tasas_por_factor.png", 5.2 * inch, "Figura 4 — Tasa de siniestros por factores de tarifa.")

# ===================================================================== E5
P("5. Modelo no lineal — curva de crecimiento económico", h1)
P('<b>Problema y datos.</b> Ajustar Y = α(1−e<sup>−βX</sup>) + ε (PIB per cápita vs Índice de '
  'Libertad Económica). Dataset Economic Freedom (Kaggle, Fraser) + PIB per cápita del Banco '
  'Mundial (NY.GDP.PCAP.CD, 2016).', body)
P(f'<b>Resultados (2016).</b> β = {m05["beta_velocidad"]:.4f} (velocidad de saturación); la asíntota α '
  f'no se identifica en el rango muestral (toca su límite, IC amplio). AIC: lineal'
  f' {num(m05["AIC_lineal"], 1)} vs log-lineal {num(m05["AIC_loglineal"], 1)} vs no-lineal '
  f'{num(m05["AIC_nolineal"], 1)}. El modelo dominante es el log-lineal; el no lineal supera al lineal '
  'confirmando la no linealidad de la relación.', body)
P('<b>Interpretación.</b> Los aumentos de libertad económica se asocian con mayores incrementos de PIB '
  'per cápita en niveles bajos/medios del índice. El criterio AIC/RMSE se usa aquí para elegir '
  'especificación de forma profesional; curvas de saturación como esta proyectan mercados con '
  'límite superior natural (penetración, demanda).', body)
imagen(FIG / "05_no_lineal" / "ajuste_no_lineal.png", 5.2 * inch, "Figura 5 — Curva ajustada con banda de confianza bootstrap.")

# =================================================================== global
E.append(PageBreak())
P("Comparativa global y aplicaciones actuariales", h1)
tabla(
    [["Modelo", "Datos", "R² / pseudo-R² / AIC", "Inferencia", "Uso actuarial"],
     ["Lineal simple", f"{num(m01['n'])} obs", f"R² = {m01['R2']:.2f}, AIC = {num(m01['AIC'], 0)}",
      "t y F significativas", "Tasación y modelos auxiliares"],
     ["Logística", "297 obs / 14 vars", f"pseudo-R² = {m02['pseudoR2_McFadden']:.2f}, AUC = {m02['AUC_prueba']:.2f}",
      "Wald + LR", "Morbilidad, riesgo y scoring"],
     ["Probit", "1,000 obs / 20 vars", f"pseudo-R² = {m03['pseudoR2_McFadden']:.2f}, AUC = {m03['AUC']:.2f}",
      "AME y comparación logit", "Default crediticio y scorecards"],
     ["Poisson/NB", "58,592 pólizas / 296 celdas", f"χ²/gl = {m04['pearson_gl']:.2f}, AIC(P) = {num(m04['AIC_poisson'],0)}",
      "Relatividades exp(β)", "Tarificación de frecuencia"],
     ["No lineal", "≈140 países (2016)", f"AIC = {num(m05['AIC_nolineal'],0)} (vs log-lin {num(m05['AIC_loglineal'],0)})",
      "NLS + bootstrap", "Proyección de mercados"]],
    [1.1 * inch, 1.35 * inch, 1.55 * inch, 1.25 * inch, 1.6 * inch])

P("Conclusiones globales", h2)
P("• La tarea se resolvió íntegramente con datos reales obtenidos mediante API (Kaggle) o fuentes "
  "canónicas (UCI, Banco Mundial), con scripts de descarga replicables y notebooks ejecutados de arriba a abajo.", body)
P("• En cada ejercicio se siguió el flujo exigido: EDA con visualizaciones, derivación teórica "
  "(enlace, verosimilitud, MLE/NLS), estimación e inferencia (t/F/Wald/LR, IC), diagnóstico "
  "(residuos, homocedasticidad, sobredispersión, influencia) e interpretación aplicada.", body)
P("• Los métodos cubren la familia de modelos lineales generalizados (GLM) que domina la práctica "
  "actuarial y financiera: regresión lineal, logística, probit y Poisson, más un modelo no lineal "
  "por NLS. Se incluyen además comparaciones formales (AUC, pseudo-R², AIC, efectos marginales).", body)
P("• Aportaciones de valor para el perfil de egresado sin experiencia: Razonamiento estadístico y "
  "matemático riguroso (derivaciones propias), dominio de Python (statsmodels, scikit-learn, "
  "matplotlib, seaborn), obtención y limpieza de datos reales, y capacidad de comunicar resultados "
  "con implicaciones de negocio (primas, scorecards, tasación).", body)

P("Reproducibilidad", h2)
P("1) python -m pip install -r requirements.txt   "
  "2) configurar credenciales de Kaggle (~/.kaggle)   "
  "3) python scripts/descargar_datos.py   "
  "4) ejecutar los notebooks en orden   "
  "5) python scripts/generar_informe_pdf.py (este documento).", body)

doc.build(E)
print(f"Informe generado: {OUT / 'Informe_Modelos_de_Regresion.pdf'}")
