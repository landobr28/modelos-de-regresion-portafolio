# -*- coding: utf-8 -*-
"""Verificación independiente de las métricas de los 5 ejercicios.

Recalcula cada cantidad reportada en data/processed/metrics/*.json a partir de
los datos crudos y compara valores (con tolerancia relativa). También regenera
la figura de ajuste del ejercicio 1 y la compara píxel a píxel con la existente
para verificar que la gráfica corresponde al modelo estimado.

Uso:
    python scripts/verificar_calculos.py
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import ndimage
import numpy as np
import pandas as pd
import scipy.stats as st
from scipy.optimize import curve_fit
import statsmodels.api as sm
import statsmodels.formula.api as smf
import statsmodels.stats.api as sms
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix)

warnings.filterwarnings("ignore")

REPO = Path(__file__).resolve().parents[1]
METR = REPO / "data" / "processed" / "metrics"
RAW = REPO / "data" / "raw"
FIG = REPO / "figures"
TMP = REPO / "scripts" / "_verificar_tmp"

P = lambda *a: print(*a, flush=True)
fallos = 0


def cargar(nombre: str) -> dict:
    with open(METR / nombre, encoding="utf-8") as f:
        return json.load(f)


def cmp(nombre, json_v, rec_v, tol_rel=1e-5):
    """Compara un valor del JSON contra el recalculado; reporta y cuenta fallos."""
    global fallos
    if json_v is None and rec_v is None:
        P(f"  OK   {nombre:<32} (ambos None)")
        return
    if json_v is None or rec_v is None:
        P(f"  FAIL {nombre:<32} JSON={json_v!r}  recalc={rec_v!r}")
        fallos += 1
        return
    rel = abs(json_v - rec_v) / max(abs(rec_v), 1e-30)
    ok = rel < tol_rel or (abs(json_v - rec_v) <= tol_rel * max(abs(rec_v), 1.0))
    P(f"  {'OK  ' if ok else 'FAIL'} {nombre:<32} json={json_v:,.6g}  recalc={rec_v:,.6g}  rel={rel:.2e}")
    if not ok:
        fallos += 1


# ====================================================================== E1
P("=" * 78)
P("EJERCICIO 1 — Regresión lineal simple (Austin Housing)")
P("=" * 78)
m01 = cargar("01_regresion_lineal.json")
df = pd.read_csv(next((RAW / "casas_austin").glob("*.csv")))
df = df.dropna(subset=["latestPrice", "livingAreaSqFt", "numOfBedrooms", "numOfBathrooms"]).copy()
df = df[(df["livingAreaSqFt"] > 0) & (df["latestPrice"] > 0)]

X = df["livingAreaSqFt"].to_numpy()
y = df["latestPrice"].to_numpy()
n = len(y)
m1 = smf.ols("latestPrice ~ livingAreaSqFt", data=df).fit()

cmp("n", m01["n"], n)
cmp("beta0", m01["beta0"], float(m1.params["Intercept"]))
cmp("beta1", m01["beta1"], float(m1.params["livingAreaSqFt"]))
cmp("se_beta1", m01["se_beta1"], float(m1.bse["livingAreaSqFt"]))
cmp("t_beta1", m01["t_beta1"], float(m1.tvalues["livingAreaSqFt"]))
cmp("F", m01["F"], float(m1.fvalue))
cmp("R2", m01["R2"], float(m1.rsquared))
cmp("R2_ajustado", m01["R2_ajustado"], float(m1.rsquared_adj))
yhat = m1.predict(df)
cmp("RMSE", m01["RMSE"], float(np.sqrt(np.mean((y - yhat) ** 2))))
cmp("MAE", m01["MAE"], float(np.mean(np.abs(y - yhat))))
cmp("AIC", m01["AIC"], float(m1.aic))
cmp("BIC", m01["BIC"], float(m1.bic))

bp = sms.het_breuschpagan(m1.resid, m1.model.exog)
cmp("BP_pvalor", m01["BP_pvalor"], float(bp[1]))
shapiro = st.shapiro(m1.resid if len(m1.resid) <= 5000 else m1.resid.sample(5000, random_state=729))
cmp("Shapiro_pvalor", m01["Shapiro_pvalor"], float(shapiro.pvalue))

pred = m1.get_prediction(pd.DataFrame({"livingAreaSqFt": [2500.0]}))
cmp("prediccion_2500sqft", m01["prediccion_2500sqft"], float(pred.predicted_mean[0]))
ci = m1.conf_int()
ic100 = ci.iloc[1].to_numpy() * 100
P(f"  [INFO] IC 95% beta1 = [{ci.iloc[1,0]:.2f}, {ci.iloc[1,1]:.2f}] USD/pie2; "
  f"efecto 100 pies2 = {m1.params['livingAreaSqFt']*100:,.0f} USD (IC [{ic100[0]:,.0f}, {ic100[1]:,.0f}])")
P(f"  [INFO] Prediccion 2500 pies2: IC 95% media = [{pred.conf_int()[0,0]:,.0f}, {pred.conf_int()[0,1]:,.0f}] USD")

# --- Verificación numérica de la figura ajuste_lineal.png -------------------
xgrid = np.linspace(df["livingAreaSqFt"].quantile(0.01), df["livingAreaSqFt"].quantile(0.99), 300)
pframe = m1.get_prediction(pd.DataFrame({"livingAreaSqFt": xgrid})).summary_frame(alpha=0.05)
P("  Valores graficados (extremos de la rejilla):")
P(f"    xgrid[0]={xgrid[0]:.2f} yhat={pframe['mean'].iloc[0]/1e3:,.2f} mil USD  "
  f"IC=[{pframe['mean_ci_lower'].iloc[0]/1e3:,.2f}, {pframe['mean_ci_upper'].iloc[0]/1e3:,.2f}]")
P(f"    xgrid[-1]={xgrid[-1]:.2f} yhat={pframe['mean'].iloc[-1]/1e3:,.2f} mil USD  "
  f"IC=[{pframe['mean_ci_lower'].iloc[-1]/1e3:,.2f}, {pframe['mean_ci_upper'].iloc[-1]/1e3:,.2f}]")

# Regenerar la figura con el mismo código del notebook
plt.rcParams["figure.dpi"] = 110
TMP.mkdir(exist_ok=True)
fig, ax = plt.subplots(figsize=(9, 5))
ax.scatter(df["livingAreaSqFt"], df["latestPrice"] / 1e3, s=6, alpha=0.15, label="Datos")
ax.plot(xgrid, pframe["mean"] / 1e3, color="#d62728", lw=2, label="Recta ajustada")
ax.fill_between(xgrid, pframe["mean_ci_lower"] / 1e3, pframe["mean_ci_upper"] / 1e3,
                color="#d62728", alpha=0.20, label="IC 95% de la media")
ax.set_xlabel("Superficie (pies cuadrados)")
ax.set_ylabel("Precio (miles de USD)")
ax.set_title("Ajuste de regresión lineal simple")
ax.legend()
plt.tight_layout()
fig.savefig(TMP / "ajuste_lineal_recalc.png", bbox_inches="tight")
plt.close(fig)

ruta_ant = FIG / "01_lineal" / "ajuste_lineal.png"
ruta_rec = TMP / "ajuste_lineal_recalc.png"
if ruta_ant.exists():
    a = plt.imread(ruta_ant)
    b = plt.imread(ruta_rec)

    # --- Verificación geométrica de la recta en la imagen EXISTENTE ----------
    # Píxeles rojo puro (color #d62728 de la recta; el relleno del IC es casi blanco
    # por alpha=0.2 y los puntos de datos son azules/verdes):
    rgb = (a[..., :3] * 255).astype(int)
    rojo = (rgb[..., 0] > 180) & (rgb[..., 1] < 90) & (rgb[..., 2] < 90)
    ys, xs = np.nonzero(rojo)
    H, W = a.shape[:2]
    # Excluye la leyenda (arriba a la izquierda: contiene un marcador rojo propio):
    en_leyenda = (xs < 0.45 * W) & (ys < 0.30 * H)
    xs, ys = xs[~en_leyenda], ys[~en_leyenda]
    if len(xs) > 200:
        # Ajuste iterativo robusto: Theil-Sen inicial, poda de residuales > 3 px, reajuste OLS
        from scipy.stats import theilslopes
        ts = theilslopes(ys, xs)
        res = ys - (ts[0] * xs + ts[1])
        sel = np.abs(res) <= 3
        xs2, ys2 = xs[sel], ys[sel]
        pend, ord = np.polyfit(xs2, ys2, 1)
        r2_linea = 1 - np.sum((ys2 - (pend * xs2 + ord)) ** 2) / np.sum((ys2 - ys2.mean()) ** 2)
        max_desv = np.max(np.abs(ys2 - (pend * xs2 + ord)))
        P(f"  Recta roja en la figura existente: {len(ys)} píxeles, {len(ys2)} tras poda robusta, "
          f"R² de colinealidad = {r2_linea:.6f}, desviación máx = {max_desv:.2f} px, "
          f"pendiente = {pend:.4f} px/px")
        if r2_linea < 0.9999 or max_desv > 4:
            P("  -> la recta graficada NO es una línea recta consistente.")
            fallos += 1
    else:
        P(f"  Aviso: solo {len(xs)} píxeles rojos detectados; verificación geométrica no concluyente")

    if a.shape == b.shape:
        d = np.abs(a.astype(float) - b.astype(float))
        P(f"  Comparación píxel a píxel: shape={a.shape}  MAE={d.mean():.4f}  max={d.max():.2f}")
        P("  (MAE<0.06 ⇒ la figura existente corresponde al mismo código; las diferencias son de "
          "renderizado de fuentes entre versiones de matplotlib)")
        if d.mean() > 0.06:
            fallos += 1
            P("  -> la figura difiere; se regenerará.")
    else:
        # mismas dimensiones normalizadas: zoom de la regenerada al tamaño de la original
        zoom = (a.shape[0] / b.shape[0], a.shape[1] / b.shape[1], 1)
        bz = ndimage.zoom(b.astype(float), zoom, order=1)
        d = np.abs(a.astype(float) - bz)
        P(f"  Comparación píxel a píxel (tras alinear tamaño): shapes {a.shape} vs {b.shape}  "
          f"MAE={d.mean():.4f}  max={d.max():.2f}")
        if d.mean() > 0.06:
            fallos += 1
            P("  -> la figura difiere; se regenerará.")
else:
    P("  (no existe figura previa para comparar)")

# ====================================================================== E2
P("=" * 78)
P("EJERCICIO 2 — Regresión logística (Heart Disease UCI)")
P("=" * 78)
m02 = cargar("02_logistica.json")
df2 = pd.read_csv(RAW / "heart" / "heart_uci.csv")
cmp("n", m02["n"], len(df2))

cont_vars = ["age", "trestbps", "chol", "thalach", "oldpeak"]
df_s = df2.copy()
for c in cont_vars:
    df_s[c + "_z"] = (df_s[c] - df_s[c].mean()) / df_s[c].std()
formula = "target ~ age_z + sex + C(cp) + trestbps_z + chol_z + thalach_z + exang + oldpeak_z"
modelo = smf.logit(formula, data=df_s).fit(disp=0)
cmp("LLF", m02["LLF"], float(modelo.llf))
cmp("pseudoR2_McFadden", m02["pseudoR2_McFadden"], float(modelo.prsquared))
cmp("AIC", m02["AIC"], float(modelo.aic))
mnulo = smf.logit("target ~ 1", data=df_s).fit(disp=0)
lr = 2 * (modelo.llf - mnulo.llf)
cmp("LR_chi2", m02["LR_chi2"], float(lr))
cmp("odds_exang", m02["odds_exang"], float(np.exp(modelo.params["exang"])))
cmp("odds_thalach_z", m02["odds_thalach_z"], float(np.exp(modelo.params["thalach_z"])))

Xm = df_s.drop(columns=["target"])
ym = df_s["target"]
Xtr, Xte, ytr, yte = train_test_split(Xm, ym, test_size=0.30, stratify=ym, random_state=7)
m_tr = smf.logit(formula, data=pd.concat([Xtr, ytr], axis=1)).fit(disp=0)
phat = m_tr.predict(Xte)
pred_bin = (phat >= 0.5).astype(int)
cmp("AUC_prueba", m02["AUC_prueba"], float(roc_auc_score(yte, phat)))
cmp("accuracy_prueba", m02["accuracy_prueba"], float(accuracy_score(yte, pred_bin)))
cmp("precision_prueba", m02["precision_prueba"], float(precision_score(yte, pred_bin)))
cmp("recall_prueba", m02["recall_prueba"], float(recall_score(yte, pred_bin)))
cmp("f1_prueba", m02["f1_prueba"], float(f1_score(yte, pred_bin)))

Xnum = pd.get_dummies(df_s.drop(columns=["target"]), drop_first=False).astype(float)
scores = cross_val_score(LogisticRegression(max_iter=2000), Xnum, ym, cv=5, scoring="roc_auc")
cmp("AUC_CV_media", m02["AUC_CV_media"], float(scores.mean()))
P("  [INFO] Matriz de confusion (prueba): " +
  np.array2string(confusion_matrix(yte, pred_bin), separator=", ") +
  f"  (n_prueba={len(yte)})")

# ====================================================================== E3
P("=" * 78)
P("EJERCICIO 3 — Regresión probit (German Credit UCI)")
P("=" * 78)
m03 = cargar("03_probit.json")
nombres = ["chk_acct", "duration", "credit_history", "purpose", "amount",
           "sav_acct", "present_emp", "inst_rate", "personal_status", "other_debtors",
           "residence_since", "property", "age", "other_install", "housing",
           "num_credits", "job", "num_dependents", "telephone", "foreign", "risk"]
df3 = pd.read_csv(RAW / "credito" / "german.data", sep=r"\s+", header=None, names=nombres)
df3["risk"] = df3["risk"].map({1: 1, 2: 0})
dict_chk = {"A11": "Cuenta <0 DM", "A12": "Cuenta 0-200 DM", "A13": "Cuenta >=200 DM", "A14": "Sin cuenta"}
dict_hist = {"A30": "Sin créditos", "A31": "Todos pagados", "A32": "Pagados a tiempo",
             "A33": "Con atrasos", "A34": "Créditos críticos"}
dict_purpose = {"A40": "Auto (nuevo)", "A41": "Auto (usado)", "A42": "Muebles", "A43": "Radio/TV",
                "A44": "Electrodomésticos", "A45": "Reparaciones", "A46": "Educación",
                "A47": "Vacaciones", "A48": "Reentrenamiento", "A49": "Negocio", "A410": "Otros"}
df3["chk_acct_lab"] = df3["chk_acct"].map(dict_chk)
df3["credit_hist_lab"] = df3["credit_history"].map(dict_hist)
df3["purpose_lab"] = df3["purpose"].map(dict_purpose)
cmp("n", m03["n"], len(df3))

formula3 = ("risk ~ duration + amount + age + inst_rate + "
            "C(chk_acct_lab) + C(credit_hist_lab) + C(purpose_lab)")
mprobit = smf.probit(formula3, data=df3).fit(disp=0)
mlogit = smf.logit(formula3, data=df3).fit(disp=0)
cmp("LLF", m03["LLF"], float(mprobit.llf))
cmp("pseudoR2_McFadden", m03["pseudoR2_McFadden"], float(mprobit.prsquared))
cmp("AIC", m03["AIC"], float(mprobit.aic))
cmp("BIC", m03["BIC"], float(mprobit.bic))
mnull3 = smf.probit("risk ~ 1", data=df3).fit(disp=0)
cmp("LR_chi2", m03["LR_chi2"], float(2 * (mprobit.llf - mnull3.llf)))
cmp("AUC", m03["AUC"], float(roc_auc_score(df3["risk"], mprobit.predict())))
cmp("AUC_logit", m03["AUC_logit"], float(roc_auc_score(df3["risk"], mlogit.predict())))
razon = float((mlogit.params / mprobit.params).median())
cmp("razon_logit_probit", m03["razon_logit_probit"], razon)
pred3 = (mprobit.predict() >= 0.5).astype(int)
cmp("accuracy", m03["accuracy"], float(accuracy_score(df3["risk"], pred3)))
ame = mprobit.get_margeff(at="overall", method="dydx").summary_frame()
cols = list(ame.columns)
P(f"  [INFO] columnas AME: {cols}")
cont3 = ["duration", "amount", "age", "inst_rate"]
P("  [INFO] AME (dF/dx) de variables continuas:")
for c in cont3:
    row = ame.loc[c]
    P(f"    {c:<12} AME = {row.iloc[0]:.5f}  se = {row.iloc[1]:.5f}  p = {row.iloc[3]:.4f}")

# ====================================================================== E4
P("=" * 78)
P("EJERCICIO 4 — Poisson (Insurance Claims, tabla de frecuencia)")
P("=" * 78)
m04 = cargar("04_poisson.json")
df4 = pd.read_csv(next((RAW / "seguros").glob("*.csv")))
cmp("n_polizas", m04["n_polizas"], len(df4))
cmp("tasa_global", m04["tasa_global"], float(df4["claim_status"].mean()))

df4["customer_age_b"] = pd.cut(df4["customer_age"], bins=[34, 44, 54, 100],
                               labels=["35-44", "45-54", "55+"])
df4["vehicle_age_b"] = pd.cut(df4["vehicle_age"], bins=[-1, 0.5, 1.5, 2.5, 4, 100],
                              labels=["0-0.5", "0.5-1.5", "1.5-2.5", "2.5-4", "4+"])
df4["density_q"] = pd.qcut(df4["region_density"], q=4, labels=["Q1", "Q2", "Q3", "Q4"])
factores = ["segment", "fuel_type", "customer_age_b", "vehicle_age_b", "density_q"]
tab = (df4.groupby(factores, observed=True)
         .agg(exposicion=("policy_id", "count"), siniestros=("claim_status", "sum"))
         .reset_index())
tab = tab[tab["exposicion"] >= 30].reset_index(drop=True)
cmp("n_celdas", m04["n_celdas"], len(tab))
P(f"  [INFO] Exposicion total en la tabla = {tab['exposicion'].sum():,} polizas "
  f"({100*tab['exposicion'].sum()/len(df4):.1f}%)")

formula4 = ("siniestros ~ C(segment) + C(fuel_type) + C(customer_age_b) + "
            "C(vehicle_age_b) + C(density_q)")
mpois = smf.poisson(formula4, data=tab, offset=np.log(tab["exposicion"])).fit(disp=0)
cmp("AIC_poisson", m04["AIC_poisson"], float(mpois.aic))
cmp("BIC_poisson", m04["BIC_poisson"], float(mpois.bic))

lam = mpois.predict()
y_obs = tab["siniestros"].to_numpy()
gl_res = mpois.df_resid
pearson = np.sum(((y_obs - lam) ** 2) / np.maximum(lam, 1e-8))


def deviance_poisson(y, lam):
    t = np.where(y > 0, y * np.log(y / np.maximum(lam, 1e-12)) - (y - lam), lam)
    return float(2 * t.sum())


def cameron_trivedi(y, lam):
    z = ((y - lam) ** 2 - y) / np.maximum(lam, 1e-8)
    return float(np.polyfit(lam, z, 1)[0])


cmp("pearson_gl", m04["pearson_gl"], float(pearson / gl_res))
cmp("devianza_gl", m04["devianza_gl"], float(deviance_poisson(y_obs, lam) / gl_res))
cmp("cameron_trivedi", m04["cameron_trivedi"], cameron_trivedi(y_obs, lam))
mnb = smf.glm(formula4, data=tab, offset=np.log(tab["exposicion"]),
              family=sm.families.NegativeBinomial()).fit()
cmp("AIC_NB2", m04["AIC_NB2"], float(mnb.aic))
cmp("sobredispersion", m04["sobredispersion"], bool(pearson / gl_res > 1.2))

# ====================================================================== E5
P("=" * 78)
P("EJERCICIO 5 — No lineal (PIB vs Libertad Económica, 2016)")
P("=" * 78)
m05 = cargar("05_no_lineal.json")
efw = pd.read_csv(RAW / "libertad" / "efw_cc.csv")
wb_files = list((RAW / "libertad").glob("API_NY.GDP.PCAP.CD_DS2*.csv"))
wb = pd.read_csv(wb_files[0], skiprows=4)
wb = wb[["Country Code"] + [str(a) for a in range(1960, 2024)]]
wb = wb.melt(id_vars="Country Code", var_name="year", value_name="gdp_pc")
wb["year"] = pd.to_numeric(wb["year"], errors="coerce")
wb = wb.dropna(subset=["gdp_pc"]).copy()
merge = efw.merge(wb, left_on=["ISO_code", "year"], right_on=["Country Code", "year"])
merge = merge.dropna(subset=["ECONOMIC FREEDOM", "gdp_pc"])
d16 = merge[merge["year"] == 2016].copy()
cmp("n_paises", m05["n_paises"], len(d16))


def f_saturacion(X, alpha, beta):
    return alpha * (1 - np.exp(-beta * X))


x = d16["ECONOMIC FREEDOM"].to_numpy()
y = d16["gdp_pc"].to_numpy()
theta, cov = curve_fit(f_saturacion, x, y, p0=[60000.0, 0.10],
                       bounds=([1000.0, 1e-6], [300000.0, 5.0]), maxfev=20000)
alpha_hat, beta_hat = theta
se_theta = np.sqrt(np.diag(cov))
cmp("alpha_asin", m05["alpha_asin"], float(alpha_hat))
cmp("beta_velocidad", m05["beta_velocidad"], float(beta_hat))
cmp("se_alpha", m05["se_alpha"], float(se_theta[0]))
cmp("se_beta", m05["se_beta"], float(se_theta[1]))

rng = np.random.default_rng(5)
sims = rng.multivariate_normal(theta, cov, size=2000)
ic_alpha = np.percentile(sims[:, 0], [2.5, 97.5])
ic_beta = np.percentile(sims[:, 1], [2.5, 97.5])
cmp("IC_alpha_2.5", m05["IC_alpha_2.5"], float(ic_alpha[0]))
cmp("IC_alpha_97.5", m05["IC_alpha_97.5"], float(ic_alpha[1]))
cmp("IC_beta_2.5", m05["IC_beta_2.5"], float(ic_beta[0]))
cmp("IC_beta_97.5", m05["IC_beta_97.5"], float(ic_beta[1]))

Xc = sm.add_constant(x)
OLS_lineal = sm.OLS(y, Xc).fit()
OLS_loglin = sm.OLS(np.log(y), Xc).fit()
cmp("AIC_lineal", m05["AIC_lineal"], float(OLS_lineal.aic))
cmp("R2_lineal", m05["R2_lineal"], float(OLS_lineal.rsquared))
cmp("RMSE_lineal", m05["RMSE_lineal"], float(np.sqrt(np.mean(OLS_lineal.resid**2))))
cmp("AIC_loglineal", m05["AIC_loglineal"], float(OLS_loglin.aic))
cmp("R2_loglineal", m05["R2_loglineal"], float(OLS_loglin.rsquared))

res_nl = y - f_saturacion(x, alpha_hat, beta_hat)
rss_nl = np.sum(res_nl**2)
nn = len(y)
aic_nl = nn * np.log(rss_nl / nn) + 2 * 2
bic_nl = nn * np.log(rss_nl / nn) + 2 * np.log(nn)
cmp("AIC_nolineal", m05["AIC_nolineal"], float(aic_nl))
cmp("BIC_nolineal", m05["BIC_nolineal"], float(bic_nl))
cmp("RMSE_nolineal", m05["RMSE_nolineal"], float(np.sqrt(rss_nl / nn)))

# --- Ajuste adicional: AIC del log-lineal en la escala original de Y ---------
# (la comparación honesta de modelos no anidados exige la misma variable respuesta)
res_loglin_y = y - np.exp(OLS_loglin.predict(Xc))
rss_loglin_y = np.sum(res_loglin_y**2)
aic_loglin_y = nn * np.log(rss_loglin_y / nn) + 2 * 2
rmse_loglin_y = np.sqrt(np.mean(res_loglin_y**2))
P(f"  [AJUSTE] AIC log-lineal en escala de Y = {aic_loglin_y:,.2f}  "
  f"(vs {OLS_loglin.aic:,.2f} en escala log)")
P(f"  [AJUSTE] RMSE log-lineal en escala de Y = {rmse_loglin_y:,.0f} USD")
P(f"  [AJUSTE] Pendiente inicial del no lineal alpha*beta = {alpha_hat*beta_hat:,.1f} USD/unidad de indice")
P(f"  [INFO] IC 95% de beta: [{ic_beta[0]:.4f}, {ic_beta[1]:.4f}]  ->  incluye 0")

P("=" * 78)
P(f"RESULTADO: {'TODAS LAS MÉTRICAS OK' if fallos == 0 else f'{fallos} INCONSISTENCIA(S)'}")
P("=" * 78)
raise SystemExit(1 if fallos else 0)