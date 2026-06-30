# =============================================================================
# ANÁLISE DE SÉRIES TEMPORAIS COM INTELIGÊNCIA ARTIFICIAL
# SEGURANÇA E MANUTENÇÃO AERONÁUTICA — CENIPA (2015–2023)
# =============================================================================
# Métodos: SARIMA + Prophet + LSTM + XGBoost + Ensemble
# Tema   : Previsão de Acidentes, Incidentes e Falhas Mecânicas
# Autor  : Felipe Pereira de Almeida
# Prof.  : Paula Virginia Tófoli
# Versão : 2.0 — Com Inteligência Artificial
# =============================================================================

import warnings
warnings.filterwarnings("ignore")
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"   # silencia logs do TensorFlow
os.environ["TF_ENABLE_ONEDNN_OPTS"]  = "0"

import math
import random
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy import stats

# ── statsmodels / pmdarima ─────────────────────────────────────────────────
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools   import adfuller, kpss
from statsmodels.tsa.seasonal    import seasonal_decompose
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.stats.diagnostic import acorr_ljungbox

try:
    from pmdarima import auto_arima
    PMDARIMA_OK = True
except ImportError:
    PMDARIMA_OK = False

# ── Prophet ────────────────────────────────────────────────────────────────
from prophet import Prophet
from prophet.diagnostics import cross_validation as prophet_cv, performance_metrics

# ── scikit-learn ───────────────────────────────────────────────────────────
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error

# ── XGBoost ───────────────────────────────────────────────────────────────
import xgboost as xgb

# ── TensorFlow / Keras (LSTM) ─────────────────────────────────────────────
import tensorflow as tf
tf.get_logger().setLevel("ERROR")
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers  import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

# =============================================================================
# BLOCO 1 — REPRODUTIBILIDADE
# =============================================================================
SEED = 42
random.seed(SEED); np.random.seed(SEED)
tf.random.set_seed(SEED)

print("=" * 70)
print("  SEGURANÇA AERONÁUTICA — SARIMA + IA  (v2.0)")
print("=" * 70)

# =============================================================================
# BLOCO 2 — GERAÇÃO DOS DADOS SIMULADOS (CENIPA 2015–2023)
# =============================================================================
# Dados simulados que replicam a estrutura do CENIPA: tendência + sazonalidade
# anual + ruído gaussiano.  Em produção, substituir por:
#   df = pd.read_excel("dados_seguranca_aeronautica_CENIPA.xlsx",
#                      sheet_name="Dados_Mensais_Acidentes", skiprows=2)

random.seed(SEED); np.random.seed(SEED)
registros = []
mc = 0
for year in range(2015, 2024):
    for month in range(1, 13):
        mc += 1
        trend    = 0.03 * mc
        season   = 2.0  * math.sin(2 * math.pi * month / 12)
        acc      = max(1, round(8  + trend + season + random.gauss(0, 1.2)))
        inc      = max(2, round(18 + 0.05*mc + 3*math.sin(2*math.pi*month/12)
                                + random.gauss(0, 2)))
        mf       = max(1, round(acc * 0.45 + random.gauss(0, 0.8)))
        turb     = max(0, round(mf  * 0.30 + random.gauss(0, 0.5)))
        registros.append(dict(ano=year, mes=month,
                              data=pd.Timestamp(year=year, month=month, day=1),
                              total_acidentes=acc, total_incidentes=inc,
                              falhas_mecanicas=mf, desgaste_turbina=turb,
                              indice_composto=acc + inc))

df = pd.DataFrame(registros).set_index("data")

print("\nBLOCO 2 — DADOS CARREGADOS")
print(f"Período: {df.index[0]:%b/%Y} → {df.index[-1]:%b/%Y}  |  N={len(df)}")
print(df[["total_acidentes","total_incidentes","falhas_mecanicas",
          "desgaste_turbina","indice_composto"]].describe().round(2))

# =============================================================================
# BLOCO 3 — SÉRIES TEMPORAIS
# =============================================================================
ts_comp   = df["indice_composto"].asfreq("MS")
ts_acid   = df["total_acidentes"].asfreq("MS")
ts_falhas = df["falhas_mecanicas"].asfreq("MS")
ts_turb   = df["desgaste_turbina"].asfreq("MS")

# horizonte de previsão
HORIZONTE = 12
TEST_N    = 12                     # últimos 12 meses para avaliação out-of-sample

ts_train = ts_comp.iloc[:-TEST_N]  # jan/2015 → dez/2022
ts_test  = ts_comp.iloc[-TEST_N:]  # jan/2023 → dez/2023

print(f"\nBLOCO 3 — Treino: {len(ts_train)} obs. | Teste OOS: {len(ts_test)} obs.")

# =============================================================================
# BLOCO 4 — DECOMPOSIÇÃO ADITIVA
# =============================================================================
decomp = seasonal_decompose(ts_comp, model="additive", period=12)

fig, axes = plt.subplots(4, 1, figsize=(12, 9), sharex=True)
fig.suptitle("Decomposição Aditiva — Índice Composto de Segurança Aeronáutica",
             fontsize=14, fontweight="bold", color="#1F4E79")
colors = ["#1F4E79","#2E75B6","#70AD47","#C55A11"]
labels = ["Observado","Tendência","Sazonalidade","Resíduo"]
series_list = [ts_comp, decomp.trend, decomp.seasonal, decomp.resid]
for ax, s, c, l in zip(axes, series_list, colors, labels):
    s.plot(ax=ax, color=c, linewidth=1.5)
    ax.set_ylabel(l); ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("/home/claude/fig_decomposicao.png", dpi=150, bbox_inches="tight")
plt.close()
print("\n[FIGURA] Decomposição salva.")

# =============================================================================
# BLOCO 5 — TESTE DE ESTACIONARIEDADE
# =============================================================================
print("\n" + "="*65)
print("BLOCO 5 — TESTE ADF")
print("="*65)
adf = adfuller(ts_comp, autolag="AIC")
adf_stat, adf_p = adf[0], adf[1]
print(f"Estatística: {adf_stat:.4f}  |  p-valor: {adf_p:.4f}")
d_sug = 0 if adf_p < 0.05 else 1
print(f"d sugerido: {d_sug}")

# =============================================================================
# BLOCO 6 — ACF / PACF
# =============================================================================
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 7))
plot_acf (ts_comp, lags=36, ax=ax1, color="#2E75B6", title="ACF — Índice Composto")
plot_pacf(ts_comp, lags=36, ax=ax2, color="#C55A11", title="PACF — Índice Composto")
ax1.grid(alpha=0.3); ax2.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("/home/claude/fig_acf_pacf.png", dpi=150, bbox_inches="tight")
plt.close()

# =============================================================================
# BLOCO 7 — MODELO 1: SARIMA (método original, aprimorado)
# =============================================================================
print("\n" + "="*65)
print("BLOCO 7 — MODELO 1: SARIMA")
print("="*65)

if PMDARIMA_OK:
    modelo_auto = auto_arima(
        ts_train, m=12, seasonal=True,
        d=None, D=1,                   # forçamos D=1 para capturar sazonalidade
        max_p=3, max_q=3, max_P=2, max_Q=2,
        stepwise=True,
        information_criterion="aic",
        error_action="ignore",
        suppress_warnings=True, trace=False)
    sarima_order = modelo_auto.order
    sarima_sorder = modelo_auto.seasonal_order
else:
    sarima_order, sarima_sorder = (1,1,1), (1,1,1,12)

print(f"Modelo selecionado: SARIMA{sarima_order}x{sarima_sorder}")

mdl_sarima = SARIMAX(ts_train,
                     order=sarima_order,
                     seasonal_order=sarima_sorder,
                     enforce_stationarity=False,
                     enforce_invertibility=False).fit(disp=False)

# previsão OOS
fc_sarima_oos  = mdl_sarima.forecast(steps=TEST_N)
# re-ajuste na série completa para forecast 2024
mdl_sarima_full = SARIMAX(ts_comp,
                           order=sarima_order,
                           seasonal_order=sarima_sorder,
                           enforce_stationarity=False,
                           enforce_invertibility=False).fit(disp=False)
fc_sarima_fut  = mdl_sarima_full.get_forecast(steps=HORIZONTE)
fc_sarima_mean = fc_sarima_fut.predicted_mean
fc_sarima_ci   = fc_sarima_fut.conf_int(alpha=0.05)

print(f"AIC={mdl_sarima.aic:.2f}  BIC={mdl_sarima.bic:.2f}")

# Diagnóstico dos resíduos
residuos = mdl_sarima_full.resid
lb = acorr_ljungbox(residuos, lags=[12, 24], return_df=True)
jb_stat, jb_p = stats.jarque_bera(residuos.dropna())
print("\nLjung-Box:"); print(lb.to_string())
print(f"\nJarque-Bera: stat={jb_stat:.4f}  p={jb_p:.4f}")

fig, axes = plt.subplots(2, 2, figsize=(13, 8))
fig.suptitle("Diagnóstico dos Resíduos — SARIMA Aprimorado",
             fontsize=13, fontweight="bold", color="#1F4E79")
axes[0,0].plot(residuos.index, residuos.values, color="#2E75B6", lw=0.9)
axes[0,0].axhline(0, color="red", ls="--", lw=0.8)
axes[0,0].set_title("Resíduos"); axes[0,0].grid(alpha=0.3)
axes[0,1].hist(residuos.dropna(), bins=20, density=True,
               color="#70AD47", alpha=0.7, edgecolor="white")
xr = np.linspace(residuos.dropna().min(), residuos.dropna().max(), 200)
axes[0,1].plot(xr, stats.norm.pdf(xr, residuos.mean(), residuos.std()), "r-", lw=2)
axes[0,1].set_title("Histograma"); axes[0,1].grid(alpha=0.3)
plot_acf(residuos.dropna(), lags=24, ax=axes[1,0], color="#C55A11", title="ACF Resíduos")
axes[1,0].grid(alpha=0.3)
stats.probplot(residuos.dropna(), dist="norm", plot=axes[1,1])
axes[1,1].set_title("Q-Q Plot"); axes[1,1].grid(alpha=0.3)
plt.tight_layout()
plt.savefig("/home/claude/fig_diagnostico_residuos.png", dpi=150, bbox_inches="tight")
plt.close()

# =============================================================================
# BLOCO 8 — MODELO 2: PROPHET (Facebook / Meta)
# =============================================================================
# Prophet é um modelo aditivo bayesiano que decompõe a série em:
#   y(t) = g(t) + s(t) + h(t) + ε(t)
# onde g(t) = tendência (linear/logística com changepoints automáticos)
#       s(t) = sazonalidade (Fourier terms: anual, semanal)
#       h(t) = efeito de feriados/eventos especiais
#       ε(t) = termo de erro (ruído gaussiano)
#
# Vantagens sobre SARIMA:
#   ✓ Detecta mudanças de tendência automaticamente (changepoints)
#   ✓ Múltiplas sazonalidades simultâneas (mensal, anual, feriados)
#   ✓ Robusto a valores ausentes e outliers
#   ✓ Intervalos de incerteza por amostragem MCMC / variação laplace
# =============================================================================
print("\n" + "="*65)
print("BLOCO 8 — MODELO 2: PROPHET (Meta AI)")
print("="*65)

# Prophet exige DataFrame com colunas 'ds' (datetime) e 'y' (valor)
df_prophet_train = pd.DataFrame({
    "ds": ts_train.index,
    "y" : ts_train.values
})

prophet_mdl = Prophet(
    seasonality_mode    = "additive",   # componentes aditivos
    yearly_seasonality  = True,         # captura ciclo anual (12 meses)
    weekly_seasonality  = False,        # dados mensais → sem ciclo semanal
    daily_seasonality   = False,
    changepoint_prior_scale = 0.05,     # flexibilidade da tendência (regularização)
    seasonality_prior_scale = 10,       # amplitude sazonal
    n_changepoints      = 15,           # pontos de mudança de tendência a detectar
    interval_width      = 0.95          # IC 95%
)

# Adiciona sazonalidade personalizada de meia-estação (6 meses)
prophet_mdl.add_seasonality(name="semestral", period=182.5, fourier_order=5)

prophet_mdl.fit(df_prophet_train, iter=500)

# Previsão OOS (jan/2023 → dez/2023)
future_oos = prophet_mdl.make_future_dataframe(
    periods=TEST_N + HORIZONTE, freq="MS")
fc_prophet_all = prophet_mdl.predict(future_oos)
fc_prophet_oos  = fc_prophet_all.set_index("ds")["yhat"].iloc[-TEST_N-HORIZONTE:-HORIZONTE]
fc_prophet_mean = fc_prophet_all.set_index("ds")["yhat"].iloc[-HORIZONTE:]
fc_prophet_lb   = fc_prophet_all.set_index("ds")["yhat_lower"].iloc[-HORIZONTE:]
fc_prophet_ub   = fc_prophet_all.set_index("ds")["yhat_upper"].iloc[-HORIZONTE:]

print("Prophet ajustado com sucesso.")
print(f"Changepoints detectados: {len(prophet_mdl.changepoints)}")

# Figura componentes do Prophet
fig_comp = prophet_mdl.plot_components(fc_prophet_all)
fig_comp.suptitle("Componentes do Modelo Prophet — Segurança Aeronáutica",
                  fontsize=12, fontweight="bold", color="#1F4E79")
plt.tight_layout()
plt.savefig("/home/claude/fig_prophet_componentes.png", dpi=150, bbox_inches="tight")
plt.close()
print("[FIGURA] Componentes do Prophet salva.")

# =============================================================================
# BLOCO 9 — MODELO 3: LSTM (Long Short-Term Memory)
# =============================================================================
# LSTM é uma rede neural recorrente capaz de aprender dependências de longo
# prazo em sequências temporais. Arquitetura:
#
#   Input → [LSTM(64) → Dropout(0.2)] → [LSTM(32) → Dropout(0.1)] → Dense(1)
#
# Vantagens sobre SARIMA:
#   ✓ Captura padrões não-lineares complexos
#   ✓ Aprende dependências de múltiplas escalas temporais
#   ✓ Não exige estacionariedade nem diferenciação manual
#   ✓ Pode incorporar variáveis exógenas sem reformulação
#
# Processo:
#   1. Normalização MinMax [0, 1]
#   2. Criação de janelas deslizantes (look_back = 24 meses)
#   3. Treinamento com Early Stopping (paciência = 20 épocas)
#   4. Desnormalização das previsões
# =============================================================================
print("\n" + "="*65)
print("BLOCO 9 — MODELO 3: LSTM (Rede Neural Recorrente)")
print("="*65)

LOOK_BACK = 24   # janela de observações passadas que o LSTM usa como entrada

# ── Normalização ──────────────────────────────────────────────────────────
scaler_lstm = MinMaxScaler(feature_range=(0, 1))
valores_comp = ts_comp.values.reshape(-1, 1)
dados_norm   = scaler_lstm.fit_transform(valores_comp)

# ── Criação de janelas deslizantes ────────────────────────────────────────
def criar_janelas(data, look_back=24):
    X, y = [], []
    for i in range(len(data) - look_back):
        X.append(data[i : i + look_back, 0])
        y.append(data[i + look_back, 0])
    return np.array(X), np.array(y)

X_all, y_all = criar_janelas(dados_norm, LOOK_BACK)
X_all = X_all.reshape(X_all.shape[0], X_all.shape[1], 1)  # (amostras, timesteps, features)

# ── Divisão treino / teste ────────────────────────────────────────────────
n_train = len(X_all) - TEST_N
X_tr, X_te = X_all[:n_train], X_all[n_train:]
y_tr, y_te = y_all[:n_train], y_all[n_train:]

# ── Arquitetura LSTM ──────────────────────────────────────────────────────
lstm_mdl = Sequential([
    LSTM(64, input_shape=(LOOK_BACK, 1), return_sequences=True),
    Dropout(0.20),
    LSTM(32, return_sequences=False),
    Dropout(0.10),
    Dense(1)
], name="LSTM_AeroSeg")

lstm_mdl.compile(optimizer="adam", loss="mse")
lstm_mdl.summary()

early_stop = EarlyStopping(monitor="val_loss", patience=20,
                           restore_best_weights=True)

history = lstm_mdl.fit(
    X_tr, y_tr,
    epochs          = 200,
    batch_size      = 8,
    validation_split= 0.15,
    callbacks       = [early_stop],
    verbose         = 0
)
print(f"LSTM treinado em {len(history.history['loss'])} épocas "
      f"(early-stopping ativado).")

# ── Previsão OOS ──────────────────────────────────────────────────────────
pred_lstm_norm = lstm_mdl.predict(X_te, verbose=0)
fc_lstm_oos = scaler_lstm.inverse_transform(pred_lstm_norm).flatten()

# ── Previsão futura iterativa (12 meses) ─────────────────────────────────
janela_atual = dados_norm[-LOOK_BACK:].reshape(1, LOOK_BACK, 1)
fc_lstm_fut  = []
for _ in range(HORIZONTE):
    pred_step = lstm_mdl.predict(janela_atual, verbose=0)[0, 0]
    fc_lstm_fut.append(pred_step)
    janela_atual = np.append(janela_atual[:, 1:, :],
                             [[[pred_step]]], axis=1)
fc_lstm_fut = scaler_lstm.inverse_transform(
    np.array(fc_lstm_fut).reshape(-1, 1)).flatten()

# Figura de treinamento
fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(history.history["loss"],     label="Treino",   color="#2E75B6")
ax.plot(history.history["val_loss"], label="Validação",color="#C55A11")
ax.set_title("Curva de Aprendizado — LSTM", fontweight="bold", color="#1F4E79")
ax.set_xlabel("Época"); ax.set_ylabel("MSE Loss"); ax.legend(); ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("/home/claude/fig_lstm_treino.png", dpi=150, bbox_inches="tight")
plt.close()
print("[FIGURA] Curva de aprendizado LSTM salva.")

# =============================================================================
# BLOCO 10 — MODELO 4: XGBOOST COM FEATURES TEMPORAIS
# =============================================================================
# XGBoost é um algoritmo de gradient boosting que constrói árvores de decisão
# sequencialmente. Para séries temporais, engenheiramos features:
#   • Lag features: valores nos meses t-1, t-2, ..., t-12
#   • Rolling statistics: média e desvio dos últimos 3, 6 e 12 meses
#   • Calendar features: mês, trimestre, semestre
#   • Trend: índice sequencial
#
# Vantagens:
#   ✓ Captura não-linearidades e interações entre variáveis
#   ✓ Robusto a outliers e valores extremos
#   ✓ Feature importance interpretável
#   ✓ Rápido para treinar (paralelizável)
# =============================================================================
print("\n" + "="*65)
print("BLOCO 10 — MODELO 4: XGBoost com Features Temporais")
print("="*65)

def build_xgb_features(series: pd.Series) -> pd.DataFrame:
    """Engenharia de features temporais para XGBoost."""
    d = pd.DataFrame({"y": series})
    # Lags
    for lag in range(1, 13):
        d[f"lag_{lag}"] = d["y"].shift(lag)
    # Rolling statistics
    for w in [3, 6, 12]:
        d[f"roll_mean_{w}"] = d["y"].shift(1).rolling(w).mean()
        d[f"roll_std_{w}"]  = d["y"].shift(1).rolling(w).std()
    # Calendar
    d["mes"]       = series.index.month
    d["trimestre"] = series.index.quarter
    d["semestre"]  = (series.index.month > 6).astype(int) + 1
    d["trend"]     = range(len(series))
    # Sazonalidade trigonométrica
    d["sin12"] = np.sin(2 * np.pi * d["mes"] / 12)
    d["cos12"] = np.cos(2 * np.pi * d["mes"] / 12)
    d["sin6"]  = np.sin(2 * np.pi * d["mes"] / 6)
    d["cos6"]  = np.cos(2 * np.pi * d["mes"] / 6)
    return d.dropna()

df_xgb = build_xgb_features(ts_comp)
feature_cols = [c for c in df_xgb.columns if c != "y"]

X_xgb = df_xgb[feature_cols]
y_xgb = df_xgb["y"]

# Divisão temporal
split_idx   = len(X_xgb) - TEST_N
X_tr_xgb, X_te_xgb = X_xgb.iloc[:split_idx], X_xgb.iloc[split_idx:]
y_tr_xgb, y_te_xgb = y_xgb.iloc[:split_idx], y_xgb.iloc[split_idx:]

xgb_mdl = xgb.XGBRegressor(
    n_estimators    = 500,
    learning_rate   = 0.05,
    max_depth       = 4,
    subsample       = 0.8,
    colsample_bytree= 0.8,
    reg_alpha       = 0.1,    # regularização L1
    reg_lambda      = 1.0,    # regularização L2
    random_state    = SEED,
    verbosity       = 0
)
xgb_mdl.fit(X_tr_xgb, y_tr_xgb,
             eval_set=[(X_te_xgb, y_te_xgb)],
             verbose=False)

fc_xgb_oos = xgb_mdl.predict(X_te_xgb)

# Previsão futura iterativa
ts_ext    = ts_comp.copy()
fc_xgb_fut = []
fut_dates  = pd.date_range(ts_comp.index[-1] + pd.DateOffset(months=1),
                            periods=HORIZONTE, freq="MS")
for date in fut_dates:
    feats = build_xgb_features(ts_ext)
    last_row = feats.iloc[[-1]][feature_cols]
    # Atualiza o mês/trigonometria
    last_row = last_row.copy()
    last_row["mes"]    = date.month
    last_row["trimestre"] = (date.month - 1) // 3 + 1
    last_row["semestre"] = int(date.month > 6) + 1
    last_row["trend"]  = len(ts_ext)
    last_row["sin12"]  = np.sin(2 * np.pi * date.month / 12)
    last_row["cos12"]  = np.cos(2 * np.pi * date.month / 12)
    last_row["sin6"]   = np.sin(2 * np.pi * date.month / 6)
    last_row["cos6"]   = np.cos(2 * np.pi * date.month / 6)
    pred_val = float(xgb_mdl.predict(last_row)[0])
    fc_xgb_fut.append(pred_val)
    ts_ext[date] = pred_val
fc_xgb_fut = np.array(fc_xgb_fut)

# Feature importance
importance = pd.Series(xgb_mdl.feature_importances_, index=feature_cols).sort_values(ascending=False)
fig, ax = plt.subplots(figsize=(10, 5))
importance.head(15).plot.barh(ax=ax, color="#2E75B6", edgecolor="white")
ax.set_title("XGBoost — Feature Importance (Top 15)", fontweight="bold", color="#1F4E79")
ax.set_xlabel("Importância"); ax.invert_yaxis(); ax.grid(alpha=0.3, axis="x")
plt.tight_layout()
plt.savefig("/home/claude/fig_xgb_importance.png", dpi=150, bbox_inches="tight")
plt.close()
print("[FIGURA] Feature importance XGBoost salva.")

# =============================================================================
# BLOCO 11 — ENSEMBLE: COMBINAÇÃO PONDERADA DOS MODELOS
# =============================================================================
# O Ensemble combina as previsões dos quatro modelos usando pesos inversamente
# proporcionais ao RMSE de validação (out-of-sample). Modelos com menor erro
# recebem peso maior na previsão final.
#
# Fórmula: ŷ_ens = Σ (w_i × ŷ_i)  onde  w_i = (1/RMSE_i) / Σ (1/RMSE_j)
#
# Benefícios do Ensemble:
#   ✓ Reduz variância de modelos individuais
#   ✓ Combina pontos fortes de cada abordagem
#   ✓ Mais robusto a mudanças de regime na série
# =============================================================================
print("\n" + "="*65)
print("BLOCO 11 — ENSEMBLE (Combinação Ponderada)")
print("="*65)

y_test_vals = ts_test.values

# Alinha as previsões OOS
# SARIMA: len = TEST_N  ✓
# Prophet: foi calculado para os períodos OOS
# LSTM: os índices do X_te correspondem ao período OOS
# XGBoost: idem

# Garante mesmo tamanho
n_oos = min(len(fc_sarima_oos), len(fc_prophet_oos),
            len(fc_lstm_oos),   len(fc_xgb_oos),
            len(y_test_vals))

sarima_oos = np.array(fc_sarima_oos.values[:n_oos])
prophet_oos = np.array(fc_prophet_oos.values[:n_oos])
lstm_oos    = fc_lstm_oos[:n_oos]
xgb_oos     = fc_xgb_oos[:n_oos]
y_oos_real  = y_test_vals[:n_oos]

rmse_sar  = np.sqrt(mean_squared_error(y_oos_real, sarima_oos))
rmse_pro  = np.sqrt(mean_squared_error(y_oos_real, prophet_oos))
rmse_lst  = np.sqrt(mean_squared_error(y_oos_real, lstm_oos))
rmse_xgb_ = np.sqrt(mean_squared_error(y_oos_real, xgb_oos))

print(f"RMSE OOS  — SARIMA : {rmse_sar:.4f}")
print(f"RMSE OOS  — Prophet: {rmse_pro:.4f}")
print(f"RMSE OOS  — LSTM   : {rmse_lst:.4f}")
print(f"RMSE OOS  — XGBoost: {rmse_xgb_:.4f}")

# Pesos inversamente proporcionais ao RMSE
inv_rmse = np.array([1/rmse_sar, 1/rmse_pro, 1/rmse_lst, 1/rmse_xgb_])
pesos    = inv_rmse / inv_rmse.sum()
print(f"\nPesos Ensemble:")
print(f"  SARIMA : {pesos[0]:.4f}")
print(f"  Prophet: {pesos[1]:.4f}")
print(f"  LSTM   : {pesos[2]:.4f}")
print(f"  XGBoost: {pesos[3]:.4f}")

ens_oos = (pesos[0]*sarima_oos + pesos[1]*prophet_oos +
           pesos[2]*lstm_oos   + pesos[3]*xgb_oos)
rmse_ens = np.sqrt(mean_squared_error(y_oos_real, ens_oos))
mae_ens  = mean_absolute_error(y_oos_real, ens_oos)
mape_ens = np.mean(np.abs((y_oos_real - ens_oos) / y_oos_real)) * 100
print(f"\nRMSE Ensemble: {rmse_ens:.4f}")
print(f"MAE  Ensemble: {mae_ens:.4f}")
print(f"MAPE Ensemble: {mape_ens:.2f}%")

# Previsão futura do Ensemble
sarima_fut = fc_sarima_mean.values
prophet_fut = fc_prophet_mean.values[:HORIZONTE]
lstm_fut   = fc_lstm_fut
xgb_fut    = fc_xgb_fut

ens_fut = (pesos[0]*sarima_fut + pesos[1]*prophet_fut +
           pesos[2]*lstm_fut   + pesos[3]*xgb_fut)

# =============================================================================
# BLOCO 12 — MÉTRICAS OOS COMPARATIVAS
# =============================================================================
print("\n" + "="*65)
print("BLOCO 12 — MÉTRICAS COMPARATIVAS (Out-of-Sample)")
print("="*65)

def metricas(real, pred, nome):
    rmse = np.sqrt(mean_squared_error(real, pred))
    mae  = mean_absolute_error(real, pred)
    mape = np.mean(np.abs((real - pred) / real)) * 100
    print(f"  {nome:12s} → RMSE={rmse:.4f} | MAE={mae:.4f} | MAPE={mape:.2f}%")
    return dict(modelo=nome, rmse=round(rmse,4), mae=round(mae,4), mape=round(mape,2))

resultados = [
    metricas(y_oos_real, sarima_oos,  "SARIMA"),
    metricas(y_oos_real, prophet_oos, "Prophet"),
    metricas(y_oos_real, lstm_oos,    "LSTM"),
    metricas(y_oos_real, xgb_oos,     "XGBoost"),
    metricas(y_oos_real, ens_oos,     "Ensemble"),
]
df_metricas = pd.DataFrame(resultados)
print("\nTabela Completa:")
print(df_metricas.to_string(index=False))

# Métricas in-sample SARIMA original
fitted_sarima = mdl_sarima_full.fittedvalues
mae_sar_in  = mean_absolute_error(ts_comp, fitted_sarima)
rmse_sar_in = np.sqrt(mean_squared_error(ts_comp, fitted_sarima))
mape_sar_in = np.mean(np.abs((ts_comp.values - fitted_sarima.values) / ts_comp.values)) * 100

# =============================================================================
# BLOCO 13 — VALIDAÇÃO CRUZADA TEMPORAL (SARIMA — Expanding Window)
# =============================================================================
print("\n" + "="*65)
print("BLOCO 13 — VALIDAÇÃO CRUZADA SARIMA (Expanding Window)")
print("="*65)

ts_values = ts_comp.values
min_train = 60
erros_cv  = []
for t in range(min_train, len(ts_values)):
    try:
        treino = ts_values[:t]
        real   = ts_values[t]
        mdl_cv = SARIMAX(treino, order=sarima_order, seasonal_order=sarima_sorder,
                         enforce_stationarity=False,
                         enforce_invertibility=False).fit(disp=False)
        prev_cv = mdl_cv.forecast(steps=1)[0]
        erros_cv.append(real - prev_cv)
    except Exception:
        pass

erros_cv = np.array(erros_cv)
rmse_cv  = np.sqrt(np.mean(erros_cv**2))
mae_cv   = np.mean(np.abs(erros_cv))
ratio    = rmse_cv / rmse_sar_in

print(f"Iterações: {len(erros_cv)}")
print(f"RMSE-CV : {rmse_cv:.4f}")
print(f"MAE-CV  : {mae_cv:.4f}")
print(f"Razão CV/in-sample: {ratio:.2f}x")

# =============================================================================
# BLOCO 14 — GRÁFICOS COMPARATIVOS
# =============================================================================

# Datas futuras
datas_fut = pd.date_range(ts_comp.index[-1] + pd.DateOffset(months=1),
                          periods=HORIZONTE, freq="MS")

# ── Figura 1: comparação OOS todos os modelos ─────────────────────────────
fig, ax = plt.subplots(figsize=(14, 6))
ax.plot(ts_comp.index, ts_comp.values, color="#1F4E79", lw=1.8, label="Observado")
ax.plot(ts_test.index, sarima_oos,  color="#2E75B6", lw=1.5, ls="--", label="SARIMA")
ax.plot(ts_test.index, prophet_oos, color="#70AD47", lw=1.5, ls="--", label="Prophet")
ax.plot(ts_test.index, lstm_oos,    color="#FF7043", lw=1.5, ls="--", label="LSTM")
ax.plot(ts_test.index, xgb_oos,     color="#AB47BC", lw=1.5, ls="--", label="XGBoost")
ax.plot(ts_test.index, ens_oos,     color="#C55A11", lw=2.2, ls="-",  label="Ensemble ★")
ax.axvline(ts_train.index[-1], color="gray", ls=":", lw=1.2, label="Divisão Treino/Teste")
ax.set_title("Comparação de Modelos — Período de Teste (2023)",
             fontsize=13, fontweight="bold", color="#1F4E79")
ax.set_xlabel("Ano"); ax.set_ylabel("Nº de Ocorrências")
ax.legend(fontsize=9, loc="upper left"); ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("/home/claude/fig_comparacao_oos.png", dpi=150, bbox_inches="tight")
plt.close()
print("\n[FIGURA] Comparação OOS salva.")

# ── Figura 2: previsão 2024 todos os modelos ─────────────────────────────
fig, ax = plt.subplots(figsize=(14, 6))
ax.plot(ts_comp.index, ts_comp.values, color="#1F4E79", lw=1.8, label="Observado")
ax.plot(datas_fut, sarima_fut,  color="#2E75B6", lw=1.5, ls="--", label="SARIMA")
ax.plot(datas_fut, prophet_fut, color="#70AD47", lw=1.5, ls="--", label="Prophet")
ax.plot(datas_fut, lstm_fut,    color="#FF7043", lw=1.5, ls="--", label="LSTM")
ax.plot(datas_fut, xgb_fut,     color="#AB47BC", lw=1.5, ls="--", label="XGBoost")
ax.plot(datas_fut, ens_fut,     color="#C55A11", lw=2.5, ls="-",  label="Ensemble ★")
ax.fill_between(fc_sarima_ci.index,
                fc_sarima_ci.iloc[:,0], fc_sarima_ci.iloc[:,1],
                alpha=0.12, color="#C55A11", label="IC 95% (SARIMA)")
ax.axvline(ts_comp.index[-1], color="gray", ls=":", lw=1.2)
ax.set_title("Previsão 2024 — Todos os Modelos de IA",
             fontsize=13, fontweight="bold", color="#1F4E79")
ax.set_xlabel("Ano"); ax.set_ylabel("Nº de Ocorrências")
ax.legend(fontsize=9); ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("/home/claude/fig_previsao_2024.png", dpi=150, bbox_inches="tight")
plt.close()
print("[FIGURA] Previsão 2024 salva.")

# ── Figura 3: painel 4 modelos + ensemble ────────────────────────────────
fig = plt.figure(figsize=(16, 10))
fig.suptitle("Painel de Previsões — SARIMA + IA + Ensemble",
             fontsize=14, fontweight="bold", color="#1F4E79")
gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.4, wspace=0.35)

modelos_plot = [
    ("SARIMA",   sarima_fut,  "#2E75B6"),
    ("Prophet",  prophet_fut, "#70AD47"),
    ("LSTM",     lstm_fut,    "#FF7043"),
    ("XGBoost",  xgb_fut,     "#AB47BC"),
    ("Ensemble", ens_fut,     "#C55A11"),
]
posicoes = [(0,0),(0,1),(0,2),(1,0),(1,1)]
for (r,c), (titulo, previsao_fut, cor) in zip(posicoes, modelos_plot):
    ax = fig.add_subplot(gs[r, c])
    ax.plot(ts_comp.index[-36:], ts_comp.values[-36:], color="#1F4E79", lw=1.4)
    ax.plot(datas_fut, previsao_fut, color=cor, lw=2, ls="--")
    ax.set_title(titulo, fontweight="bold", color="#1F4E79")
    ax.set_xlabel("Ano"); ax.grid(alpha=0.3)

# Gráfico de barras de RMSE no último painel
ax_bar = fig.add_subplot(gs[1, 2])
modelos_nomes = [r["modelo"] for r in resultados]
rmse_vals     = [r["rmse"]   for r in resultados]
cores_bar     = ["#2E75B6","#70AD47","#FF7043","#AB47BC","#C55A11"]
bars = ax_bar.bar(modelos_nomes, rmse_vals, color=cores_bar, edgecolor="white")
ax_bar.set_title("RMSE OOS por Modelo", fontweight="bold", color="#1F4E79")
ax_bar.set_ylabel("RMSE"); ax_bar.grid(alpha=0.3, axis="y")
for bar, val in zip(bars, rmse_vals):
    ax_bar.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.05,
                f"{val:.2f}", ha="center", fontsize=9)

plt.savefig("/home/claude/fig_painel_ia.png", dpi=150, bbox_inches="tight")
plt.close()
print("[FIGURA] Painel IA salvo.")

# ── Figura 4: comparação previsão SARIMA original e aprimorado ───────────
# Recupera previsão SARIMA(2,1,3)(0,0,0) original
orig_order  = (2,1,3)
orig_sorder = (0,0,0,12)
mdl_orig = SARIMAX(ts_comp, order=orig_order, seasonal_order=orig_sorder,
                   enforce_stationarity=False, enforce_invertibility=False).fit(disp=False)
fc_orig = mdl_orig.get_forecast(steps=HORIZONTE)

fig, ax = plt.subplots(figsize=(13, 6))
ax.plot(ts_comp.index, ts_comp.values, color="#1F4E79", lw=1.8, label="Observado")
ax.plot(datas_fut, fc_orig.predicted_mean.values, color="#999999",
        lw=1.5, ls=":", label=f"SARIMA{orig_order}×{orig_sorder} (original)")
ax.plot(datas_fut, sarima_fut, color="#2E75B6",
        lw=1.8, ls="--", label=f"SARIMA{sarima_order}×{sarima_sorder} (aprimorado)")
ax.plot(datas_fut, ens_fut, color="#C55A11", lw=2.5, label="Ensemble IA ★")
ax.fill_between(fc_sarima_ci.index,
                fc_sarima_ci.iloc[:,0], fc_sarima_ci.iloc[:,1],
                alpha=0.15, color="#C55A11")
ax.set_title("Evolução: SARIMA Original → SARIMA Aprimorado → Ensemble IA",
             fontsize=12, fontweight="bold", color="#1F4E79")
ax.set_xlabel("Ano"); ax.set_ylabel("Nº de Ocorrências")
ax.legend(fontsize=9); ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("/home/claude/fig_evolucao_modelos.png", dpi=150, bbox_inches="tight")
plt.close()
print("[FIGURA] Evolução dos modelos salva.")

# =============================================================================
# BLOCO 15 — TABELA DE PREVISÕES CONSOLIDADA
# =============================================================================
df_prev_final = pd.DataFrame({
    "Mês":           [d.strftime("%Y-%m") for d in datas_fut],
    "SARIMA":        np.round(sarima_fut,  2),
    "Prophet":       np.round(prophet_fut, 2),
    "LSTM":          np.round(lstm_fut,    2),
    "XGBoost":       np.round(xgb_fut,     2),
    "Ensemble":      np.round(ens_fut,     2),
    "IC 95% Inf.":   np.round(fc_sarima_ci.iloc[:,0].values, 2),
    "IC 95% Sup.":   np.round(fc_sarima_ci.iloc[:,1].values, 2),
})
print("\n" + "="*65)
print("BLOCO 15 — PREVISÕES CONSOLIDADAS (2024)")
print("="*65)
print(df_prev_final.to_string(index=False))

# =============================================================================
# BLOCO 16 — EXPORTAÇÃO
# =============================================================================
df_prev_final.to_csv("/home/claude/previsoes_ia.csv", index=False, encoding="utf-8")
df_metricas.to_csv("/home/claude/metricas_ia.csv",   index=False, encoding="utf-8")

metricas_json = {
    "sarima_ordem":   str(sarima_order),
    "sarima_s_ordem": str(sarima_sorder),
    "sarima_aic":     round(mdl_sarima.aic, 4),
    "sarima_bic":     round(mdl_sarima.bic, 4),
    "mae_in_sample":  round(mae_sar_in, 4),
    "rmse_in_sample": round(rmse_sar_in, 4),
    "mape_in_sample": round(mape_sar_in, 4),
    "rmse_cv":        round(rmse_cv, 4),
    "mae_cv":         round(mae_cv, 4),
    "ratio_cv":       round(ratio, 2),
    "adf_stat":       round(adf_stat, 4),
    "adf_p":          round(adf_p, 4),
    "d_sug":          d_sug,
    "lb_p_lag12":     round(float(lb["lb_pvalue"].iloc[0]), 4),
    "lb_p_lag24":     round(float(lb["lb_pvalue"].iloc[1]), 4),
    "jb_stat":        round(jb_stat, 4),
    "jb_p":           round(jb_p, 4),
    "pesos_ensemble": {
        "sarima":  round(float(pesos[0]), 4),
        "prophet": round(float(pesos[1]), 4),
        "lstm":    round(float(pesos[2]), 4),
        "xgboost": round(float(pesos[3]), 4),
    },
    "metricas_oos": resultados,
    "look_back_lstm": LOOK_BACK,
}

with open("/home/claude/metricas_ia.json", "w") as f:
    json.dump(metricas_json, f, indent=2, ensure_ascii=False)

print("\n[CSV]  Previsões exportadas para previsoes_ia.csv")
print("[CSV]  Métricas exportadas para metricas_ia.csv")
print("[JSON] Métricas exportadas para metricas_ia.json")
print("\n===== ANÁLISE IA CONCLUÍDA COM SUCESSO =====")
print(f"Modelo vencedor OOS: {df_metricas.loc[df_metricas['rmse'].idxmin(), 'modelo']}")
print(f"RMSE Ensemble: {rmse_ens:.4f} vs SARIMA: {rmse_sar:.4f}")
