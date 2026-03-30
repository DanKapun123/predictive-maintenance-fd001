"""
NASA CMAPSS FD001 — RUL Prediction z XGBoost (finalna verzija)
=============================================
Struktura mape:
    rul_xgboost_fd001/
    ├── data/
    │   ├── train_FD001.txt
    │   ├── test_FD001.txt
    │   └── RUL_FD001.txt
    └── rul_xgboost_fd001.py

Instalacija:
    pip install pandas numpy scikit-learn xgboost matplotlib shap joblib

Zagon:
    python rul_xgboost_fd001.py
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
import xgboost as xgb
import shap
import joblib
import warnings
warnings.filterwarnings("ignore")

# ===========================================================================
# 1. NALAGANJE PODATKOV
# ===========================================================================

COLS = (
    ["engine_id", "cycle"] +
    [f"op{i}" for i in range(1, 4)] +
    [f"s{i}" for i in range(1, 22)]
)


def load_data(path):
    return pd.read_csv(path, sep=r"\s+", header=None, names=COLS)


train_df = load_data("data/train_FD001.txt")
test_df = load_data("data/test_FD001.txt")
rul_df = pd.read_csv("data/RUL_FD001.txt", header=None, names=["true_rul"])

print(f"Train: {train_df.shape} | Test: {test_df.shape}")
print(f"Motorjev v trainu: {train_df['engine_id'].nunique()}")
print(f"Motorjev v testu:  {test_df['engine_id'].nunique()}")

# ===========================================================================
# 2. IZRACUN RUL
# ===========================================================================

max_cycles = train_df.groupby(
    "engine_id")["cycle"].max().reset_index(name="max_cycle")
train_df = train_df.merge(max_cycles, on="engine_id")
train_df["RUL"] = train_df["max_cycle"] - train_df["cycle"]
train_df.drop(columns=["max_cycle"], inplace=True)

test_df["RUL"] = 0
for i, eng in enumerate(test_df["engine_id"].unique()):
    mask = test_df["engine_id"] == eng
    max_c = test_df.loc[mask, "cycle"].max()
    rul_end = rul_df.iloc[i]["true_rul"]
    test_df.loc[mask, "RUL"] = (max_c - test_df.loc[mask, "cycle"]) + rul_end

CLIP_RUL = 125
train_df["RUL"] = train_df["RUL"].clip(upper=CLIP_RUL)
test_df["RUL"] = test_df["RUL"].clip(upper=CLIP_RUL)

print(f"\nRUL distribucija (train):")
print(train_df["RUL"].describe().round(1))

# ===========================================================================
# 3. FEATURE ENGINEERING
# ===========================================================================

DROP_SENSORS = ["s1", "s5", "s6", "s10", "s16", "s18", "s19"]
DROP_OPS = ["op3"]

FEATURE_COLS = [c for c in COLS[2:] if c not in DROP_SENSORS + DROP_OPS]
print(f"\nFeaturi po dropanju konstant ({len(FEATURE_COLS)}): {FEATURE_COLS}")

# Smoothing
for col in FEATURE_COLS:
    train_df[col] = train_df.groupby("engine_id")[col].transform(
        lambda x: x.rolling(3, min_periods=1).mean()
    )
    test_df[col] = test_df.groupby("engine_id")[col].transform(
        lambda x: x.rolling(3, min_periods=1).mean()
    )

# Rolling mean in std


def add_rolling_features(df, windows=[5, 10, 20]):
    new_cols = []
    for window in windows:
        for col in FEATURE_COLS:
            df[f"{col}_rmean_{window}"] = df.groupby("engine_id")[col].transform(
                lambda x: x.rolling(window, min_periods=1).mean()
            )
            df[f"{col}_rstd_{window}"] = df.groupby("engine_id")[col].transform(
                lambda x: x.rolling(window, min_periods=1).std().fillna(0)
            )
            new_cols.extend([f"{col}_rmean_{window}", f"{col}_rstd_{window}"])
    return df, new_cols


train_df, roll_cols = add_rolling_features(train_df)
test_df, _ = add_rolling_features(test_df)

# Lagi
lag_cols = []
for lag in [1, 3]:
    for col in FEATURE_COLS:
        train_df[f"{col}_lag_{lag}"] = train_df.groupby(
            "engine_id")[col].shift(lag).fillna(0)
        test_df[f"{col}_lag_{lag}"] = test_df.groupby(
            "engine_id")[col].shift(lag).fillna(0)
        lag_cols.append(f"{col}_lag_{lag}")

# Temperaturna razlika
if "s4" in FEATURE_COLS and "s11" in FEATURE_COLS:
    train_df["temp_diff_egt"] = train_df["s11"] - train_df["s4"]
    test_df["temp_diff_egt"] = test_df["s11"] - test_df["s4"]
    lag_cols.append("temp_diff_egt")

# Kumulativna sprememba
cum_cols = []
for col in ["s2", "s4", "s15"]:
    train_df[f"{col}_cum_change"] = train_df.groupby("engine_id")[col].transform(
        lambda x: x - x.iloc[0]
    )
    test_df[f"{col}_cum_change"] = test_df.groupby("engine_id")[col].transform(
        lambda x: x - x.iloc[0]
    )
    cum_cols.append(f"{col}_cum_change")

# Normaliziran cycle
train_df["cycle_norm"] = train_df.groupby("engine_id")["cycle"].transform(
    lambda x: x / x.max()
)
test_df["cycle_norm"] = test_df.groupby("engine_id")["cycle"].transform(
    lambda x: x / x.max() if x.max() > 0 else x
)

# Exp cycle
train_df["exp_cycle"] = np.exp(train_df["cycle_norm"] * 5)
test_df["exp_cycle"] = np.exp(test_df["cycle_norm"] * 5)

ALL_FEATURES = FEATURE_COLS + roll_cols + lag_cols + cum_cols
print(f"\nSkupaj featurov za model: {len(ALL_FEATURES)}")

# ===========================================================================
# 4. NORMALIZACIJA
# ===========================================================================

scaler = MinMaxScaler()
train_df[ALL_FEATURES] = scaler.fit_transform(train_df[ALL_FEATURES])
test_df[ALL_FEATURES] = scaler.transform(test_df[ALL_FEATURES])

# ===========================================================================
# 5. TRAIN/VAL SPLIT
# ===========================================================================

engine_ids = train_df["engine_id"].unique()
n_val = int(len(engine_ids) * 0.2)
val_engines = engine_ids[-n_val:]

X_train = train_df[~train_df["engine_id"].isin(val_engines)][ALL_FEATURES]
y_train = train_df[~train_df["engine_id"].isin(val_engines)]["RUL"]

X_val = train_df[train_df["engine_id"].isin(val_engines)][ALL_FEATURES]
y_val = train_df[train_df["engine_id"].isin(val_engines)]["RUL"]

print(f"\nTrain samples: {len(X_train)} | Val samples: {len(X_val)}")

# ===========================================================================
# 6. XGBOOST MODEL
# ===========================================================================

model = xgb.XGBRegressor(
    n_estimators=500,
    learning_rate=0.03,
    max_depth=5,
    subsample=0.8,
    colsample_bytree=0.8,
    min_child_weight=5,
    reg_alpha=0.1,
    reg_lambda=1.0,
    random_state=42,
    n_jobs=-1,
    eval_metric="rmse",
    early_stopping_rounds=30
)

print("\nTreniram model...")
model.fit(
    X_train, y_train,
    eval_set=[(X_val, y_val)],
    verbose=50
)

# ===========================================================================
# 7. EVALUACIJA
# ===========================================================================

y_val_pred = np.clip(model.predict(X_val), 0, CLIP_RUL)
rmse_val = np.sqrt(mean_squared_error(y_val, y_val_pred))
mae_val = mean_absolute_error(y_val, y_val_pred)
corr_val = np.corrcoef(y_val, y_val_pred)[0, 1]

test_last = test_df.groupby("engine_id").last().reset_index()
X_test = test_last[ALL_FEATURES]
y_test_pred = np.clip(model.predict(X_test), 0, CLIP_RUL)
y_test_true = rul_df["true_rul"].values[:len(y_test_pred)]
y_test_clip = np.clip(y_test_true, 0, CLIP_RUL)

rmse_test = np.sqrt(mean_squared_error(y_test_clip, y_test_pred))
mae_test = mean_absolute_error(y_test_clip, y_test_pred)
corr_test = np.corrcoef(y_test_clip, y_test_pred)[0, 1]

print(f"\n{'='*45}")
print(
    f"  VALIDACIJA  ->  RMSE: {rmse_val:.2f} | MAE: {mae_val:.2f} | R: {corr_val:.3f}")
print(
    f"  TEST SET    ->  RMSE: {rmse_test:.2f} | MAE: {mae_test:.2f} | R: {corr_test:.3f}")
print(f"{'='*45}")


def nasa_score(y_true, y_pred):
    diff = y_pred - y_true
    return np.sum(np.where(diff < 0, np.exp(-diff/13)-1, np.exp(diff/10)-1))


score = nasa_score(y_test_true, y_test_pred)
print(f"  NASA Score  ->  {score:.1f}  (nizje = boljse)")
print(f"{'='*45}\n")

# ===========================================================================
# 8. VIZUALIZACIJE
# ===========================================================================

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle("CMAPSS FD001 — XGBoost RUL Prediction",
             fontsize=14, fontweight="bold")

ax = axes[0, 0]
ax.scatter(y_test_clip, y_test_pred, alpha=0.6, color="#2196F3", s=40)
lim = max(y_test_clip.max(), y_test_pred.max()) + 5
ax.plot([0, lim], [0, lim], "r--", lw=1.5, label="Idealno")
ax.set_xlabel("Pravi RUL [cikli]")
ax.set_ylabel("Napovedani RUL [cikli]")
ax.set_title(
    f"Napovedi vs Pravi RUL\nRMSE={rmse_test:.1f} | MAE={mae_test:.1f} | R={corr_test:.3f}")
ax.legend()
ax.grid(alpha=0.3)

ax = axes[0, 1]
feat_imp = pd.Series(model.feature_importances_,
                     index=ALL_FEATURES).nlargest(20)
feat_imp.plot(kind="barh", ax=ax, color="#4CAF50")
ax.set_title("Top 20 Feature Importance")
ax.set_xlabel("Importance Score")
ax.invert_yaxis()
ax.grid(alpha=0.3, axis="x")

ax = axes[1, 0]
train_orig = load_data("data/train_FD001.txt")
max_c = train_orig[train_orig["engine_id"] == 1]["cycle"].max()
m1 = train_orig[train_orig["engine_id"] == 1].copy()
m1["RUL"] = (max_c - m1["cycle"]).clip(upper=CLIP_RUL)
ax.plot(m1["cycle"], m1["RUL"], color="#2196F3", lw=2, label="Pravi RUL")
ax.axhline(y=30, color="orange", linestyle="--",
           lw=1.5, label="Opozorilo (RUL=30)")
ax.axhline(y=10, color="red",    linestyle="--",
           lw=1.5, label="Kriticno (RUL=10)")
ax.set_xlabel("Cikel")
ax.set_ylabel("RUL [cikli]")
ax.set_title("Degradacijska krivulja — Motor #1")
ax.legend()
ax.grid(alpha=0.3)

ax = axes[1, 1]
errors = y_test_pred - y_test_clip
ax.hist(errors, bins=20, color="#9C27B0", alpha=0.7, edgecolor="white")
ax.axvline(x=0,             color="red",    lw=2,   label="Brez napake")
ax.axvline(x=errors.mean(), color="orange", lw=1.5, linestyle="--",
           label=f"Povprecna napaka: {errors.mean():.1f}")
ax.set_xlabel("Napaka (napovedano - pravo)")
ax.set_ylabel("Frekvenca")
ax.set_title("Porazdelitev napak")
ax.legend()
ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig("rul_results.png", dpi=150, bbox_inches="tight")
plt.show()
print("Graf shranjen: rul_results.png")

# ===========================================================================
# 9. SHAP
# ===========================================================================

print("\nRacunam SHAP vrednosti...")
explainer = shap.Explainer(model)
shap_values = explainer(X_test)
shap.summary_plot(shap_values, X_test, show=False)
plt.tight_layout()
plt.savefig("shap_summary.png", dpi=150, bbox_inches="tight")
plt.close()
print("SHAP summary shranjen: shap_summary.png")

# ===========================================================================
# 10. SHRANJEVANJE
# ===========================================================================

joblib.dump(model,  "xgb_rul_fd001.pkl")
joblib.dump(scaler, "scaler_fd001.pkl")

test_preds_df = pd.DataFrame({
    "engine_id": test_last["engine_id"],
    "pred_rul":  y_test_pred,
    "true_rul":  y_test_true,
    "error":     y_test_pred - y_test_true
})

sensor_cols = ["s2", "s4", "s11", "s15"]
test_orig = load_data("data/test_FD001.txt")
test_last_orig = test_orig.groupby("engine_id").last().reset_index()
for col in sensor_cols:
    test_preds_df[col] = test_last_orig[col].values

test_preds_df.to_csv("test_preds.csv", index=False)

print(f"\n{'='*45}")
print(f"  KONČNI REZULTAT:")
print(f"  TEST RMSE : {rmse_test:.2f}")
print(f"  TEST MAE  : {mae_test:.2f}")
print(f"  TEST R    : {corr_test:.3f}")
print(f"{'='*45}")
print("\nShranjeno:")
print("  xgb_rul_fd001.pkl   — XGBoost model")
print("  scaler_fd001.pkl    — scaler")
print("  test_preds.csv      — napovedi")
print("  rul_results.png     — grafi")
print("  shap_summary.png    — SHAP razlaga")
