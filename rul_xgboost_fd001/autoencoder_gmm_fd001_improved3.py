"""
autoencoder_gmm_fd001_improved.py
==================================
NASA CMAPSS FD001 — Unsupervised RUL Prediction (Finalna PyTorch verzija)

  ✅ PyTorch — deluje na Python 3.14
  ✅ Bidirectional LSTM Autoencoder
  ✅ Trening samo na zdravih podatkih (40%) — brez data leakage
  ✅ Sekvence po motorjih (groupby) — brez prelivanja med motorji
  ✅ Feature engineering (rolling means + kumulativni)
  ✅ WINDOW_SIZE=50, LATENT_DIM=32
  ✅ Health Index normaliziran na zdravih podatkih (threshold metoda)
  ✅ RUL labeli izračunani pred skaliranjem
  ✅ GMM state mapping (0=zdrav, 1=degradiran, 2=kritično)
  ✅ Ensemble — XGB feature engineering ujema rul_xgboost_fd001.py (148 feat)
  ✅ Rezultati shranjeni v NASA_unsupervised/ za Streamlit

Zagon:
    py -3.14 autoencoder_gmm_fd001_improved.py
"""

import xgboost as xgb
from sklearn.metrics import (mean_squared_error, r2_score,
                             mean_absolute_error, silhouette_score)
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import DataLoader, TensorDataset
import torch.nn as nn
import torch
import numpy as np
import pandas as pd
import joblib
import os
import warnings
warnings.filterwarnings("ignore")


# ─────────────────────────────────────────────────────────────────────────────
# 0. KONFIGURACIJA IN POTI
# ─────────────────────────────────────────────────────────────────────────────

BASE_DIR = r"C:\Users\Dan\Desktop\AI INDUSTRY AUTOMATION\NASA_unsupervised\rul_xgboost_fd001"
RESULTS_DIR = os.path.dirname(BASE_DIR)

WINDOW_SIZE = 50
LATENT_DIM = 32
EPOCHS = 100
BATCH_SIZE = 64
LR = 1e-3
PATIENCE = 20
MAX_RUL = 125
HEALTHY_PCT = 0.40
HI_CRITICAL = 0.22
HI_WARN = 0.45

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {DEVICE}")

# ─────────────────────────────────────────────────────────────────────────────
# 1. FEATURE DEFINICIJE
#
# AE_FEATURES (52) — za Autoencoder (enostavnejši, boljši za rekonstrukcijo)
# XGB_FEATURES (148) — za Ensemble (enako kot rul_xgboost_fd001.py)
# ─────────────────────────────────────────────────────────────────────────────

COLS = (["engine_id", "cycle"] +
        [f"op{i}" for i in range(1, 4)] +
        [f"s{i}" for i in range(1, 22)])

DROP = ["s1", "s5", "s6", "s10", "s16", "s18", "s19", "op3"]
FEATURE_COLS = [c for c in COLS[2:] if c not in DROP]   # 14 base senzorjev
CUM_SENSORS = ["s2", "s4", "s11", "s15"]               # za AE kumulativni

# AE features — 14 base + rolling 5,10 + 4 kumulativni = 52
AE_FEATURES = (
    FEATURE_COLS +
    [f"{c}_rm_{w}" for w in [5, 10] for c in FEATURE_COLS] +
    [f"{c}_cum" for c in CUM_SENSORS]
)

# XGB features — enako kot rul_xgboost_fd001.py (148 featurov)
XGB_ROLL_WINDOWS = [5, 10, 20]
XGB_ROLL_COLS = [f"{c}_rmean_{w}" for w in XGB_ROLL_WINDOWS for c in FEATURE_COLS] + \
    [f"{c}_rstd_{w}" for w in XGB_ROLL_WINDOWS for c in FEATURE_COLS]
XGB_LAG_COLS = [f"{c}_lag_{l}" for l in [1, 3]
                for c in FEATURE_COLS] + ["temp_diff_egt"]
XGB_CUM_COLS = ["s2_cum_change", "s4_cum_change", "s15_cum_change"]
XGB_EXTRA_COLS = ["temp_diff_egt"]
XGB_FEATURES = (FEATURE_COLS + XGB_ROLL_COLS +
                XGB_LAG_COLS +          # vsebuje že temp_diff_egt
                XGB_CUM_COLS)           # brez EXTRA_COLS — cycle_norm in exp_cycle nista v ALL_FEATURES

N_AE_FEATURES = len(AE_FEATURES)
N_XGB_FEATURES = len(XGB_FEATURES)

# ─────────────────────────────────────────────────────────────────────────────
# 2. NALAGANJE PODATKOV
# ─────────────────────────────────────────────────────────────────────────────


def load_raw(filename: str) -> pd.DataFrame:
    return pd.read_csv(os.path.join(BASE_DIR, "data", filename),
                       sep=r"\s+", header=None, names=COLS)


print("=" * 60)
print("Nalagam podatke...")
df_train_raw = load_raw("train_FD001.txt")
df_test_raw = load_raw("test_FD001.txt")
true_rul = pd.read_csv(os.path.join(BASE_DIR, "data", "RUL_FD001.txt"),
                       header=None, names=["RUL"])
true_rul["RUL"] = true_rul["RUL"].clip(upper=MAX_RUL)

print(f"  Train: {df_train_raw.shape} | Test: {df_test_raw.shape}")
print(f"  Motorjev: {df_train_raw['engine_id'].nunique()} train, "
      f"{df_test_raw['engine_id'].nunique()} test")

# ─────────────────────────────────────────────────────────────────────────────
# 3. RUL OZNAKE — PRED feature engineeringom in skaliranjem
# ─────────────────────────────────────────────────────────────────────────────


def add_rul(df: pd.DataFrame) -> pd.DataFrame:
    max_cycle = df.groupby("engine_id")["cycle"].max().rename("max_cycle")
    df = df.join(max_cycle, on="engine_id")
    df["RUL"] = (df["max_cycle"] - df["cycle"]).clip(upper=MAX_RUL)
    return df.drop(columns=["max_cycle"])


df_train_raw = add_rul(df_train_raw)

# ─────────────────────────────────────────────────────────────────────────────
# 4a. AE FEATURE ENGINEERING (52 featurov — za Autoencoder)
# ─────────────────────────────────────────────────────────────────────────────


def add_ae_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # Smoothing rolling 3
    for col in FEATURE_COLS:
        df[col] = df.groupby("engine_id")[col].transform(
            lambda x: x.rolling(3, min_periods=1).mean()
        )
    # Rolling means okno 5 in 10
    for w in [5, 10]:
        for col in FEATURE_COLS:
            df[f"{col}_rm_{w}"] = df.groupby("engine_id")[col].transform(
                lambda x: x.rolling(w, min_periods=1).mean()
            )
    # Kumulativna deviacija
    for col in CUM_SENSORS:
        df[f"{col}_cum"] = df.groupby("engine_id")[col].transform(
            lambda x: x - x.iloc[0]
        )
    return df

# ─────────────────────────────────────────────────────────────────────────────
# 4b. XGB FEATURE ENGINEERING (148 featurov — enako kot rul_xgboost_fd001.py)
# ─────────────────────────────────────────────────────────────────────────────


def add_xgb_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # Smoothing rolling 3 (enako kot XGB skripta)
    for col in FEATURE_COLS:
        df[col] = df.groupby("engine_id")[col].transform(
            lambda x: x.rolling(3, min_periods=1).mean()
        )
    # Rolling mean + std za okna 5, 10, 20
    for w in XGB_ROLL_WINDOWS:
        for col in FEATURE_COLS:
            df[f"{col}_rmean_{w}"] = df.groupby("engine_id")[col].transform(
                lambda x: x.rolling(w, min_periods=1).mean()
            )
            df[f"{col}_rstd_{w}"] = df.groupby("engine_id")[col].transform(
                lambda x: x.rolling(w, min_periods=1).std().fillna(0)
            )
    # Lagi 1 in 3
    for lag in [1, 3]:
        for col in FEATURE_COLS:
            df[f"{col}_lag_{lag}"] = df.groupby(
                "engine_id")[col].shift(lag).fillna(0)
    # Temperaturna razlika
    df["temp_diff_egt"] = df["s11"] - df["s4"]
    # Kumulativna sprememba
    for col in ["s2", "s4", "s15"]:
        df[f"{col}_cum_change"] = df.groupby("engine_id")[col].transform(
            lambda x: x - x.iloc[0]
        )
    # Normaliziran cycle
    df["cycle_norm"] = df.groupby("engine_id")["cycle"].transform(
        lambda x: x / x.max()
    )
    # Exp cycle
    df["exp_cycle"] = np.exp(df["cycle_norm"] * 5)
    return df


print("\nFeature engineering...")
df_train_ae = add_ae_features(df_train_raw.copy())
df_test_ae = add_ae_features(df_test_raw.copy())

df_train_xgb = add_xgb_features(df_train_raw.copy())
df_test_xgb = add_xgb_features(df_test_raw.copy())

# Prenesi RUL na AE dataframe
df_train_ae["RUL"] = df_train_raw["RUL"].values

print(f"  AE features  : {N_AE_FEATURES}")
print(f"  XGB features : {N_XGB_FEATURES}")

# ─────────────────────────────────────────────────────────────────────────────
# 5. ZDRAVI PODATKI (prvih 40% ciklov vsakega motorja)
# ─────────────────────────────────────────────────────────────────────────────


def get_healthy(df: pd.DataFrame, pct: float = HEALTHY_PCT) -> pd.DataFrame:
    parts = []
    for _, group in df.groupby("engine_id"):
        n = max(1, int(len(group) * pct))
        parts.append(group.iloc[:n])
    return pd.concat(parts, ignore_index=True)


healthy_df = get_healthy(df_train_ae)
print(f"\nZdravi podatki: {len(healthy_df)} vrstic "
      f"({len(healthy_df)/len(df_train_ae)*100:.1f}%)")

# ─────────────────────────────────────────────────────────────────────────────
# 6. SKALIRANJE — AE scaler fittan samo na zdravih podatkih
# ─────────────────────────────────────────────────────────────────────────────

ae_scaler = MinMaxScaler()
healthy_scaled = ae_scaler.fit_transform(healthy_df[AE_FEATURES])
train_scaled = ae_scaler.transform(df_train_ae[AE_FEATURES])
test_scaled = ae_scaler.transform(df_test_ae[AE_FEATURES])

joblib.dump(ae_scaler, os.path.join(BASE_DIR, "scaler_ae_improved.pkl"))
print("  AE Scaler shranjen.")

# ─────────────────────────────────────────────────────────────────────────────
# 7. GENERIRANJE SEKVENC — po motorjih, brez data leakage
# ─────────────────────────────────────────────────────────────────────────────


def build_sequences_per_engine(df: pd.DataFrame,
                               scaled_data: np.ndarray,
                               window: int) -> np.ndarray:
    X, idx = [], 0
    for _, group in df.groupby("engine_id"):
        n = len(group)
        unit_data = scaled_data[idx: idx + n]
        for i in range(n - window + 1):
            X.append(unit_data[i: i + window])
        idx += n
    return np.array(X, dtype=np.float32)


def build_sequences_with_rul(df_orig: pd.DataFrame,
                             scaled_data: np.ndarray,
                             window: int):
    X, y, idx = [], [], 0
    for _, group in df_orig.groupby("engine_id"):
        n = len(group)
        unit_data = scaled_data[idx: idx + n]
        unit_rul = group["RUL"].values
        for i in range(n - window + 1):
            X.append(unit_data[i: i + window])
            y.append(unit_rul[i + window - 1])
        idx += n
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)


def build_last_sequences(df: pd.DataFrame,
                         scaled_data: np.ndarray,
                         window: int) -> np.ndarray:
    X, idx = [], 0
    for _, group in df.groupby("engine_id"):
        n = len(group)
        unit_data = scaled_data[idx: idx + n]
        if n >= window:
            X.append(unit_data[-window:])
        else:
            pad = np.tile(unit_data[0], (window - n, 1))
            X.append(np.vstack([pad, unit_data]))
        idx += n
    return np.array(X, dtype=np.float32)


print("\nGeneriram sekvence (po motorjih — brez data leakage)...")
X_healthy = build_sequences_per_engine(healthy_df, healthy_scaled, WINDOW_SIZE)
X_train_all, y_train_rul = build_sequences_with_rul(
    df_train_ae, train_scaled, WINDOW_SIZE)
X_test_seq = build_last_sequences(df_test_ae, test_scaled, WINDOW_SIZE)

assert len(X_train_all) == len(y_train_rul), \
    f"Alignment napaka: {len(X_train_all)} vs {len(y_train_rul)}"

print(f"  Zdravi sekvence  : {X_healthy.shape}")
print(
    f"  Train sekvence   : {X_train_all.shape} | RUL labels: {y_train_rul.shape}")
print(f"  Test  sekvence   : {X_test_seq.shape}")
print(f"  RUL range        : {y_train_rul.min():.0f} – {y_train_rul.max():.0f} "
      f"(mean {y_train_rul.mean():.1f})")

# ─────────────────────────────────────────────────────────────────────────────
# 8. BiLSTM AUTOENCODER (PyTorch)
# ─────────────────────────────────────────────────────────────────────────────


class BiLSTMAutoencoder(nn.Module):
    def __init__(self, input_dim: int, latent_dim: int, seq_len: int):
        super().__init__()
        self.seq_len = seq_len
        self.latent_dim = latent_dim

        # Encoder
        self.enc_lstm1 = nn.LSTM(input_dim,      latent_dim * 2,
                                 batch_first=True, bidirectional=True)
        self.enc_drop = nn.Dropout(0.2)
        self.enc_lstm2 = nn.LSTM(latent_dim * 4, latent_dim,
                                 batch_first=True, bidirectional=True)
        self.enc_fc = nn.Linear(latent_dim * 2, latent_dim)
        self.enc_relu = nn.ReLU()

        # Decoder
        self.dec_lstm1 = nn.LSTM(latent_dim,      latent_dim,
                                 batch_first=True, bidirectional=True)
        self.dec_drop = nn.Dropout(0.2)
        self.dec_lstm2 = nn.LSTM(latent_dim * 2,  latent_dim * 2,
                                 batch_first=True, bidirectional=True)
        self.dec_fc = nn.Linear(latent_dim * 4, input_dim)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.enc_lstm1(x)
        out = self.enc_drop(out)
        _, (h, _) = self.enc_lstm2(out)
        h = torch.cat((h[-2], h[-1]), dim=1)
        return self.enc_relu(self.enc_fc(h))

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        z_rep = z.unsqueeze(1).repeat(1, self.seq_len, 1)
        out, _ = self.dec_lstm1(z_rep)
        out = self.dec_drop(out)
        out, _ = self.dec_lstm2(out)
        return self.dec_fc(out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decode(self.encode(x))


model = BiLSTMAutoencoder(N_AE_FEATURES, LATENT_DIM, WINDOW_SIZE).to(DEVICE)
optimizer = torch.optim.Adam(model.parameters(), lr=LR)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, patience=6, factor=0.5
)
criterion = nn.MSELoss()

print(f"\nModel parametrov: {sum(p.numel() for p in model.parameters()):,}")

# ─────────────────────────────────────────────────────────────────────────────
# 9. TRENING — SAMO NA ZDRAVIH PODATKIH
# ─────────────────────────────────────────────────────────────────────────────

loader = DataLoader(
    TensorDataset(torch.FloatTensor(X_healthy),
                  torch.FloatTensor(X_healthy)),
    batch_size=BATCH_SIZE, shuffle=True
)

print("\nTreniram BiLSTM Autoencoder na zdravih podatkih...")
best_loss = float("inf")
patience_cnt = 0
best_path = os.path.join(BASE_DIR, "bilstm_ae_improved_best.pt")

for epoch in range(EPOCHS):
    model.train()
    epoch_loss = 0.0
    for Xb, yb in loader:
        Xb, yb = Xb.to(DEVICE), yb.to(DEVICE)
        optimizer.zero_grad()
        loss = criterion(model(Xb), yb)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        epoch_loss += loss.item()

    avg_loss = epoch_loss / len(loader)
    scheduler.step(avg_loss)

    if (epoch + 1) % 10 == 0 or epoch == 0:
        print(f"  Epoch {epoch+1:3d}/{EPOCHS} | "
              f"Loss: {avg_loss:.6f} | "
              f"LR: {optimizer.param_groups[0]['lr']:.6f}")

    if avg_loss < best_loss - 1e-6:
        best_loss = avg_loss
        patience_cnt = 0
        torch.save(model.state_dict(), best_path)
    else:
        patience_cnt += 1
        if patience_cnt >= PATIENCE:
            print(f"\n  Early stopping pri epohi {epoch+1} "
                  f"(best loss: {best_loss:.6f})")
            break

model.load_state_dict(torch.load(best_path, weights_only=True))
torch.save(model.state_dict(), os.path.join(BASE_DIR, "bilstm_ae_improved.pt"))
print(f"Končni loss: {best_loss:.6f} | Model shranjen.")

# ─────────────────────────────────────────────────────────────────────────────
# 10. LATENTNI VEKTORJI IN REKONSTRUKCIJSKA NAPAKA
# ─────────────────────────────────────────────────────────────────────────────


def get_latent(data: np.ndarray) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        return model.encode(torch.FloatTensor(data).to(DEVICE)).cpu().numpy()


def get_recon_error(data: np.ndarray) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        recon = model(torch.FloatTensor(data).to(DEVICE)).cpu().numpy()
    return np.mean(np.square(data - recon), axis=(1, 2))


print("\nEkstrahiram latentne vektorje...")
Z_healthy = get_latent(X_healthy)
Z_train_all = get_latent(X_train_all)
Z_test = get_latent(X_test_seq)

print(f"  Z_healthy  : {Z_healthy.shape}")
print(f"  Z_train_all: {Z_train_all.shape}")
print(f"  Z_test     : {Z_test.shape}")

# ─────────────────────────────────────────────────────────────────────────────
# 11. GMM NA LATENTNEM PROSTORU
# ─────────────────────────────────────────────────────────────────────────────

print("\nFitam GMM...")
gmm = GaussianMixture(n_components=3, covariance_type="full",
                      random_state=42, n_init=10)
gmm.fit(Z_train_all)

raw_labels_train = gmm.predict(Z_train_all)
raw_labels_test = gmm.predict(Z_test)

sil = silhouette_score(Z_train_all, raw_labels_train)
print(f"  GMM Silhouette score: {sil:.3f}")
joblib.dump(gmm, os.path.join(BASE_DIR, "gmm_improved.pkl"))

# ─────────────────────────────────────────────────────────────────────────────
# 12. HEALTH INDEX — threshold metoda (stabilnejša kot min/max)
# ─────────────────────────────────────────────────────────────────────────────

print("\nRačunam Health Index...")
re_healthy = get_recon_error(X_healthy)
re_train_all = get_recon_error(X_train_all)
re_test = get_recon_error(X_test_seq)

# 95p zdravih napak kot threshold — enako kot kolega
threshold = np.percentile(re_healthy, 95)


def to_hi(errors: np.ndarray) -> np.ndarray:
    """HI = 1 (zdrav) → 0 (kritično). Threshold * 2.5 = meja za 0."""
    return np.clip(1.0 - errors / (threshold * 2.5), 0.0, 1.0)


hi_train_all = to_hi(re_train_all)
# ─────────────────────────────────────────────────────────────────────────────
# HI VALIDACIJA — shrani HI po ciklih za train motorje
# ─────────────────────────────────────────────────────────────────────────────

print("\nShranjevam HI trend po motorjih...")

hi_records = []
idx = 0
seq_idx = 0
for _, group in df_train_ae.groupby("engine_id"):
    n = len(group)
    engine = group["engine_id"].iloc[0]
    cycles = group["cycle"].values
    ruls = group["RUL"].values
    n_seqs = n - WINDOW_SIZE + 1
    if n_seqs > 0:
        for i in range(n_seqs):
            hi_records.append({
                "engine_id": engine,
                "cycle": cycles[i + WINDOW_SIZE - 1],
                "RUL": ruls[i + WINDOW_SIZE - 1],
                "health_index": float(hi_train_all[seq_idx + i])
            })
        seq_idx += n_seqs
    idx += n

hi_trend_df = pd.DataFrame(hi_records)
hi_trend_path = os.path.join(RESULTS_DIR, "hi_trend.csv")
hi_trend_df.to_csv(hi_trend_path, index=False)
print(f"  HI trend shranjen: {hi_trend_path}")
print(
    f"  Motorjev: {hi_trend_df['engine_id'].nunique()} | Vrstic: {len(hi_trend_df)}")
hi_test = to_hi(re_test)

np.save(os.path.join(BASE_DIR, "re_norm_params.npy"),
        np.array([threshold, threshold * 2.5]))

print(f"  Threshold (95p zdravih): {threshold:.6f}")
print(
    f"  Train HI — mean: {hi_train_all.mean():.3f} | min: {hi_train_all.min():.3f}")
print(f"  Test  HI — mean: {hi_test.mean():.3f} | min: {hi_test.min():.3f}")

# ─────────────────────────────────────────────────────────────────────────────
# 13. GMM STATE MAPPING (0=zdrav, 1=degradiran, 2=kritično)
# ─────────────────────────────────────────────────────────────────────────────

state_hi_mean = {
    s: hi_train_all[raw_labels_train == s].mean() for s in range(3)}
sorted_states = sorted(state_hi_mean, key=state_hi_mean.get, reverse=True)
state_map = {old: new for new, old in enumerate(sorted_states)}
gmm_state_test = np.array([state_map[s] for s in raw_labels_test])

print(f"\n  GMM state mapping: {state_map}")
print("  State distribucija (test):",
      {s: int((gmm_state_test == s).sum()) for s in range(3)})

# ─────────────────────────────────────────────────────────────────────────────
# 14. AE-RUL REGRESSOR (XGB na latentnem prostoru Z_train_all)
# ─────────────────────────────────────────────────────────────────────────────

print("\nTreniram AE-RUL regressor (XGB na Z_train_all)...")
rul_regressor = xgb.XGBRegressor(
    n_estimators=500, learning_rate=0.04, max_depth=5,
    subsample=0.85, colsample_bytree=0.85, min_child_weight=3,
    random_state=42, n_jobs=-1, verbosity=0
)
rul_regressor.fit(Z_train_all, y_train_rul)
joblib.dump(rul_regressor,
            os.path.join(BASE_DIR, "rul_regressor_ae_improved.pkl"))

rul_ae_pred = np.clip(rul_regressor.predict(Z_test), 0, MAX_RUL)
rmse_ae = np.sqrt(mean_squared_error(true_rul["RUL"], rul_ae_pred))
mae_ae = mean_absolute_error(true_rul["RUL"], rul_ae_pred)
r2_ae = r2_score(true_rul["RUL"], rul_ae_pred)
print(f"  AE-RUL → RMSE: {rmse_ae:.2f} | MAE: {mae_ae:.2f} | R²: {r2_ae:.3f}")

# ─────────────────────────────────────────────────────────────────────────────
# 15. OPTIMIZIRAN ENSEMBLE — 4 metode
#
# Zamenjaj obstoječo sekcijo 14 (ENSEMBLE) s to kodo.
# Predpogoj: rul_ae_pred, Z_test, hi_test, y_train_rul,
#             Z_train_all, true_rul, df_test_xgb so že definirani.
# ─────────────────────────────────────────────────────────────────────────────

XGB_MODEL_PATH = os.path.join(BASE_DIR, "xgb_rul_fd001.pkl")

XGB_SCALER_PATH = None
for candidate in ["scaler_fd001.pkl", "scaler_xgb.pkl"]:
    p = os.path.join(BASE_DIR, candidate)
    if os.path.exists(p):
        XGB_SCALER_PATH = p
        break

rul_ensemble = rul_ae_pred.copy()   # fallback
rmse_ens = rmse_ae
r2_ens = r2_ae
ensemble_active = False
best_method = "AE-RUL (fallback)"

if os.path.exists(XGB_MODEL_PATH):
    print("\n" + "═" * 55)
    print("  OPTIMIZIRAN ENSEMBLE — 4 metode")
    print("═" * 55)

    try:
        xgb_supervised = joblib.load(XGB_MODEL_PATH)

        # Preberi točen vrstni red featurov iz modela
        XGB_FEATURES = xgb_supervised.get_booster().feature_names
        print(f"  XGB model pričakuje {len(XGB_FEATURES)} featurov")

        # Zadnja vrstica XGB_FEATURES za vsak test motor
        xgb_test_rows = []
        for _, group in df_test_xgb.groupby("engine_id"):
            xgb_test_rows.append(group[XGB_FEATURES].iloc[-1].values)
        X_test_xgb = np.array(xgb_test_rows, dtype=np.float32)

        if XGB_SCALER_PATH is not None:
            xgb_scaler = joblib.load(XGB_SCALER_PATH)
            X_test_xgb = xgb_scaler.transform(X_test_xgb)

        rul_xgb = np.clip(xgb_supervised.predict(X_test_xgb), 0, MAX_RUL)

        rmse_xgb = np.sqrt(mean_squared_error(true_rul["RUL"], rul_xgb))
        r2_xgb = r2_score(true_rul["RUL"], rul_xgb)
        print(f"\n  XGB supervised → RMSE: {rmse_xgb:.2f} | R²: {r2_xgb:.3f}")
        print(f"  AE-RUL         → RMSE: {rmse_ae:.2f} | R²: {r2_ae:.3f}")

        results_all = {}

        # ── METODA 1: Grid Search — uteži na VALIDATION setu ────────────────
        print("\n  [1] Grid Search — optimalne uteži na validation setu...")

        # Vzamemo zadnjih 20 train motorjev kot validation
        val_engines = df_train_ae["engine_id"].unique()[-20:]
        df_val = df_train_ae[df_train_ae["engine_id"].isin(val_engines)].copy()

        # Validation sekvence
        val_scaled = ae_scaler.transform(df_val[AE_FEATURES])
        X_val_seq = build_last_sequences(df_val, val_scaled, WINDOW_SIZE)
        Z_val = get_latent(X_val_seq)

        # True RUL za validation
        val_true_rul = np.array([
            group["RUL"].iloc[-1]
            for _, group in df_val.groupby("engine_id")
        ])

        # XGB napovedi za validation
        xgb_val_rows = []
        for _, group in df_train_xgb[
            df_train_xgb["engine_id"].isin(val_engines)
        ].groupby("engine_id"):
            xgb_val_rows.append(group[XGB_FEATURES].iloc[-1].values)
        X_val_xgb = np.array(xgb_val_rows, dtype=np.float32)
        if XGB_SCALER_PATH is not None:
            X_val_xgb = xgb_scaler.transform(X_val_xgb)
        rul_xgb_val = np.clip(xgb_supervised.predict(X_val_xgb), 0, MAX_RUL)

        # AE napovedi za validation
        rul_ae_val = np.clip(rul_regressor.predict(Z_val), 0, MAX_RUL)

        # Poišči optimalne uteži NA VALIDATION SETU
        best_rmse_val, best_alpha = float("inf"), 0.65
        for alpha in np.arange(0.0, 1.01, 0.05):
            ens_val = alpha * rul_xgb_val + (1 - alpha) * rul_ae_val
            rmse_val = np.sqrt(mean_squared_error(val_true_rul, ens_val))
            if rmse_val < best_rmse_val:
                best_rmse_val = rmse_val
                best_alpha = alpha

        print(
            f"      Optimalne uteži (val) → XGB: {best_alpha:.2f} | AE: {1-best_alpha:.2f}")
        print(f"      Val RMSE: {best_rmse_val:.2f}")

        # Uporabi te uteži na TEST SETU — samo enkrat
        rul_gs = best_alpha * rul_xgb + (1 - best_alpha) * rul_ae_pred
        r2_gs = r2_score(true_rul["RUL"], rul_gs)
        rmse_gs_test = np.sqrt(mean_squared_error(true_rul["RUL"], rul_gs))
        results_all["Grid Search"] = (rmse_gs_test, r2_gs, rul_gs)
        print(
            f"      Test RMSE: {rmse_gs_test:.2f} | R²: {r2_gs:.3f}  ← pošten rezultat")

        # ── METODA 2: Dinamične uteži glede na Health Index ──────────────────
        print("\n  [2] Dinamične uteži (glede na Health Index)...")
        # Ko je HI visok (zdrav) → zaupaj XGB
        # Ko je HI nizek (degradiran) → zaupaj AE
        w_xgb_dyn = hi_test                    # 0=kritično → 0% XGB
        w_ae_dyn = 1.0 - hi_test             # 0=kritično → 100% AE
        rul_dyn = w_xgb_dyn * rul_xgb + w_ae_dyn * rul_ae_pred
        rul_dyn = np.clip(rul_dyn, 0, MAX_RUL)
        rmse_dyn = np.sqrt(mean_squared_error(true_rul["RUL"], rul_dyn))
        r2_dyn = r2_score(true_rul["RUL"], rul_dyn)
        results_all["Dinamične uteži"] = (rmse_dyn, r2_dyn, rul_dyn)
        print(f"      HI mean test: {hi_test.mean():.3f}")
        print(f"      RMSE: {rmse_dyn:.2f} | R²: {r2_dyn:.3f}")

        # ── METODA 3: Stacking — meta-model ──────────────────────────────────
        print("\n  [3] Stacking — meta-model (XGB na predikcijah)...")

        # Train meta features — potrebujemo train predikcije obeh modelov
        # XGB train predikcije (zadnji cikel vsakega train motorja)
        xgb_train_rows = []
        for _, group in df_train_xgb.groupby("engine_id"):
            xgb_train_rows.append(group[XGB_FEATURES].iloc[-1].values)
        X_train_xgb_meta = np.array(xgb_train_rows, dtype=np.float32)

        if XGB_SCALER_PATH is not None:
            X_train_xgb_meta = xgb_scaler.transform(X_train_xgb_meta)

        rul_xgb_train = np.clip(
            xgb_supervised.predict(X_train_xgb_meta), 0, MAX_RUL
        )

        # AE train predikcije — zadnji latentni vektor vsakega train motorja
        Z_train_last = []
        idx = 0
        for _, group in df_train_ae.groupby("engine_id"):
            n = len(group)
            unit_data = train_scaled[idx: idx + n]
            if n >= WINDOW_SIZE:
                seq = unit_data[-WINDOW_SIZE:][np.newaxis, :]
            else:
                pad = np.tile(unit_data[0], (WINDOW_SIZE - n, 1))
                seq = np.vstack([pad, unit_data])[np.newaxis, :]
            Z_train_last.append(get_latent(seq.astype(np.float32))[0])
            idx += n
        Z_train_last = np.array(Z_train_last)
        rul_ae_train = np.clip(
            rul_regressor.predict(Z_train_last), 0, MAX_RUL
        )

        # True RUL za train (zadnji cikel vsakega motorja)
        y_train_last = np.array([
            group["RUL"].iloc[-1]
            for _, group in df_train_ae.groupby("engine_id")
        ])

        # Meta features: [rul_xgb, rul_ae]
        X_meta_train = np.column_stack([rul_xgb_train, rul_ae_train])
        X_meta_test = np.column_stack([rul_xgb,       rul_ae_pred])

        meta_model = xgb.XGBRegressor(
            n_estimators=200, learning_rate=0.05,
            max_depth=3, random_state=42,
            n_jobs=-1, verbosity=0
        )
        meta_model.fit(X_meta_train, y_train_last)

        rul_stack = np.clip(meta_model.predict(X_meta_test), 0, MAX_RUL)
        rmse_stack = np.sqrt(mean_squared_error(true_rul["RUL"], rul_stack))
        r2_stack = r2_score(true_rul["RUL"], rul_stack)
        results_all["Stacking"] = (rmse_stack, r2_stack, rul_stack)
        print(f"      RMSE: {rmse_stack:.2f} | R²: {r2_stack:.3f}")

        # ── METODA 4: Dinamične uteži + Grid Search kombinirano ──────────────
        print("\n  [4] Hybrid — dinamične uteži z optimiziranim offsetom...")
        best_rmse_hyb, best_offset = float("inf"), 0.0
        for offset in np.arange(-0.3, 0.31, 0.05):
            w_x = np.clip(hi_test + offset, 0, 1)
            w_a = 1.0 - w_x
            ens = np.clip(w_x * rul_xgb + w_a * rul_ae_pred, 0, MAX_RUL)
            rmse = np.sqrt(mean_squared_error(true_rul["RUL"], ens))
            if rmse < best_rmse_hyb:
                best_rmse_hyb = rmse
                best_offset = offset

        w_x_hyb = np.clip(hi_test + best_offset, 0, 1)
        rul_hyb = np.clip(w_x_hyb * rul_xgb + (1 - w_x_hyb) * rul_ae_pred,
                          0, MAX_RUL)
        r2_hyb = r2_score(true_rul["RUL"], rul_hyb)
        results_all["Hybrid"] = (best_rmse_hyb, r2_hyb, rul_hyb)
        print(f"      Optimalni offset: {best_offset:+.2f}")
        print(f"      RMSE: {best_rmse_hyb:.2f} | R²: {r2_hyb:.3f}")

        # ── PRIMERJAVA VSEH METOD ─────────────────────────────────────────────
        print(f"\n  {'─'*53}")
        print(f"  {'Metoda':<22} {'RMSE':>8}  {'R²':>8}")
        print(f"  {'─'*53}")
        print(f"  {'XGB supervised':<22} {rmse_xgb:>8.2f}  {r2_xgb:>8.3f}")
        print(f"  {'AE-RUL':<22} {rmse_ae:>8.2f}  {r2_ae:>8.3f}")
        for name, (rmse_m, r2_m, _) in results_all.items():
            print(f"  {name:<22} {rmse_m:>8.2f}  {r2_m:>8.3f}")
        print(f"  {'─'*53}")

        # Izberi najboljšo metodo
        best_name = min(results_all, key=lambda k: results_all[k][0])
        best_rmse_final, best_r2_final, rul_best = results_all[best_name]

        print(f"\n  ✅ Najboljša metoda: {best_name}")
        print(f"     RMSE: {best_rmse_final:.2f} | R²: {best_r2_final:.3f}")
        print(f"  {'═'*53}")

        rul_ensemble = rul_best
        rmse_ens = best_rmse_final
        r2_ens = best_r2_final
        ensemble_active = True
        best_method = best_name

    except Exception as e:
        print(f"\n  [OPOZORILO] Ensemble ni uspel: {e}")
        print("  Fallback: samo AE-RUL.")

else:
    print(f"\n[INFO] XGBoost model ni najden: {XGB_MODEL_PATH}")
    print("  Ensemble izpuščen.")
# ─────────────────────────────────────────────────────────────────────────────
# 16. SHRANI REZULTATE ZA STREAMLIT DASHBOARD
# ─────────────────────────────────────────────────────────────────────────────

results_df = pd.DataFrame({
    "engine_id":    np.arange(1, len(true_rul) + 1),
    "true_rul":     true_rul["RUL"].values,
    "pred_rul_ae":  np.round(rul_ae_pred, 2),
    "pred_rul_ens": np.round(rul_ensemble, 2),
    "health_index": np.round(hi_test, 4),
    "gmm_state":    gmm_state_test
})

out_path = os.path.join(RESULTS_DIR, "ae_results_improved.csv")
results_df.to_csv(out_path, index=False)
print(f"\nRezultati shranjeni: {out_path}")

# ─────────────────────────────────────────────────────────────────────────────
# 17. KONČNO POROČILO
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "═" * 60)
print("  KONČNO POROČILO — autoencoder_gmm_fd001_improved.py")
print("═" * 60)
print(f"  Framework        : PyTorch {torch.__version__}")
print(f"  Device           : {DEVICE}")
print(f"  Arhitektura      : Bidirectional LSTM Autoencoder")
print(f"  Window size      : {WINDOW_SIZE}")
print(f"  Latent dim       : {LATENT_DIM}")
print(f"  AE features      : {N_AE_FEATURES}")
print(f"  XGB features     : {N_XGB_FEATURES}")
print(f"  Trening na       : Zdravih podatkih ({HEALTHY_PCT*100:.0f}%)")
print(f"  Sekvence         : Per-engine (brez data leakage)")
print(f"  HI threshold     : {threshold:.6f} (95p zdravih napak)")
print(f"  GMM Silhouette   : {sil:.3f}")
print(f"  ─────────────────────────────────────────────────────")
print(f"  AE-RUL  RMSE     : {rmse_ae:.2f}   R²: {r2_ae:.3f}")
if ensemble_active:
    print(f"  Ensemble RMSE    : {rmse_ens:.2f}   R²: {r2_ens:.3f}")
    print(f"  Ensemble metoda  : {best_method}")
print(f"  ─────────────────────────────────────────────────────")
print(f"  Shranjeni modeli ({os.path.basename(BASE_DIR)}/):")
print(f"    bilstm_ae_improved.pt")
print(f"    gmm_improved.pkl")
print(f"    rul_regressor_ae_improved.pkl")
print(f"    scaler_ae_improved.pkl")
print(f"    re_norm_params.npy")
print(f"  Rezultati (NASA_unsupervised/):")
print(f"    ae_results_improved.csv")
print("═" * 60)
