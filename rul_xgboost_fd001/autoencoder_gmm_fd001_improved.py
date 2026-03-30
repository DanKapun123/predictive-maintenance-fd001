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
# 15. ENSEMBLE — obstoječi xgb_rul_fd001.pkl + AE-RUL
#
#     BUG FIX: XGB dobi 148 featurov (enako kot rul_xgboost_fd001.py)
#     Vhod = zadnja vrstica XGB_FEATURES za vsak test motor,
#     skalirana z obstoječim scaler_fd001.pkl.
# ─────────────────────────────────────────────────────────────────────────────

XGB_MODEL_PATH = os.path.join(BASE_DIR, "xgb_rul_fd001.pkl")

XGB_SCALER_PATH = None
for candidate in ["scaler_fd001.pkl", "scaler_xgb.pkl"]:
    p = os.path.join(BASE_DIR, candidate)
    if os.path.exists(p):
        XGB_SCALER_PATH = p
        break

rul_ensemble = rul_ae_pred.copy()
rmse_ens = rmse_ae
r2_ens = r2_ae
ensemble_active = False

if os.path.exists(XGB_MODEL_PATH):
    print("\nNalagam supervised XGBoost za ensemble...")
    try:
        xgb_supervised = joblib.load(XGB_MODEL_PATH)
        XGB_FEATURES = xgb_supervised.get_booster().feature_names
        print(f"  XGB model pričakuje {len(XGB_FEATURES)} featurov")

        # Zadnja vrstica XGB_FEATURES za vsak test motor
        xgb_test_rows = []
        for _, group in df_test_xgb.groupby("engine_id"):
            xgb_test_rows.append(group[XGB_FEATURES].iloc[-1].values)
        X_test_xgb = np.array(xgb_test_rows, dtype=np.float32)

        print(f"  XGB vhod dimenzija: {X_test_xgb.shape} "
              f"(pričakovano: 100 × {N_XGB_FEATURES})")

        if XGB_SCALER_PATH is not None:
            xgb_scaler = joblib.load(XGB_SCALER_PATH)
            X_test_xgb = xgb_scaler.transform(X_test_xgb)
            print(f"  XGB scaler: {os.path.basename(XGB_SCALER_PATH)}")
        else:
            print("  [INFO] XGB scaler ni najden — neskaliran vhod")

        rul_xgb_pred = np.clip(xgb_supervised.predict(X_test_xgb), 0, MAX_RUL)
        rmse_xgb = np.sqrt(mean_squared_error(true_rul["RUL"], rul_xgb_pred))
        r2_xgb = r2_score(true_rul["RUL"], rul_xgb_pred)
        print(f"  XGB supervised → RMSE: {rmse_xgb:.2f} | R²: {r2_xgb:.3f}")

        rul_ensemble = 0.35 * rul_xgb_pred + 0.65 * rul_ae_pred
        rmse_ens = np.sqrt(mean_squared_error(true_rul["RUL"], rul_ensemble))
        mae_ens = mean_absolute_error(true_rul["RUL"], rul_ensemble)
        r2_ens = r2_score(true_rul["RUL"], rul_ensemble)
        ensemble_active = True

        print(f"\n  {'─'*52}")
        print(f"  XGB supervised   → RMSE: {rmse_xgb:.2f}  R²: {r2_xgb:.3f}")
        print(f"  AE-RUL           → RMSE: {rmse_ae:.2f}  R²: {r2_ae:.3f}")
        print(
            f"  ENSEMBLE (65/35) → RMSE: {rmse_ens:.2f}  R²: {r2_ens:.3f}  ← za dashboard")
        print(f"  {'─'*52}")

    except Exception as e:
        print(f"  [OPOZORILO] Ensemble ni uspel: {e}")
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
    print(
        f"  Ensemble RMSE    : {rmse_ens:.2f}   R²: {r2_ens:.3f}  ← priporočeno")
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


# === 16b. PONOVNO TRENING SUPERVISED XGB NA 148 FEATURAH ===
print("\n=== PONOVNO TRENING XGB (148 feat) ===")

xgb_new = xgb.XGBRegressor(
    n_estimators=800,
    learning_rate=0.03,
    max_depth=6,
    subsample=0.85,
    colsample_bytree=0.80,
    min_child_weight=4,
    random_state=42,
    n_jobs=-1,
    verbosity=0
)

# Uporabi že pripravljene XGB dataframe-e
X_train_xgb = df_train_xgb[XGB_FEATURES].values
y_train_xgb = df_train_xgb["RUL"].values

xgb_new.fit(X_train_xgb, y_train_xgb)

# Shrani novi model
new_model_path = os.path.join(BASE_DIR, "xgb_rul_fd001_new.pkl")
joblib.dump(xgb_new, new_model_path)
print(f"Novi XGB model shranjen: {new_model_path}")

# Hitri test na test setu
X_test_xgb_full = df_test_xgb[XGB_FEATURES].values
rul_xgb_new = np.clip(xgb_new.predict(X_test_xgb_full), 0, MAX_RUL)
rmse_xgb_new = np.sqrt(mean_squared_error(true_rul["RUL"], rul_xgb_new))
print(f"Novi XGB RMSE: {rmse_xgb_new:.2f}  ← mora biti ~15-17")


# === HITRI CHECK PRAVEGA XGB RMSE ===
print("\n=== HITRI CHECK ORIGINALNEGA XGB ===")
xgb_supervised = joblib.load(XGB_MODEL_PATH)
X_test_xgb_check = np.array([group[XGB_FEATURES].iloc[-1].values
                             for _, group in df_test_xgb.groupby("engine_id")])

xgb_scaler = joblib.load(XGB_SCALER_PATH)
X_test_xgb_check = xgb_scaler.transform(X_test_xgb_check)

rul_xgb_check = np.clip(xgb_supervised.predict(X_test_xgb_check), 0, MAX_RUL)
rmse_xgb_check = np.sqrt(mean_squared_error(true_rul["RUL"], rul_xgb_check))

print(f"Pravi XGB RMSE na trenutnih 148 featurih: {rmse_xgb_check:.2f}")
