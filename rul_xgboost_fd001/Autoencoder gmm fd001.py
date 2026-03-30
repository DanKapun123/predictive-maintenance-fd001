"""
NASA CMAPSS FD001 — Unsupervised RUL z LSTM Autoencoder + GMM
=============================================================
Pristop: brez RUL labelov med treningom — simuliramo realen svet.

Pipeline:
    1. LSTM Autoencoder uči se "zdravo" delovanje (prve 30% ciklov)
    2. Reconstruction error → Health Index (HI)
    3. GMM clustering → health states (zdrav / degradiran / kritično)
    4. RUL ocena iz HI trenda (eksponentni fit)
    5. Evaluacija z RUL labeli (samo za primerjavo)

Instalacija:
    pip install pandas numpy scikit-learn matplotlib torch joblib

Zagon:
    python autoencoder_gmm_fd001.py
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.mixture import GaussianMixture
from sklearn.metrics import mean_squared_error, mean_absolute_error, silhouette_score
from sklearn.model_selection import KFold
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import joblib
import warnings
warnings.filterwarnings("ignore")

# ===========================================================================
# 1. KONSTANTE
# ===========================================================================

WINDOW_SIZE = 30      # koliko ciklov gleda naenkrat
LATENT_DIM = 16      # dimenzija latentnega prostora
EPOCHS = 100
BATCH_SIZE = 64
LR = 0.0005
HI_CRITICAL = 0.20    # meja pri kateri motor potrebuje servis
HI_WARN = 0.40    # meja opozorila
PATIENCE = 15      # early stopping

COLS = (
    ["engine_id", "cycle"] +
    [f"op{i}" for i in range(1, 4)] +
    [f"s{i}" for i in range(1, 22)]
)
DROP = ["s1", "s5", "s6", "s10", "s16", "s18", "s19", "op3"]
FEATURE_COLS = [c for c in COLS[2:] if c not in DROP]

# ===========================================================================
# 2. NALAGANJE PODATKOV
# ===========================================================================


def load_data(path):
    return pd.read_csv(path, sep=r"\s+", header=None, names=COLS)


# Namesto "data/train_FD001.txt" uporabi samo ime datoteke (če so v istem imeniku kot skripta)
train_df = load_data("data/train_FD001.txt")
test_df = load_data("data/test_FD001.txt")
rul_df = pd.read_csv("data/RUL_FD001.txt", header=None, names=["true_rul"])

print(f"Train: {train_df.shape} | Test: {test_df.shape}")
print(
    f"Motorjev: {train_df['engine_id'].nunique()} train, {test_df['engine_id'].nunique()} test")

# ===========================================================================
# 3. FEATURE ENGINEERING
# ===========================================================================


def add_features(df):
    df = df.copy()

    # Smoothing
    for col in FEATURE_COLS:
        df[col] = df.groupby("engine_id")[col].transform(
            lambda x: x.rolling(3, min_periods=1).mean()
        )

    # Rolling mean (okno 5 in 10)
    for w in [5, 10]:
        for col in FEATURE_COLS:
            df[f"{col}_rm_{w}"] = df.groupby("engine_id")[col].transform(
                lambda x: x.rolling(w, min_periods=1).mean()
            )

    # Kumulativna sprememba od začetka
    for col in ["s2", "s4", "s11", "s15"]:
        df[f"{col}_cum"] = df.groupby("engine_id")[col].transform(
            lambda x: x - x.iloc[0]
        )

    return df


train_df = add_features(train_df)
test_df = add_features(test_df)

ALL_FEATURES = (
    FEATURE_COLS +
    [f"{c}_rm_{w}" for w in [5, 10] for c in FEATURE_COLS] +
    [f"{c}_cum" for c in ["s2", "s4", "s11", "s15"]]
)

print(f"Featurov: {len(ALL_FEATURES)}")

# ===========================================================================
# 4. ZDRAVI PODATKI — prve 30% ciklov
# ===========================================================================
# Ključna razlika od supervised: model ne vidi kdaj motor odpove.
# Nauči se samo kako izgleda ZDRAV motor.


def get_healthy(df, pct=0.30):
    healthy = []
    for eid, g in df.groupby("engine_id"):
        n = max(1, int(len(g) * pct))
        healthy.append(g.iloc[:n])
    return pd.concat(healthy, ignore_index=True)


healthy_df = get_healthy(train_df, pct=0.30)
print(f"\nZdravi podatki: {len(healthy_df)} vrstic "
      f"({len(healthy_df)/len(train_df)*100:.1f}% od train seta)")

# ===========================================================================
# 5. NORMALIZACIJA
# ===========================================================================

scaler = MinMaxScaler()
healthy_scaled = scaler.fit_transform(healthy_df[ALL_FEATURES])
train_scaled = scaler.transform(train_df[ALL_FEATURES])
test_scaled = scaler.transform(test_df[ALL_FEATURES])

# ===========================================================================
# 6. SEKVENCE ZA LSTM
# ===========================================================================
# LSTM ne gleda en cikel naenkrat — gleda okno WINDOW_SIZE ciklov skupaj.
# To mu omogoča da zazna TREND degradacije, ne samo trenutno vrednost.


def create_sequences(data, ws=WINDOW_SIZE):
    seqs = []
    for i in range(len(data) - ws + 1):
        seqs.append(data[i:i + ws])
    return np.array(seqs)


healthy_seq = create_sequences(healthy_scaled)
train_seq = create_sequences(train_scaled)
test_seq = create_sequences(test_scaled)

print(
    f"Sekvence — zdravi: {healthy_seq.shape} | train: {train_seq.shape} | test: {test_seq.shape}")

healthy_tensor = torch.FloatTensor(healthy_seq)
loader = DataLoader(
    TensorDataset(healthy_tensor, healthy_tensor),
    batch_size=BATCH_SIZE,
    shuffle=True
)

# ===========================================================================
# 7. LSTM AUTOENCODER ARHITEKTURA
# ===========================================================================
# Encoder: sekvenca → LSTM → latentni vektor (16 dim)
# Decoder: latentni vektor → ponovi za vsak korak → LSTM → rekonstrukcija
#
# Ko pride degradiran cikel → rekonstrukcija je slaba → visok MSE → nizek HI


class LSTMAutoencoder(nn.Module):
    def __init__(self, input_dim, latent_dim, seq_len):
        super().__init__()
        self.seq_len = seq_len
        self.latent_dim = latent_dim

        # Encoder
        self.encoder_lstm = nn.LSTM(input_dim, 128, batch_first=True)
        self.encoder_fc = nn.Linear(128, latent_dim)

        # Decoder
        self.decoder_lstm = nn.LSTM(latent_dim, 128, batch_first=True)
        self.decoder_fc = nn.Linear(128, input_dim)

    def encode(self, x):
        _, (h, _) = self.encoder_lstm(x)
        return self.encoder_fc(h.squeeze(0))

    def decode(self, z):
        z_rep = z.unsqueeze(1).repeat(1, self.seq_len, 1)
        out, _ = self.decoder_lstm(z_rep)
        return self.decoder_fc(out)

    def forward(self, x):
        z = self.encode(x)
        return self.decode(z)


model = LSTMAutoencoder(len(ALL_FEATURES), LATENT_DIM, WINDOW_SIZE)
optimizer = torch.optim.Adam(model.parameters(), lr=LR)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, patience=5, factor=0.5)
criterion = nn.MSELoss()

# ===========================================================================
# 8. TRENING Z EARLY STOPPING
# ===========================================================================

print("\nTreniram LSTM Autoencoder...")
best_loss = float("inf")
patience_cnt = 0
losses = []

for epoch in range(EPOCHS):
    model.train()
    epoch_loss = 0
    for Xb, yb in loader:
        optimizer.zero_grad()
        out = model(Xb)
        loss = criterion(out, yb)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # gradient clipping
        optimizer.step()
        epoch_loss += loss.item()

    avg_loss = epoch_loss / len(loader)
    losses.append(avg_loss)
    scheduler.step(avg_loss)

    if (epoch + 1) % 10 == 0:
        print(
            f"  Epoch {epoch+1:3d}/{EPOCHS} | Loss: {avg_loss:.6f} | LR: {optimizer.param_groups[0]['lr']:.6f}")

    # Early stopping
    if avg_loss < best_loss - 1e-6:
        best_loss = avg_loss
        patience_cnt = 0
        torch.save(model.state_dict(), "autoencoder_best.pt")
    else:
        patience_cnt += 1
        if patience_cnt >= PATIENCE:
            print(
                f"\n  Early stopping pri epohi {epoch+1} (best loss: {best_loss:.6f})")
            break

# Naloži najboljši model
model.load_state_dict(torch.load("autoencoder_best.pt"))
print(f"Končni loss: {best_loss:.6f}")

# ===========================================================================
# 9. HEALTH INDEX — reconstruction error
# ===========================================================================

model.eval()
with torch.no_grad():
    recon_train = model(torch.FloatTensor(train_seq)).numpy()
    error_train = np.mean(np.square(train_seq - recon_train), axis=(1, 2))

    recon_test = model(torch.FloatTensor(test_seq)).numpy()
    error_test = np.mean(np.square(test_seq - recon_test), axis=(1, 2))

# Threshold = 95. percentil zdravih napak
healthy_seq_t = torch.FloatTensor(healthy_seq)
with torch.no_grad():
    recon_healthy = model(healthy_seq_t).numpy()
error_healthy = np.mean(np.square(healthy_seq - recon_healthy), axis=(1, 2))
threshold = np.percentile(error_healthy, 95)

print(f"\nError threshold (95p zdravih): {threshold:.6f}")


def compute_hi(errors, thr):
    return np.clip(1 - errors / (thr * 2.5), 0, 1)


hi_train = compute_hi(error_train, threshold)
hi_test = compute_hi(error_test,  threshold)

# Pripni HI nazaj na dataframe (z zamikom WINDOW_SIZE-1)
ws = WINDOW_SIZE - 1
train_df_hi = train_df.iloc[ws:].copy()
train_df_hi["HI"] = hi_train
train_df_hi["err"] = error_train

test_df_hi = test_df.iloc[ws:].copy()
test_df_hi["HI"] = hi_test
test_df_hi["err"] = error_test

print(f"Train HI — mean: {hi_train.mean():.3f} | min: {hi_train.min():.3f}")
print(f"Test  HI — mean: {hi_test.mean():.3f}  | min: {hi_test.min():.3f}")

# ===========================================================================
# 10. GMM CLUSTERING — health states
# ===========================================================================

model.eval()
with torch.no_grad():
    latent_train = model.encode(torch.FloatTensor(train_seq)).numpy()
    latent_test = model.encode(torch.FloatTensor(test_seq)).numpy()

gmm = GaussianMixture(n_components=3, random_state=42, n_init=5)
gmm.fit(latent_train)

labels_train = gmm.predict(latent_train)
labels_test = gmm.predict(latent_test)

sil_score = silhouette_score(latent_train, labels_train)
print(f"\nGMM Silhouette score: {sil_score:.3f} (višje = boljši clustering)")

# Poveži state z HI — state z najvišjim HI = 0 (zdrav)
state_hi_mean = {}
for s in range(3):
    mask = labels_train == s
    state_hi_mean[s] = hi_train[mask].mean() if mask.sum() > 0 else 0

sorted_states = sorted(state_hi_mean, key=state_hi_mean.get, reverse=True)
state_map = {old: new for new, old in enumerate(sorted_states)}

train_df_hi["state"] = [state_map[s] for s in labels_train]
test_df_hi["state"] = [state_map[s] for s in labels_test]

print(f"\nGMM health states (0=zdrav, 1=degradiran, 2=kritično):")
print(train_df_hi.groupby("state")["HI"].describe().round(3))

# ===========================================================================
# 11. RUL OCENA — popravljena verzija
# ===========================================================================


def estimate_rul_exponential(engine_data, hi_critical=0.25, min_cycles=20):
    hi = engine_data["HI"].values
    cyc = engine_data["cycle"].values

    if len(hi) < min_cycles:
        return 95.0

    n_fit = max(min_cycles, int(len(hi) * 0.45))
    hi_f = hi[-n_fit:]
    cy_f = cyc[-n_fit:]

    hi_f_safe = np.clip(hi_f, 1e-5, 1.0)

    try:
        coeffs = np.polyfit(cy_f, np.log(hi_f_safe), 1)
        b, log_a = coeffs
        a = np.exp(log_a)

        if b >= -0.0015:
            return 115.0

        t_fail = np.log(hi_critical / a) / b
        rul_est = t_fail - cyc[-1]
        rul_est = rul_est * 0.92

        return float(np.clip(rul_est, 20, 125))

    except Exception:
        slope = np.polyfit(cy_f, hi_f, 1)[0]
        if slope >= -0.001:
            return 115.0
        rul_est = (hi_critical - hi[-1]) / slope
        rul_est = rul_est * 0.90
        return float(np.clip(rul_est, 20, 125))


# ===========================================================================
# 12. OCENA RUL + SHRANJEVANJE
# ===========================================================================

print("\nRačunam RUL za testne motorje...")

results = []
for eng_id, group in test_df_hi.groupby("engine_id"):
    rul_est = estimate_rul_exponential(group)
    results.append({
        "engine_id": eng_id,
        "pred_rul_ae": rul_est,
        "last_hi": group["HI"].iloc[-1],
        "last_state": group["state"].iloc[-1]
    })

results_df = pd.DataFrame(results)
results_df = results_df.rename(columns={"pred_rul": "pred_rul_ae"})
results_df.to_csv("ae_results.csv", index=False)

print(f"Shranjeno ae_results.csv z {len(results_df)} motorji")


# ===========================================================================
# 13. EVALUACIJA
# ===========================================================================

y_true = np.clip(rul_df["true_rul"].values[:len(results_df)], 0, 125)
y_pred = np.clip(results_df["pred_rul_ae"].values, 0, 125)

rmse = np.sqrt(mean_squared_error(y_true, y_pred))
mae = mean_absolute_error(y_true, y_pred)
corr = np.corrcoef(y_true, y_pred)[0, 1]

print(
    f"\nRMSE: {rmse:.2f} | MAE: {mae:.2f} | R: {corr:.3f} | Silhouette: {sil_score:.3f}")


# ===========================================================================
# 14. VIZUALIZACIJE (grafi)
# ===========================================================================

print("\nGeneriram grafe...")

fig, axes = plt.subplots(2, 3, figsize=(18, 10))
fig.suptitle("CMAPSS FD001 — LSTM Autoencoder + GMM (Unsupervised)",
             fontsize=14, fontweight="bold")

# 1. Training Loss
axes[0, 0].plot(losses, color="#2196F3", lw=2)
axes[0, 0].set_title("Training Loss (z early stopping)")
axes[0, 0].grid(alpha=0.3)

# 2. HI za Motor #1
m1 = train_df_hi[train_df_hi["engine_id"] == 1]
if not m1.empty:
    axes[0, 1].plot(m1["cycle"], m1["HI"], color="#2196F3",
                    lw=2, label="Health Index")
    axes[0, 1].axhline(0.25, color="red", linestyle="--",
                       label="Kritično (0.25)")
    axes[0, 1].set_title("Health Index — Motor #1")
    axes[0, 1].legend()
    axes[0, 1].grid(alpha=0.3)

# 3. GMM stanja za Motor #1
ax = axes[0, 2]
colors_state = {0: "#10b981", 1: "#f59e0b", 2: "#ef4444"}
for state, color in colors_state.items():
    mask = m1["state"] == state
    ax.scatter(m1.loc[mask, "cycle"], m1.loc[mask, "HI"],
               color=color, s=20, alpha=0.8, label=f"State {state}")
ax.set_title("GMM Health States — Motor #1")
ax.legend()
ax.grid(alpha=0.3)

# 4. HI primerjava 5 motorjev
ax = axes[1, 0]
for eng_id in [1, 10, 20, 50, 80]:
    data = train_df_hi[train_df_hi["engine_id"] == eng_id]
    if not data.empty:
        ax.plot(data["cycle"], data["HI"], lw=1.5,
                alpha=0.8, label=f"#{eng_id}")
ax.axhline(0.25, color="red", linestyle="--", lw=1)
ax.set_title("HI primerjava — 5 motorjev")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

# 5. RUL primerjava
ax = axes[1, 1]
ax.scatter(y_true, y_pred, alpha=0.6, color="#9C27B0", s=40)
ax.plot([0, 125], [0, 125], "r--", lw=1.5, label="Idealno")
ax.set_title(f"Napovedi vs Pravi RUL\nRMSE={rmse:.1f} | R={corr:.3f}")
ax.legend()
ax.grid(alpha=0.3)

# 6. Reconstruction error za Motor #1
ax = axes[1, 2]
ax.plot(m1["cycle"], m1["err"], color="#FF5722",
        lw=2, label="Reconstruction error")
ax.axhline(y=threshold, color="red", linestyle="--",
           lw=1.5, label=f"Threshold ({threshold:.4f})")
ax.set_title("Reconstruction Error — Motor #1")
ax.legend()
ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig("ae_results.png", dpi=150, bbox_inches="tight")
plt.show()

print("\nGraf shranjen: ae_results.png")
print("Končano!")
