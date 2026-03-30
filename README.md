# Predictive Maintenance — NASA CMAPSS FD001

**Semi-supervised pipeline za napovedovanje preostale življenjske dobe (RUL) industrijskih motorjev.**

Projekt združuje supervised strojno učenje z unsupervised representation learningom v produkcijsko pripravljen sistem z realnim dashboardom, Telegram alerti in GPT razlagami.

---

## Rezultati

| Model | RMSE | R² | Opomba |
|---|---|---|---|
| XGBoost supervised | 16.60 | 0.912 | Referenčni model |
| BiLSTM AE (AE-RUL) | ~22 | ~0.70 | Semi-supervised |
| Ensemble (Grid Search) | 16.60 | 0.828 | Pošten benchmark |
| Health Index korelacija | — | r = 0.898 | Validiran HI |

> **Opomba:** Ensemble uteži so določene na validation setu (ne test setu) — rezultat je pošten benchmark brez data leakage v evaluaciji.

---

## Arhitektura

```
Surovi senzorji (21 senzorjev · 100 motorjev)
         ↓
Feature engineering
(smoothing · rolling means · lagi · kumulativni)
         ↓
    ┌────────────────────┬─────────────────────┐
    │  BiLSTM Autoencoder│  XGBoost supervised │
    │  (52 featurov)     │  (148 featurov)     │
    │  Treniran samo na  │  RUL labeli ·       │
    │  zdravih podatkih  │  val split          │
    │                    │  RMSE 16.60         │
    └────────┬───────────┴──────────┬──────────┘
             │                     │
    ┌────────▼───────┐             │
    │  Latent space  │             │
    │  GMM clustering│             │
    │  Health Index  │             │
    │  AE-RUL        │             │
    └────────┬───────┘             │
             └──────────┬──────────┘
                        ▼
              Ensemble (Grid Search)
              Optimalne uteži na val setu
                        ↓
        ┌───────────────┬──────────────────┐
        │   Streamlit   │  Telegram alerti │
        │   Dashboard   │  GPT-4o razlage  │
        └───────────────┴──────────────────┘
```

---

## Komponente

### 1. XGBoost Supervised (`rul_xgboost_fd001.py`)
- Feature engineering: smoothing, rolling mean/std (okna 5/10/20), lagi (1/3), temperaturna razlika, kumulativne spremembe
- 148 featurov · Time-series train/val split po motorjih
- RMSE 16.60 · R² 0.912 na test setu

### 2. BiLSTM Autoencoder (`autoencoder_gmm_fd001_improved3.py`)
- Bidirectional LSTM Autoencoder (PyTorch)
- Treniran **samo na zdravih podatkih** (prvih 40% ciklov) — pravilna anomaly detection logika
- Sekvence gradimo **po motorjih** — brez data leakage med motorji
- WINDOW\_SIZE = 50 · LATENT\_DIM = 32 · 194K parametrov

### 3. Health Index
- Rekonstrukcijska napaka → Health Index [0, 1]
- Threshold = 95. percentil napak zdravih podatkov
- **Validiran:** korelacija HI vs pravi RUL = **r = 0.898**
- Vizualno potrjen: HI monotono pada z degradacijo

### 4. GMM Clustering
- 3 zdravstvena stanja: Zdrav / Degradiran / Kritičen
- Fittan na latentnem prostoru Z\_train
- State mapping glede na povprečni HI vsakega clustra

### 5. Ensemble
- Grid Search za optimalne uteži — iskanje na **validation setu**
- Enkratna evaluacija na test setu — pošten benchmark
- Trenutno optimalna utež: 100% XGB (AE veja nosi dodatni signal za HI monitoring)

### 6. Streamlit Dashboard (`Streamlit_dashboard_improved.py`)
- **Tab 1:** Fleet Overview — RUL napovedi, Gauge, model primerjava
- **Tab 2:** Model Performance — RMSE primerjava XGB/AE/Ensemble
- **Tab 3:** Alerts & AI — GPT-4o razlage degradacije, Telegram alerti
- **Tab 4:** Health Index — HI trend po ciklih, HI vs RUL korelacija, fleet distribucija

---

## Struktura map

```
NASA_unsupervised/
├── Streamlit_dashboard_improved.py   ← Dashboard
├── ae_results_improved.csv           ← Rezultati AE modela
├── hi_trend.csv                      ← HI po ciklih za validacijo
└── rul_xgboost_fd001/
    ├── autoencoder_gmm_fd001_improved3.py  ← Finalna AE skripta
    ├── rul_xgboost_fd001.py                ← XGBoost skripta
    ├── data/
    │   ├── train_FD001.txt
    │   ├── test_FD001.txt
    │   └── RUL_FD001.txt
    ├── xgb_rul_fd001.pkl             ← XGBoost model
    ├── scaler_fd001.pkl              ← XGBoost scaler
    ├── bilstm_ae_improved.pt         ← AE model
    ├── gmm_improved.pkl              ← GMM model
    ├── rul_regressor_ae_improved.pkl ← AE-RUL regressor
    ├── scaler_ae_improved.pkl        ← AE scaler
    └── re_norm_params.npy            ← HI normalizacijski parametri
```

---

## Zagon

### Namestitev

```bash
pip install torch xgboost scikit-learn pandas numpy joblib streamlit plotly openai python-dotenv requests
```

### 1. Treniraj XGBoost

```bash
cd rul_xgboost_fd001
python rul_xgboost_fd001.py
```

### 2. Treniraj BiLSTM AE + Ensemble

```bash
python autoencoder_gmm_fd001_improved3.py
```

### 3. Zaženi Dashboard

```bash
cd ..
py -3.14 -m streamlit run Streamlit_dashboard_improved.py
```

### Konfiguracija (.env)

```
OPENAI_API_KEY=sk-...
TELEGRAM_BOT_TOKEN=...
TELEGRAM_CHAT_ID=...
```

---

## Dataset

**NASA CMAPSS FD001** — turbofan engine degradation dataset

- 100 train motorjev · 100 test motorjev
- 21 senzorjev · 1 operacijski pogoj · 1 tip okvare
- Vir: [NASA Prognostics Data Repository](https://www.nasa.gov/content/prognostics-center-of-excellence-data-set-repository)

---

## Metodološke opombe

- **Semi-supervised pristop:** AE encoder je unsupervised, downstream RUL regressor je supervised. To je representation learning, ne čisti unsupervised model.
- **Brez sequence leakage:** Sekvence so grajene znotraj motorjev — okno nikoli ne prečka meje med motorji.
- **Pošten ensemble benchmark:** Uteži določene na validation setu, test set uporabljen samo enkrat za finalno oceno.
- **HI validiran:** Pearsonova korelacija HI vs pravi RUL = 0.898 na train podatkih.

---

## Komercialna uporaba

Pipeline je zasnovan za prenos na realne industrijske podatke:

- **Elektro Maribor** — SCADA podatki transformatorjev (DGA, termične meritve)
- **Impol** — CNC stroji, kompresorji
- **Komunala Slovenska Bistrica** — črpalke, motorji

Arhitektura se prilagodi količini labelov:
- Brez labelov → samo HI monitoring in GMM stanja
- Z labeli → semi-supervised RUL napoved + ensemble

---

## Tehnologije

![Python](https://img.shields.io/badge/Python-3.14-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.11-orange)
![XGBoost](https://img.shields.io/badge/XGBoost-3.2-green)
![Streamlit](https://img.sssssssshields.io/badge/Streamlit-dashboard-red)

---

*Dan Golob · 2025 · Elektro Maribor · Slovenska Bistrica*
