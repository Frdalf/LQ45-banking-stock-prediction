# Tugas: Komparasi LSTM, GRU, dan Bi-LSTM untuk Prediksi Harga Saham Sektor Perbankan LQ45

## Konteks
Penelitian ini adalah paper ilmiah yang akan dipublikasikan di jurnal JOIV (Sinta 2).
Tujuan utama: membandingkan performa tiga arsitektur deep learning (LSTM, GRU, Bi-LSTM)
untuk memprediksi harga saham penutupan (Close) empat emiten perbankan pada indeks LQ45 BEI.
Semua output grafik dan tabel harus siap pakai untuk disisipkan ke paper ilmiah (resolusi tinggi, label jelas).

---

## Spesifikasi Penelitian

### Objek penelitian
- **Emiten**: BBCA.JK, BMRI.JK, BBRI.JK, BBNI.JK
- **Sektor**: Perbankan, Indeks LQ45, Bursa Efek Indonesia
- **Target prediksi**: Harga penutupan harian (Close price)
- **Periode data**: 1 Januari 2019 – 31 Desember 2024

### Arsitektur model
Ketiga model harus dibangun dengan arsitektur yang **setara dan adil (fair comparison)**:

| Komponen | LSTM | GRU | Bi-LSTM |
|---|---|---|---|
| Layer 1 | LSTM(50 units) | GRU(50 units) | Bidirectional(LSTM(50 units)) |
| Dropout 1 | 0.2 | 0.2 | 0.2 |
| Layer 2 | LSTM(50 units) | GRU(50 units) | Bidirectional(LSTM(50 units)) |
| Dropout 2 | 0.2 | 0.2 | 0.2 |
| Output | Dense(1) | Dense(1) | Dense(1) |

### Hyperparameter (sama untuk semua model)
- Optimizer: Adam, learning rate = 0.001
- Loss function: Mean Squared Error (MSE)
- Batch size: 32
- Epochs: 100
- Early stopping: patience = 10, monitor = val_loss, restore_best_weights = True
- Validation split: 0.1 (dari data training)

### Preprocessing
- Fitur yang dipakai: kolom `Close` saja (univariate)
- Normalisasi: MinMaxScaler, range (0, 1) — fit HANYA pada data training, transform pada test
- Lookback window: 60 hari
- Split: 80% training, 20% testing — split kronologis (BUKAN random)
- Random seed: 42 (untuk reproducibility di semua library)

### Metrik evaluasi
Hitung untuk setiap kombinasi model × emiten:
- **MAE** — Mean Absolute Error
- **RMSE** — Root Mean Squared Error  
- **MAPE** — Mean Absolute Percentage Error (dalam %)

---

## Struktur File

```
project/
├── config.py           # Semua konfigurasi terpusat
├── preprocessing.py    # Download data, preprocessing, split
├── model.py            # Definisi dan training ketiga model
├── evaluation.py       # Kalkulasi metrik dan semua visualisasi
├── main.py             # Entry point, memanggil semua modul
├── outputs/
│   ├── figures/        # Semua grafik (.png, 300 DPI)
│   └── tables/         # Tabel hasil metrik (.csv)
└── saved_models/       # Model tersimpan per emiten per arsitektur
```

---

## Spesifikasi Per File

### `config.py`
Berisi semua konstanta yang mudah diubah tanpa menyentuh file lain:
```python
TICKERS = ['BBCA.JK', 'BMRI.JK', 'BBRI.JK', 'BBNI.JK']
START_DATE = '2019-01-01'
END_DATE   = '2024-12-31'
LOOKBACK   = 60
TRAIN_RATIO = 0.8
BATCH_SIZE  = 32
EPOCHS      = 100
PATIENCE    = 10
LEARNING_RATE = 0.001
DROPOUT     = 0.2
UNITS       = 50
RANDOM_SEED = 42
MODEL_NAMES = ['LSTM', 'GRU', 'BiLSTM']
OUTPUT_DIR  = 'outputs'
FIGURES_DIR = 'outputs/figures'
TABLES_DIR  = 'outputs/tables'
MODELS_DIR  = 'saved_models'
```

---

### `preprocessing.py`
Fungsi-fungsi berikut harus tersedia dan dapat diimport dari file lain:

#### `download_data(tickers, start, end) -> dict[str, pd.DataFrame]`
- Download via `yfinance.download()` per ticker
- Simpan kolom: Date, Open, High, Low, Close, Volume
- Handle missing values: forward fill, lalu drop jika masih ada
- Return: dict `{ticker: dataframe}`
- Cetak ringkasan: jumlah baris dan rentang tanggal per ticker

#### `preprocess(df, lookback, train_ratio) -> tuple`
- Input: DataFrame satu emiten (kolom Close)
- Normalisasi MinMaxScaler — fit pada train, transform pada train dan test
- Buat sliding window sequences: X shape = (samples, lookback, 1), y shape = (samples,)
- Split kronologis 80:20
- Return: `(X_train, y_train, X_test, y_test, scaler, train_size)`

#### `get_all_data(config) -> dict`
- Panggil `download_data` dan `preprocess` untuk semua ticker
- Return: dict `{ticker: {X_train, y_train, X_test, y_test, scaler, df_close}}`

---

### `model.py`
Fungsi-fungsi berikut harus tersedia:

#### `build_lstm(units, dropout, input_shape) -> tf.keras.Model`
- 2 layer LSTM dengan return_sequences=True pada layer pertama
- Dropout setelah tiap layer
- Dense(1) output

#### `build_gru(units, dropout, input_shape) -> tf.keras.Model`
- Struktur identik dengan LSTM tapi menggunakan layer GRU

#### `build_bilstm(units, dropout, input_shape) -> tf.keras.Model`
- 2 layer Bidirectional(LSTM) dengan return_sequences=True pada layer pertama
- Dropout setelah tiap layer
- Dense(1) output

#### `compile_and_train(model, X_train, y_train, config) -> tuple`
- Compile dengan Adam(lr) dan loss MSE
- Fit dengan EarlyStopping dan validation_split=0.1
- Return: `(trained_model, history)`

#### `train_all_models(all_data, config) -> dict`
- Loop semua ticker × semua model
- Panggil build + compile_and_train
- Simpan model ke `saved_models/{ticker}_{model_name}.keras`
- Return: `{ticker: {model_name: (model, history)}}`
- Cetak progress: "Training LSTM for BBCA.JK... done (epoch X)"

---

### `evaluation.py`
Fungsi-fungsi berikut harus tersedia:

#### `calculate_metrics(y_true, y_pred) -> dict`
- Inverse transform prediksi ke harga asli sebelum hitung metrik
- Return: `{'MAE': float, 'RMSE': float, 'MAPE': float}`
- MAPE dalam persen (%)

#### `evaluate_all(all_data, all_models, config) -> pd.DataFrame`
- Loop semua ticker × model, hitung metrik
- Return: DataFrame dengan kolom [Ticker, Model, MAE, RMSE, MAPE]
- Simpan ke `outputs/tables/metrics_all.csv`

#### `plot_actual_vs_predicted(ticker, model_name, y_true, y_pred, dates, config)`
- Grafik line: actual (biru) vs predicted (merah/oranye)
- Title: f"Actual vs Predicted — {ticker} ({model_name})"
- Label sumbu X: Tanggal, Y: Harga (IDR)
- Simpan: `outputs/figures/pred_{ticker}_{model_name}.png` — 300 DPI

#### `plot_loss_curve(ticker, model_name, history, config)`
- Grafik training loss vs validation loss per epoch
- Simpan: `outputs/figures/loss_{ticker}_{model_name}.png` — 300 DPI

#### `plot_comparison_bar(metrics_df, config)`
- Bar chart perbandingan MAPE ketiga model untuk semua emiten
- Grouped bar: X = emiten, grup = model (LSTM/GRU/BiLSTM)
- Tambahkan nilai MAPE di atas tiap bar
- Simpan: `outputs/figures/comparison_mape.png` — 300 DPI

#### `plot_stock_history(all_data, config)`
- Grafik harga historis Close keempat emiten dalam satu figure (2×2 subplot)
- Simpan: `outputs/figures/stock_history.png` — 300 DPI

#### `print_summary_table(metrics_df)`
- Cetak tabel metrik ke terminal dalam format rapi (gunakan tabulate)
- Highlight model terbaik (MAPE terendah) per emiten

---

### `main.py`
Entry point yang menjalankan pipeline lengkap secara berurutan:

```
1. Load config
2. Buat semua direktori output jika belum ada
3. Set random seed (numpy, tensorflow, random)
4. Download dan preprocessing data (preprocessing.py)
5. Plot stock history (evaluation.py)
6. Training semua model (model.py)
7. Evaluasi semua model (evaluation.py)
8. Generate semua grafik (evaluation.py)
9. Print summary table (evaluation.py)
10. Cetak pesan: "Selesai. Semua output tersimpan di folder outputs/"
```

Tambahkan timer: cetak total waktu eksekusi di akhir.

---

## Ketentuan Kode

### Umum
- Bahasa: Python 3.10+
- Semua file harus bisa dijalankan standalone maupun diimport
- Gunakan `if __name__ == '__main__':` pada setiap file kecuali config.py
- Komentar dalam **Bahasa Indonesia** untuk memudahkan penulisan metodologi paper

### Library yang digunakan
```
yfinance          # Download data saham
pandas            # Manipulasi data
numpy             # Operasi numerik
scikit-learn      # MinMaxScaler, metrik
tensorflow>=2.12  # Model LSTM, GRU, Bi-LSTM
matplotlib        # Semua visualisasi
tabulate          # Print tabel terminal
```

### Reproducibility
Set seed di awal `main.py`:
```python
import random, numpy as np, tensorflow as tf
random.seed(42)
np.random.seed(42)
tf.random.set_seed(42)
```

### Error handling
- Jika download data gagal untuk satu ticker: cetak warning, skip ticker tersebut, lanjut ke berikutnya
- Jika early stopping aktif: cetak "Early stopping pada epoch X untuk {ticker} {model}"
- Jangan gunakan bare `except:` — selalu tangkap exception spesifik

### Output grafik
- Style: `plt.style.use('seaborn-v0_8-whitegrid')` atau `'bmh'`
- Figure size default: (12, 5) untuk grafik single, (14, 10) untuk subplot 2×2
- DPI: 300 untuk semua `savefig()`
- Selalu `plt.close()` setelah savefig untuk hemat memori
- Font size: title=14, label=11, tick=9

### Tabel CSV output
`metrics_all.csv` harus berisi:
```
Ticker, Model, MAE, RMSE, MAPE
BBCA.JK, LSTM, 125.32, 180.45, 1.23
BBCA.JK, GRU, 118.21, 165.33, 1.15
...
```
Angka dibulatkan 4 desimal.

---

## Output yang Diharapkan

### Grafik (12 file + 2 bonus)
| File | Deskripsi |
|---|---|
| `stock_history.png` | Harga historis 4 emiten (2×2 subplot) |
| `pred_BBCA.JK_LSTM.png` | Actual vs Predicted BBCA — LSTM |
| `pred_BBCA.JK_GRU.png` | Actual vs Predicted BBCA — GRU |
| `pred_BBCA.JK_BiLSTM.png` | Actual vs Predicted BBCA — BiLSTM |
| `pred_BMRI.JK_*.png` | (×3, sama untuk BMRI) |
| `pred_BBRI.JK_*.png` | (×3, sama untuk BBRI) |
| `pred_BBNI.JK_*.png` | (×3, sama untuk BBNI) |
| `loss_*.png` | Loss curve per emiten per model (12 file) |
| `comparison_mape.png` | Grouped bar chart MAPE semua emiten × model |

### Tabel
| File | Deskripsi |
|---|---|
| `metrics_all.csv` | Semua hasil MAE, RMSE, MAPE |

---

## Catatan untuk Paper

Semua angka dari `metrics_all.csv` langsung dipakai untuk:
- Tabel 4.2 di paper (Performa model per arsitektur)
- Narasi di Discussion (model terbaik, analisis per emiten)

Semua grafik dari `outputs/figures/` langsung dipakai untuk:
- Gambar 4.1: `stock_history.png`
- Gambar 4.3: `pred_*.png` model terbaik per emiten
- Gambar 4.4: `loss_*.png`
- Gambar 4.5: `comparison_mape.png`
