# config.py
# File konfigurasi terpusat untuk menyimpan semua konstanta dan parameter model

# Daftar emiten perbankan LQ45 yang diteliti
TICKERS = ['BBCA.JK', 'BMRI.JK', 'BBRI.JK', 'BBNI.JK']

# Periode pengambilan data saham
START_DATE = '2019-01-01'
END_DATE   = '2024-12-31'

# Parameter sliding window (lookback period dalam hari)
LOOKBACK   = 60

# Rasio pembagian data training (80% training, 20% testing)
TRAIN_RATIO = 0.8

# Hyperparameter model deep learning
BATCH_SIZE  = 32
EPOCHS      = 100
PATIENCE    = 10  # Batas epoch tanpa perbaikan val_loss untuk Early Stopping
LEARNING_RATE = 0.001
DROPOUT     = 0.2
UNITS       = 50  # Jumlah unit/neuron di layer RNN (LSTM/GRU)
RANDOM_SEED = 42  # Seed untuk menjamin konsistensi hasil (reproducibility)

# Nama-nama arsitektur model yang dibandingkan
MODEL_NAMES = ['LSTM', 'GRU', 'BiLSTM']

# Lokasi direktori penyimpanan output dan model
import os
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR  = os.path.join(BASE_DIR, 'outputs')
FIGURES_DIR = os.path.join(OUTPUT_DIR, 'figures')
TABLES_DIR  = os.path.join(OUTPUT_DIR, 'tables')
MODELS_DIR  = os.path.join(BASE_DIR, 'saved_models')
