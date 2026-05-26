# model.py
# Modul untuk mendefinisikan arsitektur model (LSTM, GRU, Bi-LSTM) dan proses pelatihan

import os
import tensorflow as tf
import numpy as np
import config

def build_lstm(units, dropout, input_shape) -> tf.keras.Model:
    """
    Membangun model LSTM dengan 2 layer LSTM dan Dropout.
    """
    model = tf.keras.Sequential([
        # Layer LSTM pertama (mengembalikan sequence)
        tf.keras.layers.LSTM(units, return_sequences=True, input_shape=input_shape),
        tf.keras.layers.Dropout(dropout),
        
        # Layer LSTM kedua
        tf.keras.layers.LSTM(units, return_sequences=False),
        tf.keras.layers.Dropout(dropout),
        
        # Output layer
        tf.keras.layers.Dense(1)
    ])
    return model

def build_gru(units, dropout, input_shape) -> tf.keras.Model:
    """
    Membangun model GRU dengan 2 layer GRU dan Dropout (struktur identik dengan LSTM).
    """
    model = tf.keras.Sequential([
        # Layer GRU pertama (mengembalikan sequence)
        tf.keras.layers.GRU(units, return_sequences=True, input_shape=input_shape),
        tf.keras.layers.Dropout(dropout),
        
        # Layer GRU kedua
        tf.keras.layers.GRU(units, return_sequences=False),
        tf.keras.layers.Dropout(dropout),
        
        # Output layer
        tf.keras.layers.Dense(1)
    ])
    return model

def build_bilstm(units, dropout, input_shape) -> tf.keras.Model:
    """
    Membangun model Bidirectional LSTM dengan 2 layer Bi-LSTM dan Dropout.
    """
    model = tf.keras.Sequential([
        # Layer Bi-LSTM pertama (mengembalikan sequence)
        tf.keras.layers.Bidirectional(
            tf.keras.layers.LSTM(units, return_sequences=True), 
            input_shape=input_shape
        ),
        tf.keras.layers.Dropout(dropout),
        
        # Layer Bi-LSTM kedua
        tf.keras.layers.Bidirectional(
            tf.keras.layers.LSTM(units, return_sequences=False)
        ),
        tf.keras.layers.Dropout(dropout),
        
        # Output layer
        tf.keras.layers.Dense(1)
    ])
    return model

def compile_and_train(model, X_train, y_train, cfg, ticker="Unknown", model_name="Unknown") -> tuple:
    """
    Mengompilasi dan melatih model dengan optimisasi Adam, loss MSE, dan Early Stopping.
    """
    # Compile model
    optimizer = tf.keras.optimizers.Adam(learning_rate=cfg.LEARNING_RATE)
    model.compile(optimizer=optimizer, loss='mean_squared_error')
    
    # Callback Early Stopping
    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor='val_loss',
        patience=cfg.PATIENCE,
        restore_best_weights=True
    )
    
    # Pelatihan model
    history = model.fit(
        X_train, y_train,
        batch_size=cfg.BATCH_SIZE,
        epochs=cfg.EPOCHS,
        validation_split=0.1,
        callbacks=[early_stopping],
        verbose=0
    )
    
    # Tangkap jika early stopping aktif dan cetak pesan
    if early_stopping.stopped_epoch > 0:
        # stopped_epoch bertipe 0-indexed, tambah 1 untuk mendapatkan epoch asli
        actual_epoch = early_stopping.stopped_epoch + 1
        print(f"Early stopping pada epoch {actual_epoch} untuk {ticker} {model_name}")
    else:
        actual_epoch = cfg.EPOCHS
        
    print(f"Training {model_name} for {ticker}... done (epoch {actual_epoch})")
    
    return model, history

def train_all_models(all_data, cfg) -> dict:
    """
    Melakukan training seluruh kombinasi ticker x model arsitektur.
    Menyimpan model terlatih ke direktori saved_models.
    """
    # Buat direktori penyimpanan model jika belum ada
    os.makedirs(cfg.MODELS_DIR, exist_ok=True)
    
    trained_results = {}
    
    for ticker, data in all_data.items():
        trained_results[ticker] = {}
        X_train = data['X_train']
        y_train = data['y_train']
        input_shape = (X_train.shape[1], X_train.shape[2])
        
        for model_name in cfg.MODEL_NAMES:
            # Pembangunan model sesuai jenis arsitektur
            if model_name == 'LSTM':
                model = build_lstm(cfg.UNITS, cfg.DROPOUT, input_shape)
            elif model_name == 'GRU':
                model = build_gru(cfg.UNITS, cfg.DROPOUT, input_shape)
            elif model_name == 'BiLSTM':
                model = build_bilstm(cfg.UNITS, cfg.DROPOUT, input_shape)
            else:
                raise ValueError(f"Model {model_name} tidak dikenali.")
                
            # Pelatihan model
            trained_model, history = compile_and_train(
                model, X_train, y_train, cfg, ticker=ticker, model_name=model_name
            )
            
            # Simpan model ke format .keras
            model_path = os.path.join(cfg.MODELS_DIR, f"{ticker}_{model_name}.keras")
            trained_model.save(model_path)
            
            trained_results[ticker][model_name] = (trained_model, history)
            
    return trained_results

if __name__ == '__main__':
    # Unit test sederhana
    print("Menjalankan pengujian modular model.py...")
    import numpy as np
    
    # Dummy data
    X_dummy = np.random.rand(100, 60, 1)
    y_dummy = np.random.rand(100)
    
    class DummyConfig:
        BATCH_SIZE = 8
        EPOCHS = 2
        PATIENCE = 1
        LEARNING_RATE = 0.001
        DROPOUT = 0.2
        UNITS = 10
        MODEL_NAMES = ['LSTM', 'GRU', 'BiLSTM']
        MODELS_DIR = 'temp_models'
        
    cfg = DummyConfig()
    
    print("\n1. Test building LSTM...")
    m_lstm = build_lstm(cfg.UNITS, cfg.DROPOUT, (60, 1))
    print(m_lstm.summary())
    
    print("\n2. Test building GRU...")
    m_gru = build_gru(cfg.UNITS, cfg.DROPOUT, (60, 1))
    print(m_gru.summary())
    
    print("\n3. Test building BiLSTM...")
    m_bilstm = build_bilstm(cfg.UNITS, cfg.DROPOUT, (60, 1))
    print(m_bilstm.summary())
    
    print("\n4. Test training Dummy Model...")
    m_dummy, hist = compile_and_train(m_lstm, X_dummy, y_dummy, cfg, ticker="DUMMY", model_name="LSTM")
    
    # Hapus model dummy setelah ditest
    import shutil
    if os.path.exists('temp_models'):
        shutil.rmtree('temp_models')
    print("Selesai pengetesan model.py.")
