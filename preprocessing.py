# preprocessing.py
# Modul untuk mengunduh, membersihkan, dan memproses data historis saham

import yfinance as yf
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import config

def download_data(tickers, start, end) -> dict[str, pd.DataFrame]:
    """
    Mengunduh data saham historis via yfinance untuk setiap ticker.
    Menangani missing values dengan forward fill dan drop.
    """
    data_dict = {}
    for ticker in tickers:
        print(f"Mengunduh data untuk {ticker}...")
        try:
            # Unduh data saham
            df = yf.download(ticker, start=start, end=end)
            if df.empty:
                print(f"Warning: Data kosong untuk {ticker}. Dilewati.")
                continue
            
            # Format kolom (yfinance terkadang mengembalikan MultiIndex untuk kolom jika single ticker)
            # Kita pastikan kolomnya sederhana
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
                
            # Pastikan kolom-kolom penting ada
            required_cols = ['Open', 'High', 'Low', 'Close', 'Volume']
            df = df[required_cols]
            
            # Mengatasi missing values
            df = df.ffill().dropna()
            
            # Urutkan berdasarkan tanggal (indeks)
            df = df.sort_index()
            
            data_dict[ticker] = df
            
            # Cetak ringkasan data
            min_date = df.index.min().strftime('%Y-%m-%d')
            max_date = df.index.max().strftime('%Y-%m-%d')
            print(f"Sukses mengunduh {ticker}: {len(df)} baris data ({min_date} hingga {max_date})")
            
        except Exception as e:
            print(f"Warning: Gagal mengunduh {ticker} karena error: {str(e)}. Dilewati.")
            
    return data_dict

def preprocess(df, lookback, train_ratio) -> tuple:
    """
    Melakukan normalisasi MinMaxScaler dan membagi data menjadi
    sequence input (X) dan target (y) menggunakan pembagian kronologis 80:20.
    """
    # Pastikan data terurut kronologis
    df = df.sort_index()
    close_prices = df['Close'].values.reshape(-1, 1)
    N = len(close_prices)
    
    # Hitung batas pembagian data train dan test
    train_size = int(N * train_ratio)
    
    # Inisialisasi MinMaxScaler
    scaler = MinMaxScaler(feature_range=(0, 1))
    
    # FIT scaler HANYA pada data training untuk menghindari data leakage
    scaler.fit(close_prices[:train_size])
    
    # Transform seluruh data
    scaled_prices = scaler.transform(close_prices)
    
    # Membuat sliding window sequence untuk data training
    X_train, y_train = [], []
    for i in range(lookback, train_size):
        X_train.append(scaled_prices[i - lookback:i])
        y_train.append(scaled_prices[i, 0])
        
    # Membuat sliding window sequence untuk data testing
    # Data test mengambil window lookback dari akhir data training agar tidak kehilangan data di awal test
    X_test, y_test = [], []
    for i in range(train_size, N):
        X_test.append(scaled_prices[i - lookback:i])
        y_test.append(scaled_prices[i, 0])
        
    # Konversi ke numpy array
    X_train = np.array(X_train)
    y_train = np.array(y_train)
    X_test = np.array(X_test)
    y_test = np.array(y_test)
    
    return X_train, y_train, X_test, y_test, scaler, train_size

def get_all_data(cfg) -> dict:
    """
    Pipeline preprocessing lengkap untuk mengunduh dan memproses seluruh ticker di konfigurasi.
    """
    raw_data = download_data(cfg.TICKERS, cfg.START_DATE, cfg.END_DATE)
    processed_data = {}
    
    for ticker, df in raw_data.items():
        print(f"Memproses data (preprocessing) untuk {ticker}...")
        X_train, y_train, X_test, y_test, scaler, train_size = preprocess(
            df, cfg.LOOKBACK, cfg.TRAIN_RATIO
        )
        
        # Simpan hasil preprocessing dan data harga Close asli (df_close) untuk keperluan plotting
        processed_data[ticker] = {
            'X_train': X_train,
            'y_train': y_train,
            'X_test': X_test,
            'y_test': y_test,
            'scaler': scaler,
            'df_close': df['Close']
        }
        
    return processed_data

if __name__ == '__main__':
    # Unit test sederhana untuk memastikan file berjalan dengan benar secara independen
    print("Menjalankan pengujian modular preprocessing.py...")
    test_data = get_all_data(config)
    for ticker, data in test_data.items():
        print(f"\nTicker: {ticker}")
        print(f"Shape X_train: {data['X_train'].shape}")
        print(f"Shape y_train: {data['y_train'].shape}")
        print(f"Shape X_test: {data['X_test'].shape}")
        print(f"Shape y_test: {data['y_test'].shape}")
        print(f"Jumlah baris df_close asli: {len(data['df_close'])}")
