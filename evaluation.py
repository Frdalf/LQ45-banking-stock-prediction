# evaluation.py
# Modul untuk menghitung metrik performa model, visualisasi hasil prediksi, loss, dan komparasi model

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tabulate import tabulate
import config

def calculate_metrics(y_true, y_pred) -> dict:
    """
    Menghitung metrik performa: MAE, RMSE, dan MAPE.
    Catatan: y_true dan y_pred harus sudah di-inverse transform ke skala harga asli.
    """
    # Pastikan data berupa 1D array
    y_true = np.array(y_true).flatten()
    y_pred = np.array(y_pred).flatten()
    
    # Perhitungan MAE
    mae = np.mean(np.abs(y_true - y_pred))
    
    # Perhitungan RMSE
    rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))
    
    # Perhitungan MAPE (Mean Absolute Percentage Error) dalam persen
    # Menggunakan clip pada pembagi untuk mencegah pembagian dengan nol
    mape = np.mean(np.abs((y_true - y_pred) / np.clip(y_true, 1e-8, None))) * 100
    
    return {
        'MAE': round(float(mae), 4),
        'RMSE': round(float(rmse), 4),
        'MAPE': round(float(mape), 4)
    }

def evaluate_all(all_data, all_models, cfg) -> pd.DataFrame:
    """
    Melakukan loop evaluasi terhadap semua emiten dan model,
    menghitung metrik, dan menyimpan hasilnya ke format CSV.
    """
    os.makedirs(cfg.TABLES_DIR, exist_ok=True)
    rows = []
    
    for ticker, data in all_data.items():
        X_test = data['X_test']
        y_test = data['y_test']
        scaler = data['scaler']
        
        # Ambil harga Close asli untuk y_test
        y_test_orig = scaler.inverse_transform(y_test.reshape(-1, 1)).flatten()
        
        for model_name in cfg.MODEL_NAMES:
            model = all_models[ticker][model_name][0]  # Tuple format: (model, history)
            
            # Prediksi dengan model
            y_pred_scaled = model.predict(X_test, verbose=0).flatten()
            
            # Inverse transform harga hasil prediksi ke skala asli
            y_pred_orig = scaler.inverse_transform(y_pred_scaled.reshape(-1, 1)).flatten()
            
            # Hitung metrik performa
            metrics = calculate_metrics(y_test_orig, y_pred_orig)
            
            rows.append({
                'Ticker': ticker,
                'Model': model_name,
                'MAE': metrics['MAE'],
                'RMSE': metrics['RMSE'],
                'MAPE': metrics['MAPE']
            })
            
    df_metrics = pd.DataFrame(rows)
    
    # Simpan hasil metrik ke CSV
    csv_path = os.path.join(cfg.TABLES_DIR, 'metrics_all.csv')
    df_metrics.to_csv(csv_path, index=False)
    print(f"Hasil evaluasi semua model sukses disimpan ke: {csv_path}")
    
    return df_metrics

def plot_actual_vs_predicted(ticker, model_name, y_true, y_pred, dates, cfg):
    """
    Membuat grafik perbandingan harga aktual vs harga prediksi.
    """
    try:
        plt.style.use('seaborn-v0_8-whitegrid')
    except:
        plt.style.use('bmh')
        
    plt.figure(figsize=(12, 5))
    
    plt.plot(dates, y_true, label='Aktual (Harga Asli)', color='#1e293b', linewidth=1.5)
    plt.plot(dates, y_pred, label=f'Prediksi ({model_name})', color='#f43f5e', linewidth=1.5, linestyle='--')
    
    plt.title(f"Perbandingan Harga Aktual vs Prediksi — {ticker} ({model_name})", fontsize=14, fontweight='bold', pad=15)
    plt.xlabel("Tanggal", fontsize=11, labelpad=10)
    plt.ylabel("Harga (IDR)", fontsize=11, labelpad=10)
    
    plt.tick_params(axis='both', labelsize=9)
    plt.xticks(rotation=15)
    
    plt.legend(fontsize=10, loc='best')
    plt.tight_layout()
    
    os.makedirs(cfg.FIGURES_DIR, exist_ok=True)
    fig_path = os.path.join(cfg.FIGURES_DIR, f"pred_{ticker}_{model_name}.png")
    plt.savefig(fig_path, dpi=300)
    plt.close()
    print(f"Grafik prediksi disimpan ke: {fig_path}")

def plot_loss_curve(ticker, model_name, history, cfg):
    """
    Membuat grafik loss curve pelatihan vs validasi per epoch.
    """
    try:
        plt.style.use('seaborn-v0_8-whitegrid')
    except:
        plt.style.use('bmh')
        
    plt.figure(figsize=(12, 5))
    
    # Ekstrak loss history
    if hasattr(history, 'history'):
        hist_dict = history.history
    else:
        hist_dict = history
        
    epochs = range(1, len(hist_dict['loss']) + 1)
    
    plt.plot(epochs, hist_dict['loss'], label='Training Loss', color='#0f766e', linewidth=1.5)
    if 'val_loss' in hist_dict:
        plt.plot(epochs, hist_dict['val_loss'], label='Validation Loss', color='#be123c', linewidth=1.5, linestyle='--')
        
    plt.title(f"Grafik Loss Curve — {ticker} ({model_name})", fontsize=14, fontweight='bold', pad=15)
    plt.xlabel("Epoch", fontsize=11, labelpad=10)
    plt.ylabel("Loss (MSE)", fontsize=11, labelpad=10)
    plt.tick_params(axis='both', labelsize=9)
    
    plt.legend(fontsize=10, loc='best')
    plt.tight_layout()
    
    os.makedirs(cfg.FIGURES_DIR, exist_ok=True)
    fig_path = os.path.join(cfg.FIGURES_DIR, f"loss_{ticker}_{model_name}.png")
    plt.savefig(fig_path, dpi=300)
    plt.close()
    print(f"Grafik loss curve disimpan ke: {fig_path}")

def plot_comparison_bar(metrics_df, cfg):
    """
    Membuat grouped bar chart perbandingan nilai MAPE dari ketiga arsitektur model untuk seluruh emiten.
    """
    try:
        plt.style.use('seaborn-v0_8-whitegrid')
    except:
        plt.style.use('bmh')
        
    fig, ax = plt.subplots(figsize=(12, 6))
    
    tickers = cfg.TICKERS
    models = cfg.MODEL_NAMES
    
    x = np.arange(len(tickers))
    width = 0.25
    
    # Palet warna modern & harmonis
    colors = {
        'LSTM': '#2563eb',    # Indigo/Blue
        'GRU': '#0d9488',     # Teal
        'BiLSTM': '#db2777'   # Magenta
    }
    
    for i, model in enumerate(models):
        model_df = metrics_df[metrics_df['Model'] == model]
        mape_values = []
        for ticker in tickers:
            val = model_df[model_df['Ticker'] == ticker]['MAPE'].values
            if len(val) > 0:
                mape_values.append(val[0])
            else:
                mape_values.append(0.0)
                
        pos = x + (i - len(models)/2 + 0.5) * width
        bars = ax.bar(pos, mape_values, width, label=model, color=colors.get(model, '#71717a'))
        
        # Tampilkan nilai MAPE persis di atas setiap batang bar
        for bar in bars:
            height = bar.get_height()
            ax.annotate(f'{height:.2f}%',
                        xy=(bar.get_x() + bar.get_width() / 2, height),
                        xytext=(0, 3),  # 3 points vertical offset
                        textcoords="offset points",
                        ha='center', va='bottom', fontsize=8.5, fontweight='bold')
                        
    ax.set_title("Perbandingan MAPE (%) Antar Arsitektur Model dan Emiten", fontsize=14, fontweight='bold', pad=20)
    ax.set_xlabel("Emiten Perbankan LQ45", fontsize=11, labelpad=10)
    ax.set_ylabel("Mean Absolute Percentage Error (MAPE %)", fontsize=11, labelpad=10)
    ax.set_xticks(x)
    ax.set_xticklabels(tickers, fontsize=10)
    ax.tick_params(axis='both', labelsize=9)
    ax.legend(fontsize=10, loc='best', frameon=True)
    
    plt.tight_layout()
    
    os.makedirs(cfg.FIGURES_DIR, exist_ok=True)
    fig_path = os.path.join(cfg.FIGURES_DIR, 'comparison_mape.png')
    plt.savefig(fig_path, dpi=300)
    plt.close()
    print(f"Grafik perbandingan MAPE disimpan ke: {fig_path}")

def plot_stock_history(all_data, cfg):
    """
    Membuat grafik tren harga Close historis gabungan dari keempat emiten bank dalam bentuk 2x2 subplot.
    """
    try:
        plt.style.use('seaborn-v0_8-whitegrid')
    except:
        plt.style.use('bmh')
        
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()
    
    line_colors = ['#1e3a8a', '#0f766e', '#b91c1c', '#6d28d9']
    
    for i, ticker in enumerate(cfg.TICKERS):
        if ticker in all_data:
            df_close = all_data[ticker]['df_close']
            ax = axes[i]
            
            ax.plot(df_close.index, df_close.values, color=line_colors[i % len(line_colors)], linewidth=1.5)
            ax.set_title(f"Tren Harga Penutupan Historis {ticker} (2019-2024)", fontsize=12, fontweight='bold')
            ax.set_xlabel("Tanggal", fontsize=10)
            ax.set_ylabel("Harga Close (IDR)", fontsize=10)
            ax.tick_params(axis='both', labelsize=9)
            ax.tick_params(axis='x', labelrotation=15)
        else:
            axes[i].text(0.5, 0.5, f"Data {ticker} Tidak Ditemukan", ha='center', va='center', fontsize=12)
            
    plt.suptitle("Tren Harga Penutupan Historis Emiten Perbankan LQ45", fontsize=16, fontweight='bold', y=0.98)
    plt.tight_layout()
    
    os.makedirs(cfg.FIGURES_DIR, exist_ok=True)
    fig_path = os.path.join(cfg.FIGURES_DIR, 'stock_history.png')
    plt.savefig(fig_path, dpi=300)
    plt.close()
    print(f"Grafik riwayat saham disimpan ke: {fig_path}")

def print_summary_table(metrics_df):
    """
    Mencetak tabel performa model secara rapi ke terminal dengan highlight model terbaik (MAPE terendah).
    """
    df = metrics_df.copy()
    
    # Dapatkan baris indeks model terbaik (MAPE terkecil) per emiten
    best_indices = {}
    for ticker in df['Ticker'].unique():
        ticker_df = df[df['Ticker'] == ticker]
        best_idx = ticker_df['MAPE'].idxmin()
        best_indices[ticker] = best_idx
        
    table_data = []
    for idx, row in df.iterrows():
        ticker = row['Ticker']
        model = row['Model']
        mae = f"{row['MAE']:.4f}"
        rmse = f"{row['RMSE']:.4f}"
        mape = f"{row['MAPE']:.4f}%"
        
        # ANSI Escape Codes untuk mewarnai teks di terminal
        GREEN = '\033[92m'
        BOLD = '\033[1m'
        END = '\033[0m'
        
        if idx == best_indices[ticker]:
            # Tandai dengan teks (Terbaik) dan warna hijau tebal di terminal
            ticker_str = f"{BOLD}{GREEN}{ticker}{END}"
            model_str = f"{BOLD}{GREEN}{model} (Terbaik){END}"
            mae_str = f"{BOLD}{GREEN}{mae}{END}"
            rmse_str = f"{BOLD}{GREEN}{rmse}{END}"
            mape_str = f"{BOLD}{GREEN}{mape}{END}"
        else:
            ticker_str = ticker
            model_str = model
            mae_str = mae
            rmse_str = rmse
            mape_str = mape
            
        table_data.append([ticker_str, model_str, mae_str, rmse_str, mape_str])
        
    headers = ["Ticker", "Model", "MAE", "RMSE", "MAPE (%)"]
    print("\n" + "="*70)
    print("        RINGKASAN METRIK EVALUASI MODEL PREDIKSI SAHAM LQ45")
    print("="*70)
    print(tabulate(table_data, headers=headers, tablefmt="grid"))
    print("Catatan: Model terbaik (MAPE terendah) di-highlight warna hijau per emiten.\n")

if __name__ == '__main__':
    # Unit test sederhana
    print("Menjalankan pengujian modular evaluation.py...")
    
    # Dummy data
    y_true_dummy = np.array([1000.0, 1010.0, 1020.0, 1030.0, 1040.0])
    y_pred_dummy = np.array([990.0, 1012.0, 1025.0, 1015.0, 1044.0])
    
    metrics = calculate_metrics(y_true_dummy, y_pred_dummy)
    print(f"Hasil Metrik Dummy: {metrics}")
    
    # Buat dummy DataFrame untuk testing comparison plot dan print table
    dummy_df = pd.DataFrame([
        {'Ticker': 'BBCA.JK', 'Model': 'LSTM', 'MAE': 10.0, 'RMSE': 12.0, 'MAPE': 1.1},
        {'Ticker': 'BBCA.JK', 'Model': 'GRU', 'MAE': 8.0, 'RMSE': 9.5, 'MAPE': 0.95},
        {'Ticker': 'BBCA.JK', 'Model': 'BiLSTM', 'MAE': 11.0, 'RMSE': 13.0, 'MAPE': 1.25},
        {'Ticker': 'BMRI.JK', 'Model': 'LSTM', 'MAE': 25.0, 'RMSE': 30.0, 'MAPE': 1.5},
        {'Ticker': 'BMRI.JK', 'Model': 'GRU', 'MAE': 20.0, 'RMSE': 24.0, 'MAPE': 1.2},
        {'Ticker': 'BMRI.JK', 'Model': 'BiLSTM', 'MAE': 18.0, 'RMSE': 22.0, 'MAPE': 1.1}
    ])
    
    print("\nMenampilkan tabel dummy:")
    print_summary_table(dummy_df)
    print("Selesai pengetesan evaluation.py.")
