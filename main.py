# main.py
# Entry point utama untuk menjalankan seluruh pipeline perbandingan model LSTM, GRU, dan Bi-LSTM

import os
import time
import random
import numpy as np
import tensorflow as tf

# Impor modul proyek
import config
import preprocessing
import model
import evaluation

def main():
    # Catat waktu awal eksekusi
    start_time = time.time()
    
    print("="*80)
    print(" PIPELINE KOMPARASI LSTM, GRU, DAN BI-LSTM UNTUK PREDIKSI HARGA SAHAM BANK LQ45")
    print("="*80)
    
    # 1. & 2. Buat semua direktori output jika belum ada
    print("\n[Langkah 1 & 2] Menyiapkan folder penyimpanan output dan model...")
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    os.makedirs(config.FIGURES_DIR, exist_ok=True)
    os.makedirs(config.TABLES_DIR, exist_ok=True)
    os.makedirs(config.MODELS_DIR, exist_ok=True)
    print("Folder-folder sukses disiapkan.")
    
    # 3. Set random seed (reproducibility)
    print("\n[Langkah 3] Mengatur random seed untuk reproducibility...")
    random.seed(config.RANDOM_SEED)
    np.random.seed(config.RANDOM_SEED)
    tf.random.set_seed(config.RANDOM_SEED)
    print(f"Seed diatur ke: {config.RANDOM_SEED}")
    
    # 4. Download dan preprocessing data
    print("\n[Langkah 4] Mengunduh data historis dan melakukan preprocessing...")
    all_data = preprocessing.get_all_data(config)
    
    # Jika tidak ada data saham yang berhasil diunduh, hentikan proses
    if not all_data:
        print("Error: Tidak ada data emiten yang berhasil diproses. Program dihentikan.")
        return
        
    # 5. Plot stock history
    print("\n[Langkah 5] Membuat grafik tren harga penutupan historis emiten...")
    evaluation.plot_stock_history(all_data, config)
    
    # 6. Training semua model
    print("\n[Langkah 6] Memulai proses training semua arsitektur model (LSTM, GRU, Bi-LSTM) untuk tiap emiten...")
    print("Proses ini membutuhkan waktu beberapa menit tergantung performa sistem.")
    all_models = model.train_all_models(all_data, config)
    
    # 7. Evaluasi semua model
    print("\n[Langkah 7] Melakukan evaluasi model dan menghitung metrik performa...")
    metrics_df = evaluation.evaluate_all(all_data, all_models, config)
    
    # 8. Generate semua grafik
    print("\n[Langkah 8] Menghasilkan grafik perbandingan prediksi vs aktual dan grafik loss curve...")
    for ticker, data in all_data.items():
        X_test = data['X_test']
        y_test = data['y_test']
        scaler = data['scaler']
        df_close = data['df_close']
        
        # Tentukan rentang tanggal untuk data test (20% data teratas)
        dates_test = df_close.index[-len(y_test):]
        
        # Inverse transform nilai y_test aktual ke harga asli
        y_test_orig = scaler.inverse_transform(y_test.reshape(-1, 1)).flatten()
        
        for model_name in config.MODEL_NAMES:
            trained_model, history = all_models[ticker][model_name]
            
            # Prediksi dengan model
            y_pred_scaled = trained_model.predict(X_test, verbose=0).flatten()
            y_pred_orig = scaler.inverse_transform(y_pred_scaled.reshape(-1, 1)).flatten()
            
            # Plot harga aktual vs prediksi
            evaluation.plot_actual_vs_predicted(
                ticker, model_name, y_test_orig, y_pred_orig, dates_test, config
            )
            
            # Plot kurva loss training vs validation
            evaluation.plot_loss_curve(ticker, model_name, history, config)
            
    # Plot grouped bar chart komparasi MAPE
    evaluation.plot_comparison_bar(metrics_df, config)
    
    # 9. Print summary table
    print("\n[Langkah 9] Menampilkan ringkasan metrik performa di terminal...")
    evaluation.print_summary_table(metrics_df)
    
    # 10. Cetak pesan selesai dan hitung total waktu
    elapsed_time = time.time() - start_time
    minutes = int(elapsed_time // 60)
    seconds = int(elapsed_time % 60)
    
    print("\n[Langkah 10] Selesai. Semua output tersimpan di folder outputs/")
    print(f"Total waktu eksekusi: {minutes} menit {seconds} detik ({elapsed_time:.2f} detik)")
    print("="*80)

if __name__ == '__main__':
    main()
