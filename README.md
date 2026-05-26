# LQ45 Banking Stock Price Prediction: A Comparative Study of LSTM, GRU, and Bi-LSTM

This repository contains the source code and experimental results for a comparative study analyzing three Deep Learning architectures—**Long Short-Term Memory (LSTM)**, **Gated Recurrent Unit (GRU)**, and **Bidirectional LSTM (Bi-LSTM)**—in predicting the daily closing prices of major banking stocks in the LQ45 index of the Indonesia Stock Exchange (IDX).

The target tickers under study are:
* **BBCA.JK** (PT Bank Central Asia Tbk)
* **BMRI.JK** (PT Bank Mandiri (Persero) Tbk)
* **BBRI.JK** (PT Bank Rakyat Indonesia (Persero) Tbk)
* **BBNI.JK** (PT Bank Negara Indonesia (Persero) Tbk)

---

## 📂 Repository Structure

```text
project/
├── config.py           # Centralized configuration and hyperparameter settings
├── preprocessing.py    # yfinance downloader, chronological data split, sliding window sequences
├── model.py            # Model definitions (LSTM, GRU, Bi-LSTM) and compile/training loops
├── evaluation.py       # Performance metrics calculation (MAE, RMSE, MAPE) and visualizations
├── main.py             # Main pipeline orchestrator entry point
├── LICENSE             # MIT License file
├── .gitignore          # Git exclusion rules
├── saved_models/       # Trained model files (locally generated, ignored by Git)
└── outputs/            # Experimental outputs directory (locally generated, ignored by Git)
    ├── figures/        # High-resolution (300 DPI) plots (.png)
    └── tables/         # Evaluated metrics table (.csv)
```

---

## ⚙️ Model Architecture & Hyperparameters

To ensure a fair and consistent comparison, all models are built using identical hyperparameter and preprocessing settings:

### Network Architecture
| Component | LSTM | GRU | Bi-LSTM |
|---|---|---|---|
| **Layer 1** | LSTM (50 units) | GRU (50 units) | Bidirectional(LSTM (50 units)) |
| **Dropout 1** | 0.2 | 0.2 | 0.2 |
| **Layer 2** | LSTM (50 units) | GRU (50 units) | Bidirectional(LSTM (50 units)) |
| **Dropout 2** | 0.2 | 0.2 | 0.2 |
| **Output** | Dense (1) | Dense (1) | Dense (1) |

### Training Configurations
* **Optimizer**: Adam (learning rate = 0.001)
* **Loss Function**: Mean Squared Error (MSE)
* **Batch Size**: 32
* **Maximum Epochs**: 100
* **Early Stopping**: Patience = 10 (monitoring validation loss, restoring best weights)
* **Validation Split**: 0.1 (from training set)
* **Lookback Window**: 60 days
* **Train/Test Split**: Chronological 80% training, 20% testing
* **Random Seed**: 42 (ensures reproducibility)

---

## 📈 Experimental Results

Below are the evaluation metrics computed on the test set (last 20% portion of chronological data) after performing an inverse-transform back to the original price scale. Bold text highlights the best-performing model (lowest MAPE) for each ticker:

| Ticker | Model | MAE | RMSE | MAPE (%) | Status |
|---|---|---|---|---|---|
| **BBCA.JK** | LSTM | 109.9572 | 137.5779 | 1.2367% | |
| **BBCA.JK** | **GRU** | **105.1851** | **132.3597** | **1.1834%** | **Best** |
| **BBCA.JK** | BiLSTM | 140.7305 | 170.1430 | 1.5754% | |
| **BMRI.JK** | LSTM | 90.4348 | 118.5401 | 1.7353% | |
| **BMRI.JK** | **GRU** | **82.8495** | **107.9021** | **1.5893%** | **Best** |
| **BMRI.JK** | BiLSTM | 117.7431 | 146.4189 | 2.2271% | |
| **BBRI.JK** | **LSTM** | **72.1682** | **92.4040** | **1.7523%** | **Best** |
| **BBRI.JK** | GRU | 85.9864 | 107.4911 | 2.0825% | |
| **BBRI.JK** | BiLSTM | 78.8680 | 98.9695 | 1.9094% | |
| **BBNI.JK** | LSTM | 73.9918 | 98.4410 | 1.7371% | |
| **BBNI.JK** | **GRU** | **62.4149** | **84.0900** | **1.4619%** | **Best** |
| **BBNI.JK** | BiLSTM | 83.4807 | 112.0771 | 1.9630% | |

### Key Findings
1. **GRU Superiority**: GRU outperformed the other models in 3 out of 4 banking tickers (BBCA, BMRI, and BBNI), yielding a MAPE as low as **1.1834%** for BBCA.JK.
2. **LSTM Performance**: LSTM was the most stable and accurate model for **BBRI.JK**, achieving a MAPE of **1.7523%**.
3. **Bi-LSTM Complexity**: Bi-LSTM generated higher errors across the board. This suggests that bidirectional structures might be prone to mild overfitting on simple univariate stock time series, especially given a standard 60-day lookback window.

---

## 🚀 Setup & Execution

### Prerequisites
Make sure you have Python 3.12+ installed. Install all the required packages via `pip`:

```bash
pip install yfinance pandas numpy scikit-learn tensorflow matplotlib tabulate
```

### Run the Pipeline
To download data, train all 12 model configurations, compute metrics, print the summary table, and save all visual charts, run the main orchestrator script:

```bash
python main.py
```

All plots will be generated and saved in `outputs/figures/`, and the summary table will be exported to `outputs/tables/metrics_all.csv`.

*Note: Both `saved_models/` and `outputs/` folders are ignored by Git to keep the repository clean. They will be generated automatically in your local directory upon running the pipeline.*

---

## ⚖️ License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
