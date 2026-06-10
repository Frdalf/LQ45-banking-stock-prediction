"""
flowchart.py
Membuat Fig. 1 — Research Methodology Flowchart
Paper: LSTM, GRU, and Bi-LSTM Comparison for LQ45 Banking Sector Stock Price Prediction
Output: outputs/figures/fig1_methodology_flowchart.png (300 DPI)
"""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import os

os.makedirs('Code/outputs/figures', exist_ok=True)

# ── Warna ──────────────────────────────────────────────────────────────────────
C_DATA   = '#D6E4F0'   # biru muda  — tahap data
C_PREP   = '#D5E8D4'   # hijau muda — preprocessing
C_MODEL  = '#FFF2CC'   # kuning     — model
C_EVAL   = '#F8CECC'   # merah muda — evaluasi
C_OUT    = '#E1D5E7'   # ungu muda  — output
C_BORDER = '#4A4A4A'
C_ARROW  = '#555555'
C_START  = '#2C3E50'   # kotak start/end

fig, ax = plt.subplots(figsize=(7, 13))
ax.set_xlim(0, 7)
ax.set_ylim(0, 13)
ax.axis('off')

# ── Helper functions ───────────────────────────────────────────────────────────

def rounded_box(ax, x, y, w, h, color, text, fontsize=9,
                bold=False, border=C_BORDER, radius=0.25):
    box = FancyBboxPatch((x - w/2, y - h/2), w, h,
                         boxstyle=f"round,pad=0,rounding_size={radius}",
                         linewidth=1, edgecolor=border, facecolor=color)
    ax.add_patch(box)
    weight = 'bold' if bold else 'normal'
    ax.text(x, y, text, ha='center', va='center',
            fontsize=fontsize, fontweight=weight, color='#1a1a1a',
            wrap=True, multialignment='center')

def dark_box(ax, x, y, w, h, text, fontsize=9.5):
    """Kotak gelap untuk Start / End"""
    box = FancyBboxPatch((x - w/2, y - h/2), w, h,
                         boxstyle="round,pad=0,rounding_size=0.3",
                         linewidth=1.2, edgecolor='#1a1a1a', facecolor=C_START)
    ax.add_patch(box)
    ax.text(x, y, text, ha='center', va='center',
            fontsize=fontsize, fontweight='bold', color='white')

def diamond(ax, x, y, w, h, text, fontsize=8.5):
    """Kotak keputusan / branching (bentuk diamond)"""
    dx, dy = w/2, h/2
    pts = [(x, y+dy), (x+dx, y), (x, y-dy), (x-dx, y)]
    diamond_patch = plt.Polygon(pts, closed=True,
                                linewidth=1, edgecolor=C_BORDER,
                                facecolor='#FCE4D6')
    ax.add_patch(diamond_patch)
    ax.text(x, y, text, ha='center', va='center',
            fontsize=fontsize, fontweight='normal', color='#1a1a1a',
            multialignment='center')

def arrow(ax, x1, y1, x2, y2):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle='->', color=C_ARROW,
                                lw=1.4, connectionstyle='arc3,rad=0'))

def side_label(ax, x, y, text, color='#555555'):
    ax.text(x, y, text, ha='left', va='center',
            fontsize=7.5, color=color, fontstyle='italic')

# ── Koordinat tengah ───────────────────────────────────────────────────────────
CX = 3.5   # center x
BW = 4.2   # box width standard
BH = 0.52  # box height standard

# ── BLOK: START ───────────────────────────────────────────────────────────────
dark_box(ax, CX, 12.4, 2.2, 0.5, 'START')

# ── BLOK 1: Data Collection ───────────────────────────────────────────────────
rounded_box(ax, CX, 11.55, BW, 0.62, C_DATA,
            'Data Collection\n'
            'BBCA · BMRI · BBRI · BBNI  |  Jan 2019 – Dec 2024\n'
            'Source: Yahoo Finance via yfinance library',
            fontsize=8)

# ── BLOK 2: Feature Selection ─────────────────────────────────────────────────
rounded_box(ax, CX, 10.65, BW, 0.52, C_DATA,
            'Feature Selection\nClose Price (univariate)', fontsize=8.5)

# ── BLOK 3: Normalization ─────────────────────────────────────────────────────
rounded_box(ax, CX, 9.80, BW, 0.52, C_PREP,
            'Normalization\nMin-Max Scaler  →  range [0, 1]', fontsize=8.5)

# ── BLOK 4: Sliding Window ────────────────────────────────────────────────────
rounded_box(ax, CX, 8.95, BW, 0.52, C_PREP,
            'Sliding Window Sequence\nLookback = 60 days  |  Input shape: (60, 1)',
            fontsize=8.5)

# ── BLOK 5: Train-Test Split ──────────────────────────────────────────────────
rounded_box(ax, CX, 8.10, BW, 0.52, C_PREP,
            'Train-Test Split  (Chronological)\nTrain 80%   |   Test 20%', fontsize=8.5)

# ── BLOK 6: Model Building (3 kolom) ─────────────────────────────────────────
# Label section
ax.text(CX, 7.42, 'Model Building & Training', ha='center', va='center',
        fontsize=8, color='#555', fontstyle='italic')

XL, XC, XR = 1.55, 3.5, 5.45   # x positions for 3 model boxes
MW, MH = 1.65, 0.52

rounded_box(ax, XL, 6.85, MW, MH, C_MODEL, 'LSTM\n2 Layers × 50 units', fontsize=8)
rounded_box(ax, XC, 6.85, MW, MH, C_MODEL, 'GRU\n2 Layers × 50 units',  fontsize=8)
rounded_box(ax, XR, 6.85, MW, MH, C_MODEL, 'Bi-LSTM\n2 Layers × 50 units', fontsize=8)

# Garis horizontal penghubung ke 3 kotak
ax.plot([XL, XR], [7.35, 7.35], color=C_ARROW, lw=1.2)
for xpos in [XL, XC, XR]:
    arrow(ax, xpos, 7.35, xpos, 7.12)

# ── BLOK 7: Hyperparameter sama ───────────────────────────────────────────────
rounded_box(ax, CX, 6.10, BW, 0.52, C_MODEL,
            'Optimizer: Adam (lr=0.001)  |  Loss: MSE\n'
            'Batch: 32  |  Max Epochs: 100  |  Early Stopping: patience=10',
            fontsize=8)

# ── BLOK 8: Prediction ────────────────────────────────────────────────────────
rounded_box(ax, CX, 5.25, BW, 0.52, C_MODEL,
            'Prediction on Test Data\nInverse Transform → actual IDR price', fontsize=8.5)

# ── BLOK 9: Evaluation Metrics ───────────────────────────────────────────────
rounded_box(ax, CX, 4.40, BW, 0.52, C_EVAL,
            'Model Evaluation\nMAE  |  RMSE  |  MAPE', fontsize=8.5)

# ── BLOK 10: Comparison ───────────────────────────────────────────────────────
rounded_box(ax, CX, 3.55, BW, 0.52, C_EVAL,
            'Performance Comparison\nLSTM  vs  GRU  vs  Bi-LSTM  per emiten', fontsize=8.5)

# ── BLOK 11: Best Model ───────────────────────────────────────────────────────
rounded_box(ax, CX, 2.70, BW, 0.52, C_OUT,
            'Best Model Determination\n(Lowest MAPE per emiten)', fontsize=8.5)

# ── BLOK 12: Results & Discussion ─────────────────────────────────────────────
rounded_box(ax, CX, 1.85, BW, 0.52, C_OUT,
            'Results & Discussion\nVisualization · Analysis · Conclusion', fontsize=8.5)

# ── BLOK: END ─────────────────────────────────────────────────────────────────
dark_box(ax, CX, 1.05, 2.2, 0.5, 'END')

# ── Semua panah vertikal utama ────────────────────────────────────────────────
waypoints = [
    (CX, 12.15, CX, 11.87),   # START → Data Collection
    (CX, 11.24, CX, 10.92),   # Data Collection → Feature Selection
    (CX, 10.39, CX, 10.07),   # Feature Selection → Normalization
    (CX, 9.54,  CX, 9.22),    # Normalization → Sliding Window
    (CX, 8.69,  CX, 8.37),    # Sliding Window → Train-Test Split
    (CX, 7.84,  CX, 7.35),    # Train-Test Split → (ke garis horizontal 3 model)
    (CX, 6.59,  CX, 6.37),    # 3 model → Hyperparameter
    (CX, 5.84,  CX, 5.52),    # Hyperparameter → Prediction
    (CX, 4.99,  CX, 4.67),    # Prediction → Evaluation
    (CX, 4.14,  CX, 3.82),    # Evaluation → Comparison
    (CX, 3.29,  CX, 2.97),    # Comparison → Best Model
    (CX, 2.44,  CX, 2.12),    # Best Model → Results
    (CX, 1.59,  CX, 1.30),    # Results → END
]
for x1, y1, x2, y2 in waypoints:
    arrow(ax, x1, y1, x2, y2)

# ── Label warna (legenda section) ────────────────────────────────────────────
legend_items = [
    (C_DATA,  'Data Collection'),
    (C_PREP,  'Preprocessing'),
    (C_MODEL, 'Model Development'),
    (C_EVAL,  'Evaluation'),
    (C_OUT,   'Output'),
]
patches = [mpatches.Patch(facecolor=c, edgecolor=C_BORDER, label=l)
           for c, l in legend_items]
ax.legend(handles=patches, loc='lower right', bbox_to_anchor=(1.0, 0.0),
          fontsize=7, framealpha=0.7, title='Phase', title_fontsize=7.5)

# ── Caption ───────────────────────────────────────────────────────────────────
ax.text(CX, 0.35, 'Fig. 1.  Research methodology flowchart',
        ha='center', va='center', fontsize=8.5, style='italic', color='#333')

plt.tight_layout(pad=0.3)
plt.savefig('Code/outputs/figures/fig1_methodology_flowchart.png',
            dpi=300, bbox_inches='tight', facecolor='white')
plt.close()
print("Flowchart berhasil disimpan: outputs/figures/fig1_methodology_flowchart.png")