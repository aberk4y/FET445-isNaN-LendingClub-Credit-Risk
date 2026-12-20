"""
FET445 isNaN — Ortak grafik ayarları (sorumlu: Emrullah Yıldız).

Tüm notebook'lar aynı renkleri, yazı tiplerini ve kaydetme ayarlarını kullanır.
Sınıf renkleri her grafikte sabittir: Fully Paid = mavi, Charged Off = turuncu.
"""
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from src import config as C

# Renk paleti (renk körlüğüne uygun, doğrulanmış sıra)
BLUE = "#257de0"        # Fully Paid (0) / tek seri
ORANGE = "#f47230"      # Charged Off (1)
GRAY = "#666666"        # ikincil metin, referans çizgileri
INK = "#191919"         # ana metin
CLASS_COLORS = {0: BLUE, 1: ORANGE}
CLASS_LABELS = {0: "Fully Paid (0)", 1: "Charged Off (1)"}

# Korelasyon için ıraksak renk skalası: mavi (-1) -> gri (0) -> turuncu (+1)
DIVERGING = LinearSegmentedColormap.from_list("fet445_div", ["#1757ac", "#efefef", "#c4531a"])


def set_style():
    """Tüm grafikler için ortak matplotlib ayarları."""
    plt.rcParams.update({
        "figure.dpi": 100,
        "savefig.dpi": C.FIG_DPI,
        "savefig.bbox": "tight",
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.edgecolor": GRAY,
        "axes.labelcolor": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": "#e5e5e5",
        "grid.linewidth": 0.6,
        "xtick.color": GRAY,
        "ytick.color": GRAY,
        "legend.frameon": False,
    })


def save_fig(fig, name):
    """Grafiği results/figures/<name>.png olarak 300 DPI kaydeder ve yolunu döndürür."""
    C.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = C.FIGURES_DIR / f"{name}.png"
    fig.savefig(path)
    return path