"""Style graphique commun (matplotlib). Les données tracées sont toujours des
agrégats calculés par Spark puis rapatriés avec .collect()."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from retailrocket.config import FIGURES_DIR  # noqa: E402

TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
NEUTRAL = "#8c8c8c"
NEUTRAL_LIGHT = "#bdbdbd"
# Palette catégorielle validée (ordre fixe, jamais cyclé)
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
SEQ = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]

# Couleur attachée à chaque méthode (identité stable sur toutes les figures)
METHOD_COLORS = {
    "majority": NEUTRAL_LIGHT,
    "cart_rule": NEUTRAL,
    "logreg": SERIES[0],
    "rf": SERIES[1],
    "gbt": SERIES[2],
}
METHOD_LABELS = {
    "majority": "Baseline : classe majoritaire",
    "cart_rule": "Baseline : règle « ajout au panier »",
    "logreg": "Régression logistique",
    "rf": "Forêt aléatoire",
    "gbt": "Gradient-Boosted Trees",
}

plt.rcParams.update(
    {
        "figure.dpi": 110,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.labelcolor": TEXT_2,
        "axes.edgecolor": NEUTRAL_LIGHT,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": TEXT_2,
        "ytick.color": TEXT_2,
        "text.color": TEXT,
        "lines.linewidth": 2,
        "legend.frameon": False,
    }
)


def new_fig(w: float = 7, h: float = 4, **kw):
    """Figure matplotlib aux dimensions données (pouces), style du module appliqué."""
    return plt.subplots(figsize=(w, h), **kw)


def save(fig, name: str, directory: Path = FIGURES_DIR) -> Path:
    """Enregistre la figure en PNG (200 dpi) puis la ferme pour libérer la mémoire."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def fmt_thousands(x, _pos=None) -> str:
    """Formateur d'axe : 1 500 -> « 2 k », 2 300 000 -> « 2.3 M »."""
    if abs(x) >= 1e6:
        return f"{x / 1e6:.1f} M".replace(".0 ", " ")
    if abs(x) >= 1e3:
        return f"{x / 1e3:.0f} k"
    return f"{x:.0f}"
