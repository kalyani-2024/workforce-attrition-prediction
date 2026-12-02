"""Shared matplotlib style: validated reference palette, thin marks, recessive axes."""
import matplotlib.pyplot as plt

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
BLUE = SERIES[0]
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"
# Status colours are reserved for risk bands (always shown with a text label)
STATUS = {"Low": "#0aac23", "Medium": "#fbb315", "High": "#dc3c3d"}
DIVERGING = "RdBu_r"   # blue <-> red with a light neutral midpoint


def apply():
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white",
        "axes.edgecolor": GRID, "axes.labelcolor": TEXT_2, "axes.titlecolor": TEXT,
        "axes.titlesize": 12, "axes.titleweight": "bold", "axes.labelsize": 10,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
        "xtick.color": TEXT_2, "ytick.color": TEXT_2, "text.color": TEXT,
        "axes.prop_cycle": plt.cycler(color=SERIES), "lines.linewidth": 2,
        "legend.frameon": False, "font.size": 10,
    })


def rate_bars(ax, labels, rates, counts=None, base_rate=None, color=BLUE, horizontal=False):
    """Attrition-rate bars with direct % labels and an optional dashed base-rate line."""
    labels = [str(l) for l in labels]
    if horizontal:
        ax.barh(labels, rates, color=color, height=0.65, edgecolor="white", linewidth=2)
        for i, r in enumerate(rates):
            txt = f"{r:.0%}" + (f"  (n={counts[i]})" if counts is not None else "")
            ax.text(r + 0.005, i, txt, va="center", fontsize=8.5, color=TEXT)
        if base_rate is not None:
            ax.axvline(base_rate, color=TEXT_2, ls="--", lw=1)
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
        ax.grid(axis="y", visible=False)
    else:
        ax.bar(labels, rates, color=color, width=0.65, edgecolor="white", linewidth=2)
        for i, r in enumerate(rates):
            txt = f"{r:.0%}" + (f"\nn={counts[i]}" if counts is not None else "")
            ax.text(i, r + 0.005, txt, ha="center", va="bottom", fontsize=8.5, color=TEXT)
        if base_rate is not None:
            ax.axhline(base_rate, color=TEXT_2, ls="--", lw=1)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
        ax.grid(axis="x", visible=False)
        ax.set_ylim(0, max(max(rates), base_rate or 0) * 1.25)   # headroom so labels clear the title
    return ax
