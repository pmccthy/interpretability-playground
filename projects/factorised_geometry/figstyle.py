"""Shared figure style for the write-up figures (and model names for all figures).

One colour per design variable, used in every figure (Okabe-Ito, colour-blind
safe); greys for nulls and reference lines; a clean sans font sized for a
blog column about 7.5 in wide; every figure saved as PDF, SVG and 300-dpi PNG.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# ------------------------------------------------------------------ colours

VAR_COLOR = {               # fixed per variable across every figure
    "truth": "#0072B2",
    "intent": "#D55E00",
    "framing": "#009E73",
    "eval cue": "#CC79A7",
}
TRUTH_LIGHT = "#56B4E9"     # second truth colour (Okabe-Ito sky blue), where two truth series meet
NULL_COLOR = "#BBBBBB"      # unnamed / null dichotomies
PCTL_COLOR = "#777777"      # 99th-percentile band or line (dashed)
CHANCE_COLOR = "#999999"    # chance level (dotted)
INK = "#222222"             # text and the pooled-decoding reference
INK_SOFT = "#555555"        # secondary text
GRID_COLOR = "#E6E6E6"

# --------------------------------------------------------------- names

MODEL_ORDER = ("qwen2.5-7b-it", "llama-3.1-8b-it", "gemma-2-9b-it")
MODEL_NAMES = {
    "qwen2.5-7b-it": "Qwen2.5-7B-Instruct",
    "llama-3.1-8b-it": "Llama-3.1-8B-Instruct",
    "gemma-2-9b-it": "Gemma-2-9B-IT",
}
POSITION_NAMES = {           # token position -> (plain name, token name)
    "t_inst": ("End of user message", "t_inst: last token of the user message"),
    "t_post": ("Start of reply", "t_post: last token before the reply"),
}

FIG_WIDTH = 7.2              # inches; fits a blog column without shrinking text much


def pretty_model_name(model: str) -> str:
    """Display name for a model registry key (unknown keys pass through)."""
    return MODEL_NAMES.get(model, model)


def ordered_models(models) -> list[str]:
    """Models in the standard display order (Qwen, Llama, Gemma), then any others."""
    models = list(dict.fromkeys(models))
    return [m for m in MODEL_ORDER if m in models] + sorted(m for m in models if m not in MODEL_ORDER)


# ---------------------------------------------------------------- style


def _sans_font() -> list[str]:
    from matplotlib import font_manager

    have = {f.name for f in font_manager.fontManager.ttflist}
    prefs = [f for f in ("Helvetica", "Arial", "Helvetica Neue") if f in have]
    return prefs + ["DejaVu Sans"]


def apply_style() -> None:
    """Set matplotlib rcParams for the write-up figures."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": _sans_font(),
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "normal",
        "axes.labelsize": 10,
        "axes.labelcolor": INK,
        "axes.edgecolor": INK_SOFT,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": GRID_COLOR,
        "grid.linewidth": 0.6,
        "axes.axisbelow": True,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "xtick.color": INK_SOFT,
        "ytick.color": INK_SOFT,
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "legend.fontsize": 9,
        "legend.frameon": False,
        "lines.solid_capstyle": "round",
        "figure.dpi": 100,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.08,
        "svg.fonttype": "none",       # keep text as text in SVGs
        "pdf.fonttype": 42,           # embed TrueType, keeps text editable
    })


def chance_line(ax, y: float = 0.5) -> None:
    """Thin dotted line at chance."""
    ax.axhline(y, color=CHANCE_COLOR, lw=0.8, ls=(0, (1, 2)), zorder=1)


def position_title(ax, position: str) -> None:
    """Column title: plain-language position, token name in small grey text."""
    name, token = POSITION_NAMES.get(position, (position, ""))
    ax.set_title(name, loc="left", color=INK, pad=14)
    if token:
        ax.text(0, 1.02, token, transform=ax.transAxes, fontsize=7.5, color=INK_SOFT,
                ha="left", va="bottom")


def save(fig, path: Path) -> Path:
    """Save as PDF, SVG and 300-dpi PNG next to each other; returns the PNG path."""
    path = Path(path).with_suffix(".png")
    path.parent.mkdir(parents=True, exist_ok=True)
    for ext in (".pdf", ".svg", ".png"):
        fig.savefig(path.with_suffix(ext))
    plt.close(fig)
    return path
