from __future__ import annotations

import os
import tempfile
import textwrap
from pathlib import Path
from typing import Any

MPL_CACHE = Path(
    os.environ.get(
        "MPLCONFIGDIR",
        str(Path(tempfile.gettempdir()) / "mute_matplotlib"),
    )
)
MPL_CACHE.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CACHE))

OKABE_ITO = {
    "blue": "#0072B2",
    "orange": "#E69F00",
    "green": "#009E73",
    "red": "#D55E00",
    "purple": "#CC79A7",
    "sky": "#56B4E9",
    "yellow": "#F0E442",
    "black": "#222222",
    "gray": "#8A8A8A",
    "light_gray": "#EAEAEA",
    "dark_gray": "#555555",
}

METHOD_DISPLAY = {
    "gradient_ascent": "GA",
    "gradient_ascent_descent": "GA+GD",
    "gradient_ascent_kl": "GA+KL",
    "random_label": "RLabel",
    "npo_kl": "NPO+KL",
    "npo": "NPO",
    "pdu": "PDU",
    "rmu": "RMU",
    "simnpo": "SimNPO",
    "altpo": "AltPO",
    "undial": "UNDIAL",
    "ours": "Ours",
    "sft": "SFT",
    "base": "Base",
}


def pretty_method_name(name: str) -> str:
    return METHOD_DISPLAY.get(name, str(name).replace("_", " ").title())


def wrap_labels(labels: list[str], width: int = 14) -> list[str]:
    return [
        "\n".join(textwrap.wrap(str(label), width=width, break_long_words=False))
        for label in labels
    ]


def set_pub_style() -> None:
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["DejaVu Serif", "Times New Roman", "Times"],
            "mathtext.fontset": "dejavuserif",
            "font.size": 11.5,
            "axes.titlesize": 13.5,
            "axes.labelsize": 12.5,
            "xtick.labelsize": 10.8,
            "ytick.labelsize": 10.8,
            "legend.fontsize": 10.4,
            "figure.titlesize": 14.0,
            "axes.grid": True,
            "grid.linestyle": "-",
            "grid.linewidth": 0.55,
            "grid.alpha": 0.20,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": OKABE_ITO["black"],
            "axes.linewidth": 0.9,
            "xtick.major.width": 0.8,
            "ytick.major.width": 0.8,
            "xtick.major.size": 3.5,
            "ytick.major.size": 3.5,
            "legend.frameon": True,
            "legend.fancybox": False,
            "legend.framealpha": 1.0,
            "legend.edgecolor": "#D0D0D0",
            "legend.facecolor": "white",
            "savefig.dpi": 400,
            "savefig.pad_inches": 0.03,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def save_figure(fig: Any, out_base: Path) -> None:
    fig.savefig(out_base.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(out_base.with_suffix(".png"), bbox_inches="tight")
    import matplotlib.pyplot as plt

    plt.close(fig)
