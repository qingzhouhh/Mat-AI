"""Render clearly labelled illustrative XRD, XPS and EELS templates."""
from __future__ import annotations

from pathlib import Path
from typing import Iterable


def render_spectrum_templates(
    families: Iterable[str],
    output_root: str | Path,
) -> list[str]:
    """Write illustrative spectrum PNGs and return their paths.

    These plots are presentation templates.  They are not measured data and
    must not enter the quantitative analysis path.
    """
    import numpy as np
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    selected = [
        str(family).strip().lower()
        for family in families
        if str(family).strip()
    ]
    if not selected:
        return []

    destination = Path(output_root).expanduser().resolve()
    destination.mkdir(parents=True, exist_ok=True)
    rendered: list[str] = []

    def new_figure(title: str, xlabel: str):
        fig = Figure(figsize=(7.2, 4.2), dpi=160, facecolor="white")
        FigureCanvasAgg(fig)
        ax = fig.add_subplot(111)
        ax.set_facecolor("#ffffff")
        ax.set_title(title, fontsize=12, fontweight="bold", pad=12)
        ax.set_xlabel(xlabel, fontsize=10)
        ax.set_ylabel("Relative intensity (a.u.)", fontsize=10)
        ax.grid(axis="y", color="#e5e7eb", linewidth=0.7)
        ax.spines[["top", "right"]].set_visible(False)
        ax.text(
            0.5,
            0.96,
            "ILLUSTRATIVE TEMPLATE - NOT MEASURED DATA",
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontsize=8,
            color="#b42318",
            bbox={
                "facecolor": "white",
                "edgecolor": "none",
                "alpha": 0.88,
                "pad": 2,
            },
        )
        return fig, ax

    for family in selected:
        if family == "xrd":
            x = np.linspace(10.0, 80.0, 2400)
            y = 0.035 + 0.00025 * (x - 10.0)
            for center, amplitude, width in (
                (18.2, 0.45, 0.22),
                (30.0, 0.82, 0.18),
                (35.5, 1.00, 0.20),
                (37.1, 0.56, 0.17),
                (43.2, 0.72, 0.20),
                (53.6, 0.34, 0.24),
                (57.1, 0.27, 0.25),
                (62.8, 0.38, 0.23),
                (74.2, 0.20, 0.28),
            ):
                y += amplitude * np.exp(
                    -0.5 * ((x - center) / width) ** 2
                )
            y /= y.max()
            fig, ax = new_figure(
                "Illustrative powder XRD pattern",
                "Diffraction angle, 2θ (degree)",
            )
            ax.plot(x, y, color="#1d4ed8", linewidth=1.35)
            ax.set_xlim(10, 80)
            ax.set_ylim(0, 1.08)
            ax.set_yticks([])
            path = destination / "typical_xrd_pattern.png"
            fig.tight_layout()
            fig.savefig(path, bbox_inches="tight", facecolor="white")
            rendered.append(str(path))
        elif family == "xps":
            x = np.linspace(1100.0, 0.0, 2400)
            y = 0.035 + 0.000025 * (1100.0 - x)
            for center, amplitude, width in (
                (285.0, 1.00, 4.0),
                (400.0, 0.44, 4.8),
                (532.0, 0.86, 5.0),
                (1010.0, 0.18, 11.0),
            ):
                y += amplitude * np.exp(
                    -0.5 * ((x - center) / width) ** 2
                )
            y /= y.max()
            fig, ax = new_figure(
                "Illustrative XPS survey spectrum",
                "Binding energy (eV)",
            )
            ax.plot(x, y, color="#0f766e", linewidth=1.35)
            for center, label in (
                (285.0, "C 1s"),
                (400.0, "N 1s"),
                (532.0, "O 1s"),
            ):
                ax.axvline(
                    center,
                    color="#94a3b8",
                    linewidth=0.7,
                    linestyle="--",
                )
                ax.text(
                    center + 8,
                    0.24,
                    label,
                    fontsize=8,
                    rotation=90,
                    color="#475569",
                )
            ax.set_xlim(1100, -20)
            ax.set_ylim(0, 1.08)
            ax.set_yticks([])
            path = destination / "typical_xps_survey.png"
            fig.tight_layout()
            fig.savefig(path, bbox_inches="tight", facecolor="white")
            rendered.append(str(path))
        elif family == "eels":
            x = np.linspace(0.0, 800.0, 3200)
            y = 0.025 + 0.060 * np.exp(-x / 360.0)
            y += 1.00 * np.exp(-0.5 * ((x - 1.2) / 2.4) ** 2)
            y += 0.24 * np.exp(-0.5 * ((x - 24.0) / 7.0) ** 2)
            for edge, amplitude, decay in (
                (285.0, 0.20, 110.0),
                (401.0, 0.12, 95.0),
                (532.0, 0.16, 85.0),
            ):
                delta = np.maximum(x - edge, 0.0)
                y += (
                    amplitude
                    * (1.0 - np.exp(-delta / 4.0))
                    * np.exp(-delta / decay)
                    * (x >= edge)
                )
            y /= y.max()
            fig, ax = new_figure(
                "Illustrative EELS spectrum",
                "Energy loss (eV)",
            )
            ax.plot(x, y, color="#7c3aed", linewidth=1.35)
            for edge, label in (
                (24.0, "plasmon"),
                (285.0, "C K"),
                (401.0, "N K"),
                (532.0, "O K"),
            ):
                ax.axvline(
                    edge,
                    color="#94a3b8",
                    linewidth=0.7,
                    linestyle="--",
                )
                ax.text(
                    edge + 7,
                    0.24,
                    label,
                    fontsize=8,
                    rotation=90,
                    color="#475569",
                )
            ax.set_xlim(0, 800)
            ax.set_ylim(0, 1.08)
            ax.set_yticks([])
            path = destination / "typical_eels_spectrum.png"
            fig.tight_layout()
            fig.savefig(path, bbox_inches="tight", facecolor="white")
            rendered.append(str(path))
    return rendered
