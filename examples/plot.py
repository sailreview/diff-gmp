"""Plot the analytical defect and the associated self-weight iteration."""

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import torch

from structural.formfinding.fdm import factorise
from structural.formfinding.loads import AreaLoad
from structural.two_branch import apex, height_history


def plot():
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Latin Modern Roman", "DejaVu Serif"],
            "font.size": 12,
            "axes.labelsize": 14,
            "axes.labelweight": "bold",
        }
    )
    G, pair, roots = apex(start=12.0)
    update = factorise(G, pair.repeat(2)[:, None])
    gravity = AreaLoad(G, 1.0, "scatter")
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 3.4), layout="constrained")
    heights = torch.linspace(0, 14, 141)
    X = G.x.clone()
    defects = []
    for h in heights:
        X[-1, 2] = h
        defects.append((update(gravity(X))[-1, 2] - h).item())
    left.axhline(0, color="black", lw=0.7)
    left.plot(heights, defects, color="#002060", lw=2)
    for h in roots:
        left.scatter(h, 0, color="#FF6666", zorder=3)
        left.annotate(
            f"{h:.2f} m",
            (h, 0),
            xytext=(14 if h < 5 else -14, 10),
            textcoords="offset points",
            ha="center",
        )
    left.set(
        xlabel="Apex height (m)",
        ylabel="Height update (m)",
        xlim=(0, 14),
        xticks=range(0, 15, 2),
        ylim=(-0.5, 1.5),
        yticks=[-0.5, 0, 0.5, 1, 1.5],
    )
    for cap, colour in [(10, "#FF6666"), (100, "#002060")]:
        trajectory = [h for h, _ in height_history(G, pair, cap, steps=101, tol=None)]
        right.plot(trajectory, color=colour, label=f"Cap {cap}", lw=2)
    right.set(
        xlabel="Self-weight update",
        ylabel="Apex height (m)",
        xlim=(0, 100),
        xticks=range(0, 101, 20),
        ylim=(0, 120),
        yticks=range(0, 121, 20),
    )
    right.legend(frameon=False)
    for ax, title in zip(
        (left, right), ("Full-load equilibria", "Starting height of 12 m")
    ):
        ax.set_title(title, weight="bold", size=14)
        ax.set_facecolor("#f8f8f8")
        ax.grid(axis="y", color="black", ls=":", lw=0.4, alpha=0.4)
        for side, spine in ax.spines.items():
            spine.set_linewidth(2 if side in ("left", "bottom") else 0.3)
    fig.savefig(Path(__file__).with_name("two_branch.png"), dpi=130)


if __name__ == "__main__":
    plot()
