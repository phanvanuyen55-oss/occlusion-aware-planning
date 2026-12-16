from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


FIGURE_DIR = Path(__file__).resolve().parent / "figures"
BASE_NAME = "fig3_1_belief_inference_framework"


plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "mathtext.fontset": "dejavusans",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "axes.unicode_minus": False,
    }
)


COLORS = {
    "edge": "#8A93A0",
    "text": "#20242A",
    "arrow": "#5E6673",
    "label": "#9AA3AD",
    "geometry": "#DCEAF5",
    "evidence": "#E5F0E6",
    "belief": "#F2E8DA",
    "output": "#E9E6F1",
    "label_bg": "#F7F8FA",
}


def draw_box(ax, box, title, formula, facecolor, title_size=5.9, formula_size=7.5):
    """Draw a compact rounded process box."""
    x, y, w, h = box
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.025,rounding_size=0.09",
        linewidth=0.85,
        edgecolor=COLORS["edge"],
        facecolor=facecolor,
        zorder=3,
    )
    ax.add_patch(patch)
    ax.text(
        x + w / 2,
        y + h * 0.64,
        title,
        ha="center",
        va="center",
        fontsize=title_size,
        color=COLORS["text"],
        zorder=4,
    )
    ax.text(
        x + w / 2,
        y + h * 0.30,
        formula,
        ha="center",
        va="center",
        fontsize=formula_size,
        color=COLORS["text"],
        zorder=4,
    )


def anchor(box, side):
    """Return an anchor point on a box."""
    x, y, w, h = box
    if side == "left":
        return x, y + h / 2
    if side == "right":
        return x + w, y + h / 2
    if side == "top":
        return x + w / 2, y + h
    if side == "bottom":
        return x + w / 2, y
    if side == "center":
        return x + w / 2, y + h / 2
    raise ValueError(f"Unsupported side: {side}")


def draw_arrow(ax, start, end, rad=0.0, lw=0.9):
    """Draw a clean arrow between two points."""
    arrow = FancyArrowPatch(
        start,
        end,
        arrowstyle="-|>",
        mutation_scale=8.5,
        linewidth=lw,
        color=COLORS["arrow"],
        shrinkA=4.5,
        shrinkB=5.5,
        connectionstyle=f"arc3,rad={rad}",
        zorder=2,
    )
    ax.add_patch(arrow)


def draw_group_label(ax, x, y, w, label):
    """Draw a very light bottom grouping label."""
    h = 0.30
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.018,rounding_size=0.06",
        linewidth=0.0,
        facecolor=COLORS["label_bg"],
        zorder=0,
    )
    ax.add_patch(patch)
    ax.text(
        x + w / 2,
        y + h / 2,
        label,
        ha="center",
        va="center",
        fontsize=6.4,
        color=COLORS["label"],
        zorder=1,
    )


def build_figure():
    fig, ax = plt.subplots(figsize=(7.2, 3.8), dpi=300)
    ax.set_xlim(0.0, 13.30)
    ax.set_ylim(0.0, 5.40)
    ax.axis("off")
    fig.subplots_adjust(left=0.018, right=0.988, bottom=0.065, top=0.975)

    h = 0.88
    boxes = {
        "omega": (0.18, 4.00, 1.70, h),
        "rho": (2.13, 4.00, 1.78, h),
        "pg": (4.16, 4.00, 1.35, h),
        "agents": (0.18, 1.72, 1.70, h),
        "kin": (2.13, 2.42, 1.78, h),
        "spa": (2.13, 1.02, 1.78, h),
        "evidence": (4.16, 1.72, 1.35, h),
        "lambda": (5.68, 1.72, 1.15, h),
        "bayes": (6.95, 2.68, 2.05, h),
        "decay": (9.25, 2.68, 1.55, h),
        "field": (10.95, 3.26, 2.15, h),
        "cost": (10.95, 1.62, 2.15, h),
    }

    draw_group_label(ax, 0.18, 0.25, 2.80, "Geometry prior")
    draw_group_label(ax, 3.18, 0.25, 3.15, "Indirect behavioral evidence")
    draw_group_label(ax, 6.85, 0.25, 3.95, "Belief update")
    draw_group_label(ax, 10.95, 0.25, 2.15, "Risk field output")

    draw_box(
        ax,
        boxes["omega"],
        "Risk-related blind zone",
        r"$\Omega_{\mathrm{risk}}(t_k)$",
        COLORS["geometry"],
    )
    draw_box(
        ax,
        boxes["rho"],
        "Geometric occlusion ratio",
        r"$\rho_g(t_k)$",
        COLORS["geometry"],
    )
    draw_box(ax, boxes["pg"], "Geometric prior", r"$P_g(t_k)$", COLORS["geometry"])

    draw_box(
        ax,
        boxes["agents"],
        "Observable agents",
        r"$\mathcal{A}_{\mathrm{obs}}(t_k)$",
        COLORS["evidence"],
    )
    draw_box(
        ax,
        boxes["kin"],
        "Kinematic anomaly",
        r"$s_i^{\mathrm{kin}}(t_k)$",
        COLORS["evidence"],
    )
    draw_box(
        ax,
        boxes["spa"],
        "Spatial consistency",
        r"$s_i^{\mathrm{spa}}(t_k)$",
        COLORS["evidence"],
    )
    draw_box(
        ax,
        boxes["evidence"],
        "Evidence fusion",
        r"$E_k=\max_i e_i(t_k)$",
        COLORS["evidence"],
        formula_size=6.9,
    )
    draw_box(ax, boxes["lambda"], "Likelihood ratio", r"$\Lambda_k$", COLORS["evidence"])

    draw_box(
        ax,
        boxes["bayes"],
        "Instantaneous belief",
        r"$\tilde{B}_k=\frac{\Lambda_kP_g}{\Lambda_kP_g+1-P_g}$",
        COLORS["belief"],
        formula_size=6.9,
    )
    draw_box(
        ax,
        boxes["decay"],
        "Half-life decay",
        r"$B_k=\max(\tilde{B}_k,B_k^-)$",
        COLORS["belief"],
        formula_size=6.9,
    )
    draw_box(
        ax,
        boxes["field"],
        "Implicit VRU risk field",
        r"$R_{\mathrm{imp}}(p,t_k)=B_k\bar{R}_{\mathrm{det}}(p,t_k)$",
        COLORS["output"],
        formula_size=6.4,
    )
    draw_box(
        ax,
        boxes["cost"],
        "Trajectory risk cost",
        r"$J_{\mathrm{risk}}(\xi)$",
        COLORS["output"],
        title_size=5.9,
    )

    draw_arrow(ax, anchor(boxes["omega"], "right"), anchor(boxes["rho"], "left"))
    draw_arrow(ax, anchor(boxes["rho"], "right"), anchor(boxes["pg"], "left"))
    draw_arrow(ax, anchor(boxes["pg"], "right"), anchor(boxes["bayes"], "left"), rad=-0.10)

    draw_arrow(ax, anchor(boxes["agents"], "right"), anchor(boxes["kin"], "left"), rad=0.08)
    draw_arrow(ax, anchor(boxes["agents"], "right"), anchor(boxes["spa"], "left"), rad=-0.08)
    draw_arrow(ax, anchor(boxes["kin"], "right"), anchor(boxes["evidence"], "left"), rad=-0.08)
    draw_arrow(ax, anchor(boxes["spa"], "right"), anchor(boxes["evidence"], "left"), rad=0.08)
    draw_arrow(ax, anchor(boxes["evidence"], "right"), anchor(boxes["lambda"], "left"))
    draw_arrow(ax, anchor(boxes["lambda"], "right"), anchor(boxes["bayes"], "left"), rad=0.10)

    draw_arrow(ax, anchor(boxes["bayes"], "right"), anchor(boxes["decay"], "left"))
    draw_arrow(ax, anchor(boxes["decay"], "right"), anchor(boxes["field"], "left"), rad=0.06)
    draw_arrow(ax, anchor(boxes["field"], "bottom"), anchor(boxes["cost"], "top"))

    return fig


def main():
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    fig = build_figure()

    saved_paths = []
    for suffix in ("pdf", "svg", "png"):
        path = FIGURE_DIR / f"{BASE_NAME}.{suffix}"
        fig.savefig(path, facecolor="white")
        saved_paths.append(path)

    plt.close(fig)

    print("Saved figure files:")
    for path in saved_paths:
        print(path)


if __name__ == "__main__":
    main()
