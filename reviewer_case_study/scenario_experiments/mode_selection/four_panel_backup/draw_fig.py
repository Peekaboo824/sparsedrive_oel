
"""
IEEE TMC - Four-panel planning analysis figure.

(a) Planning L2
(b) Collision Rate
(c) Selection Regret
(d) Trajectory Scoring (Evo-off vs Evo-on)

Requirements:
    pip install numpy matplotlib

Run:
    python plot_tmc_four_panels.py

IMPORTANT:
- Target-domain L2 and collision means are author-provided.
- Source-domain data, confidence intervals, selection regret
  and trajectory scoring values are illustrative placeholders.
"""

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Patch


# ============================================================
# 1. Global configuration
# ============================================================

ROOT = Path(__file__).resolve().parent

SCENARIOS = [
    "All",
    "Straight",
    "Curved",
    "Intersection",
]

METHODS = [
    "Source",
    "Zero-shot",
    "Planning-only",
    "OEL-AD",
]

TARGET_METHODS = [
    "Zero-shot",
    "Planning-only",
    "OEL-AD",
]


# ============================================================
# 2. Font configuration
# ============================================================

available_fonts = {
    f.name for f in font_manager.fontManager.ttflist
}

if "Times New Roman" in available_fonts:
    SERIF = "Times New Roman"
elif "Tinos" in available_fonts:
    SERIF = "Tinos"
else:
    SERIF = "DejaVu Serif"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": [
        SERIF,
        "Times New Roman",
        "Tinos",
        "DejaVu Serif",
    ],

    "font.size": 11,

    # Pure black text
    "text.color": "black",
    "axes.labelcolor": "black",
    "axes.titlecolor": "black",
    "xtick.color": "black",
    "ytick.color": "black",

    # Pure black outlines
    "axes.edgecolor": "black",
    "axes.linewidth": 1.1,

    # White background
    "figure.facecolor": "white",
    "axes.facecolor": "white",

    # High-quality PDF and PNG
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.dpi": 450,
})


# ============================================================
# 3. Color palette
# ============================================================

# Muted scientific color palette
# Text, axes and bar borders remain pure black.

BAR_COLORS = {
    "Source": "#9782B2",         # Muted lavender
    "Zero-shot": "#B7CADC",      # Muted blue-gray
    "Planning-only": "#D5A474",  # Sandy beige
    "OEL-AD": "#177F89",         # Deep teal
}

LINE_COLORS = {
    "Zero-shot": "#6C89A7",
    "Planning-only": "#BC844B",
    "OEL-AD": "#177F89",
}

LINE_STYLES = {
    "Zero-shot": ("o", "-"),
    "Planning-only": ("s", "--"),
    "OEL-AD": ("D", "-."),
}

SCORE_MARGIN_COLORS = {
    "Evo-off": "#B7CADC",
    "Evo-on": "#177F89",
}


# ============================================================
# 4. Example data
# ============================================================

# ------------------------------------------------------------
# Panel (a): Planning L2
# ------------------------------------------------------------

# Source: demo data
# Other methods: provided target-domain means

L2 = {
    "Source": [
        0.6105471192790864, 0.5160859456195375, 0.5773313564624134, 0.6930574690544353
    ],

    "Zero-shot": [
        0.8559140418130539, 0.8786085640209899, 0.7641622369151769, 0.8489639731879142
    ],

    "Planning-only": [
        0.6942498465708467, 0.6861548364749304, 0.7588705483514652, 0.6918027970781581
    ],

    "OEL-AD": [
        0.5740456225922282, 0.49392139988745115, 0.4840138577328772, 0.6625225777016828
    ],
}

# Demo 95% confidence-interval half-widths
L2_CI = {
    "Source": [
        0.02751362633513177, 0.04236166886258741, 0.051379357223359845, 0.029581649063610715
    ],

    "Zero-shot": [
        0.05747624522820982, 0.10251685054044213, 0.24177722673044844, 0.05509007513276143
    ],

    "Planning-only": [
        0.05889859895006644, 0.09696316789229076, 0.27403250252842243, 0.05600810030142411
    ],

    "OEL-AD": [
        0.06091462418839366, 0.09631830548362658, 0.32603452621524975, 0.04810407564111219
    ],
}


# ------------------------------------------------------------
# Panel (b): Collision Rate (%)
# ------------------------------------------------------------

COLLISION = {
    "Source": [
        0.06973144888344643, 0.06209088421628675, 0.18548315008491997, 0.05390858462374354
    ],

    "Zero-shot": [
        0.4097639900109036, 0.38613081166272656, 2.077397910731244, 0.17418408507517416
    ],

    "Planning-only": [
        0.41152263374485587, 0.5417651694247437, 1.0446343779677112, 0.19251925192519248
    ],

    "OEL-AD": [
        0.1679504765924519, 0.10047281323877068, 0.6766381766381766, 0.15218188485515216
    ],
}

# Demo confidence intervals
COLLISION_CI = {
    "Source": [
        0.027476314023121548, 0.036224225161617024, 0.20965142788228083, 0.028556834273179982
    ],

    "Zero-shot": [
        0.3320998265415489, 0.37904026068250607, 3.230715704606745, 0.17073775102318736
    ],

    "Planning-only": [
        0.26611043111589927, 0.4423736414706195, 1.7883913220242191, 0.24782796456948103
    ],

    "OEL-AD": [
        0.11048392594272657, 0.08518784756516624, 1.0309743179009232, 0.16609298135415068
    ],
}


# ------------------------------------------------------------
# Panel (c): Selection Regret
# ------------------------------------------------------------

# All values are placeholders.

REGRET = {
    "Zero-shot": [
        0.575675560433881, 0.6406958636439166, 0.5676748624193865, 0.5163973662485619
    ],

    "Planning-only": [
        0.44593706240976116, 0.4869328792060598, 0.5504082376725256, 0.39164639792509576
    ],

    "OEL-AD": [
        0.3366704614007864, 0.30206106436267127, 0.28778332584150174, 0.3764320716612582
    ],
}

REGRET_CI = {
    "Zero-shot": [
        0.04662647056738667, 0.08628703973240592, 0.2032384157556908, 0.041999163398770856
    ],

    "Planning-only": [
        0.05181392186238082, 0.09092585453677954, 0.23212798867400486, 0.03371142624200041
    ],

    "OEL-AD": [
        0.03704300447210784, 0.06473710436924762, 0.18019124430949507, 0.03092220863235773
    ],
}


# ------------------------------------------------------------
# Panel (d): GT-best Score Margin
# ------------------------------------------------------------

# All values are DEMO.
#
# Evo-off: no Evo-only parameter update
# Evo-on:  after one Evo-only parameter update
#
# Margin:
# M = s[k*] - max(s[k] for k != k*)
#
# k* is selected based on the GT-best candidate
# before the Evo update and held fixed for comparison.

SCORE_MARGIN = {
    "Evo-off": [
        -0.14613643972584628, -0.1545644242712792, -0.03132556340633295, -0.1560257379764771
    ],

    "Evo-on": [
        -0.146161979419893, -0.1546088818399055, -0.03164402202323631, -0.15598842801302834
    ],
}

SCORE_MARGIN_CI = {
    "Evo-off": [
        0.024936167171843576, 0.03398182736664121, 0.1811181893696286, 0.018612698705020192
    ],

    "Evo-on": [
        0.024961110816756435, 0.03401240741882963, 0.18118623082151258, 0.01860903738817901
    ],
}


# ============================================================
# 5. Common axis styling
# ============================================================

def frame_axis(
    ax,
    title,
    ylabel,
    ylim,
    signed=False
):
    """
    Apply consistent journal-style formatting.

    - Black text
    - Black outer frame
    - Light gray grid
    - Black ticks
    """

    ax.set_title(
        title,
        loc="left",
        fontsize=12.5,
        fontweight="bold",
        pad=10,
        color="black",
    )

    ax.set_ylabel(
        ylabel,
        fontsize=10.8,
        labelpad=6,
        color="black",
    )

    ax.set_ylim(*ylim)

    x = np.arange(len(SCENARIOS))

    ax.set_xticks(x)
    ax.set_xticklabels(
        SCENARIOS,
        fontsize=9.8,
        color="black",
    )

    # Tick styling
    ax.tick_params(
        axis="both",
        direction="out",
        length=3.4,
        width=0.9,
        colors="black",
        labelsize=9.4,
    )

    # Subtle gray grid
    ax.grid(
        axis="y",
        linestyle=":",
        linewidth=0.8,
        color="#C6C6C6",
        zorder=0,
    )

    ax.set_axisbelow(True)

    # Pure black frame
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("#000000")
        spine.set_linewidth(1.05)

    # Separate "All" from specific road categories
    ax.axvline(
        0.5,
        color="#B8B8B8",
        linestyle="--",
        linewidth=0.9,
        zorder=1,
    )

    # Optional zero reference
    if signed:
        ax.axhline(
            0,
            color="black",
            linestyle="--",
            linewidth=1.1,
            zorder=2,
        )

    ax.set_xlim(
        -0.55,
        len(SCENARIOS) - 0.45,
    )


# ============================================================
# 6. Grouped bar chart
# ============================================================

def grouped_bars(ax, values, cis):
    """
    Four-method grouped bars.
    """

    x = np.arange(len(SCENARIOS))

    width = 0.185

    offsets = np.array([
        -1.5,
        -0.5,
         0.5,
         1.5,
    ]) * width

    for method, offset in zip(METHODS, offsets):

        ax.bar(
            x + offset,
            values[method],

            width=width,

            color=BAR_COLORS[method],
            edgecolor="black",
            linewidth=0.85,

            # Error bars
            yerr=cis[method],
            ecolor="black",
            capsize=2.2,

            error_kw={
                "elinewidth": 0.85,
                "capthick": 0.85,
            },

            zorder=3,
        )


# ============================================================
# 7. Panel (c): Selection Regret
# ============================================================

def plot_regret(ax):

    x = np.arange(len(SCENARIOS))

    for method in TARGET_METHODS:

        marker, linestyle = LINE_STYLES[method]

        ax.errorbar(
            x,
            REGRET[method],

            yerr=REGRET_CI[method],

            # Line color
            color=LINE_COLORS[method],

            # Marker
            marker=marker,
            markersize=5.6,
            markeredgecolor="black",
            markeredgewidth=0.7,
            markerfacecolor=LINE_COLORS[method],

            # Line
            linewidth=1.75,
            linestyle=linestyle,

            # Black error bars
            ecolor="black",
            elinewidth=0.85,
            capsize=2.5,
            capthick=0.9,

            zorder=4,
        )


# ============================================================
# 8. Panel (d): Trajectory Scoring
# ============================================================

def plot_margin_comparison(ax):
    """
    GT-best score margin:
    Evo-off vs Evo-on.

    Grouped colored bars with black borders
    and black error bars.
    """

    x = np.arange(len(SCENARIOS))

    width = 0.29

    settings = [
        ("Evo-off", -width / 2),
        ("Evo-on",   width / 2),
    ]

    for method, offset in settings:

        ax.bar(
            x + offset,
            SCORE_MARGIN[method],

            width=width,

            color=SCORE_MARGIN_COLORS[method],
            edgecolor="black",
            linewidth=0.9,

            yerr=SCORE_MARGIN_CI[method],
            ecolor="black",
            capsize=2.6,

            error_kw={
                "elinewidth": 0.95,
                "capthick": 0.95,
            },

            label=method,
            zorder=3,
        )

    # Local legend for Evo-off / Evo-on
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.50, 0.018),
        ncol=2,

        frameon=False,

        fontsize=9.4,
        handlelength=1.15,
        columnspacing=1.0,
        handletextpad=0.4,
    )


# ============================================================
# 9. Main figure
# ============================================================

def main():

    fig, axes = plt.subplots(
        1,
        4,
        figsize=(17.0, 4.15),
        constrained_layout=False,
    )

    fig.subplots_adjust(
        left=0.048,
        right=0.995,
        bottom=0.17,
        top=0.79,
        wspace=0.34,
    )

    # --------------------------------------------------------
    # Panel (a): Planning L2
    # --------------------------------------------------------

    frame_axis(
        axes[0],
        "(a) Planning L2",
        "Avg. planning L2 (m)",
        ylim=(0, 1.17),
    )

    grouped_bars(
        axes[0],
        L2,
        L2_CI,
    )

    # --------------------------------------------------------
    # Panel (b): Collision Rate
    # --------------------------------------------------------

    frame_axis(
        axes[1],
        "(b) Collision rate",
        "Avg. collision rate (%)",
        ylim=(0, 6.0),
    )

    grouped_bars(
        axes[1],
        COLLISION,
        COLLISION_CI,
    )

    # --------------------------------------------------------
    # Panel (c): Selection Regret
    # --------------------------------------------------------

    frame_axis(
        axes[2],
        "(c) Selection regret",
        "Selection regret (m)",
        ylim=(0, 0.9),
    )

    plot_regret(axes[2])

    # --------------------------------------------------------
    # Panel (d): Trajectory Scoring
    # --------------------------------------------------------

    frame_axis(
        axes[3],
        "(d) Trajectory scoring",
        "GT-best score margin (logit)",
        ylim=(-0.52, 0.35),
    )

    # Zero reference line
    axes[3].axhline(
        0,
        color="#777777",
        linestyle="--",
        linewidth=1.15,
        zorder=2,
    )

    axes[3].set_yticks([
        -0.4,
        -0.2,
         0.0,
         0.2,
    ])

    plot_margin_comparison(axes[3])

    # --------------------------------------------------------
    # Global legend
    # --------------------------------------------------------

    legend_handles = [
        Patch(
            facecolor=BAR_COLORS[method],
            edgecolor="black",
            linewidth=0.9,
            label=method,
        )
        for method in METHODS
    ]

    fig.legend(
        handles=legend_handles,

        loc="upper center",
        ncol=4,

        bbox_to_anchor=(0.5, 0.965),

        frameon=False,
        fontsize=11,

        columnspacing=1.8,
        handletextpad=0.6,
        handlelength=1.45,
    )

    # --------------------------------------------------------
    # Save figure
    # --------------------------------------------------------

    out_png = ROOT / "fig_scenario_planning_scoring.png"
    out_pdf = ROOT / "fig_scenario_planning_scoring.pdf"

    fig.savefig(
        out_png,
        dpi=450,
        facecolor="white",
        bbox_inches="tight",
        pad_inches=0.15,
    )

    fig.savefig(
        out_pdf,
        facecolor="white",
        bbox_inches="tight",
        pad_inches=0.15,
    )

    plt.close(fig)

    print(f"PNG saved to: {out_png}")
    print(f"PDF saved to: {out_pdf}")
    print(f"Font used: {SERIF}")


if __name__ == "__main__":
    main()
