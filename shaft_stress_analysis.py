"""
╔══════════════════════════════════════════════════════════════════════════════╗
║         SHAFT STRESS ANALYSIS & VISUALIZATION SOFTWARE                      ║
║         Author : Expert Mechanical Design Engineer / Senior Python Dev       ║
║         Stack  : Streamlit · NumPy · SciPy · Plotly · Matplotlib            ║
╚══════════════════════════════════════════════════════════════════════════════╝

Run with:
    pip install streamlit numpy scipy plotly matplotlib pandas
    streamlit run shaft_stress_analysis.py
"""

import streamlit as st
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyArrowPatch
import matplotlib.patheffects as pe
import pandas as pd
from dataclasses import dataclass, field
from typing import List, Optional, Tuple
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG & GLOBAL STYLE
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ShaftAnalysisPro",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

DARK_BG   = "#0d1117"
CARD_BG   = "#161b22"
ACCENT    = "#f78166"
ACCENT2   = "#79c0ff"
ACCENT3   = "#56d364"
WARN      = "#e3b341"
TEXT      = "#c9d1d9"
SUBTEXT   = "#8b949e"
BORDER    = "#30363d"

st.markdown(f"""
<style>
  @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;700&family=Syne:wght@400;700;800&display=swap');

  html, body, [class*="css"] {{
    font-family: 'Syne', sans-serif;
    background-color: {DARK_BG};
    color: {TEXT};
  }}
  .stApp {{ background-color: {DARK_BG}; }}

  /* Sidebar */
  section[data-testid="stSidebar"] {{
    background-color: {CARD_BG};
    border-right: 1px solid {BORDER};
  }}
  section[data-testid="stSidebar"] * {{ color: {TEXT} !important; }}

  /* Headers */
  h1, h2, h3 {{ font-family: 'Syne', sans-serif !important; font-weight: 800; }}
  h1 {{ color: {ACCENT} !important; letter-spacing: -1px; }}
  h2 {{ color: {ACCENT2} !important; }}
  h3 {{ color: {ACCENT3} !important; }}

  /* Cards */
  .eng-card {{
    background: {CARD_BG};
    border: 1px solid {BORDER};
    border-radius: 8px;
    padding: 16px 20px;
    margin-bottom: 12px;
  }}
  .metric-row {{
    display: flex; gap: 12px; flex-wrap: wrap; margin-bottom: 16px;
  }}
  .metric-box {{
    flex: 1; min-width: 140px;
    background: {DARK_BG};
    border: 1px solid {BORDER};
    border-radius: 6px;
    padding: 12px 16px;
    text-align: center;
  }}
  .metric-val {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 1.3rem;
    font-weight: 700;
    color: {ACCENT};
  }}
  .metric-label {{
    font-size: 0.72rem;
    color: {SUBTEXT};
    text-transform: uppercase;
    letter-spacing: 1px;
  }}
  .critical-banner {{
    background: linear-gradient(90deg, #3d1f1f, {DARK_BG});
    border-left: 4px solid {ACCENT};
    border-radius: 0 6px 6px 0;
    padding: 12px 18px;
    margin: 8px 0;
    font-family: 'JetBrains Mono', monospace;
  }}
  .safe-banner {{
    background: linear-gradient(90deg, #1a2d1a, {DARK_BG});
    border-left: 4px solid {ACCENT3};
    border-radius: 0 6px 6px 0;
    padding: 12px 18px;
    margin: 8px 0;
    font-family: 'JetBrains Mono', monospace;
  }}
  .section-tag {{
    display: inline-block;
    background: {ACCENT};
    color: {DARK_BG};
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.65rem;
    font-weight: 700;
    padding: 2px 8px;
    border-radius: 3px;
    text-transform: uppercase;
    letter-spacing: 1px;
    margin-bottom: 8px;
  }}
  /* Tabs */
  .stTabs [data-baseweb="tab-list"] {{
    background: {CARD_BG};
    border-radius: 8px 8px 0 0;
    border: 1px solid {BORDER};
    gap: 0;
  }}
  .stTabs [data-baseweb="tab"] {{
    color: {SUBTEXT} !important;
    border-radius: 0;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.8rem;
    padding: 8px 20px;
  }}
  .stTabs [aria-selected="true"] {{
    color: {ACCENT} !important;
    border-bottom: 2px solid {ACCENT} !important;
    background: {DARK_BG} !important;
  }}
  /* Inputs */
  .stNumberInput input, .stTextInput input, .stSelectbox select {{
    background: {DARK_BG} !important;
    color: {TEXT} !important;
    border: 1px solid {BORDER} !important;
    border-radius: 4px;
    font-family: 'JetBrains Mono', monospace;
  }}
  .stSlider [data-baseweb="slider"] {{ background: {BORDER}; }}
  div[data-testid="stNumberInput"] label,
  div[data-testid="stSelectbox"] label,
  div[data-testid="stSlider"] label {{
    color: {SUBTEXT} !important;
    font-size: 0.78rem;
    text-transform: uppercase;
    letter-spacing: 0.5px;
  }}
  /* Buttons */
  .stButton > button {{
    background: {ACCENT};
    color: {DARK_BG};
    font-family: 'Syne', sans-serif;
    font-weight: 700;
    border: none;
    border-radius: 6px;
    padding: 8px 24px;
    font-size: 0.9rem;
    transition: all 0.2s;
  }}
  .stButton > button:hover {{
    background: #ff9178;
    transform: translateY(-1px);
    box-shadow: 0 4px 12px rgba(247,129,102,0.4);
  }}
  /* Plotly container */
  .js-plotly-plot {{ border-radius: 8px; overflow: hidden; }}

  /* Divider */
  hr {{ border-color: {BORDER}; }}

  /* DataFrame */
  .stDataFrame {{ border: 1px solid {BORDER}; border-radius: 6px; }}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# DATA STRUCTURES
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class ShaftSegment:
    """Defines one segment of a step shaft."""
    x_start: float      # m
    x_end: float        # m
    outer_d: float      # m
    inner_d: float = 0.0  # m  (0 → solid)

@dataclass
class PointLoad:
    x: float            # position along shaft (m)
    Fy: float = 0.0     # transverse load in Y (N) – positive upward
    Fz: float = 0.0     # transverse load in Z (N)

@dataclass
class UDL:
    x_start: float
    x_end: float
    wy: float = 0.0     # N/m in Y
    wz: float = 0.0     # N/m in Z

@dataclass
class AppliedMoment:
    x: float
    My: float = 0.0     # Bending moment (N·m)
    Mz: float = 0.0     # Bending moment (N·m)
    Mx: float = 0.0     # Torque (N·m)

@dataclass
class AxialLoad:
    x: float
    F: float            # N  (+ve = tensile)
    eccentricity_y: float = 0.0  # m
    eccentricity_z: float = 0.0  # m


# ─────────────────────────────────────────────────────────────────────────────
# GEOMETRY HELPERS
# ─────────────────────────────────────────────────────────────────────────────
def get_section_props(segment: ShaftSegment):
    """Returns (A, I, J, c, Q_max) for a given cross-section."""
    D = segment.outer_d
    d = segment.inner_d
    R = D / 2
    r = d / 2
    A  = np.pi / 4 * (D**2 - d**2)
    I  = np.pi / 64 * (D**4 - d**4)
    J  = np.pi / 32 * (D**4 - d**4)
    c  = R                              # extreme fibre distance
    # Q_max for transverse shear  (solid: 2R³/3 … hollow: adjusted)
    Q  = (2/3) * (R**3 - r**3)
    b  = D - d if d > 0 else D          # width at neutral axis
    return A, I, J, c, Q, b


def find_segment(x: float, segments: List[ShaftSegment]) -> ShaftSegment:
    """Return the shaft segment that contains position x."""
    for seg in segments:
        if seg.x_start <= x <= seg.x_end + 1e-12:
            return seg
    return segments[-1]


# ─────────────────────────────────────────────────────────────────────────────
# MACAULAY / SINGULARITY FUNCTION ENGINE
# ─────────────────────────────────────────────────────────────────────────────
def mac(x, a, n=1):
    """Macaulay bracket: <x-a>^n  (0 if x<a)."""
    return np.where(x >= a, (x - a)**n, 0.0)


def build_equations(
    L: float,
    bearing_A: float,
    bearing_B: float,
    point_loads: List[PointLoad],
    udls: List[UDL],
    applied_moments: List[AppliedMoment],
    axial_loads: List[AxialLoad],
    segments: List[ShaftSegment],
    plane: str = "y",
) -> Tuple[float, float]:
    """
    Solve for reaction forces at bearing A and B using Macaulay's method.
    plane: 'y' or 'z'  (solve each transverse plane independently).
    Returns (R_A, R_B).
    """
    # Collect external forces in requested plane
    Ftot  = 0.0  # sum of external transverse forces
    Mtot_A = 0.0  # moment about A from external forces

    for pl in point_loads:
        F = pl.Fy if plane == "y" else pl.Fz
        Ftot   += F
        Mtot_A += F * (pl.x - bearing_A)

    for udl in udls:
        w  = udl.wy if plane == "y" else udl.wz
        L_udl = udl.x_end - udl.x_start
        F_udl = w * L_udl
        xc_udl = (udl.x_start + udl.x_end) / 2
        Ftot   += F_udl
        Mtot_A += F_udl * (xc_udl - bearing_A)

    for am in applied_moments:
        if plane == "y":
            Mtot_A += am.Mz
        else:
            Mtot_A += am.My

    # Eccentricity-induced moments from axial loads
    for al in axial_loads:
        if plane == "y" and al.eccentricity_y:
            M_e = al.F * al.eccentricity_y
            Mtot_A += M_e
        if plane == "z" and al.eccentricity_z:
            M_e = al.F * al.eccentricity_z
            Mtot_A += M_e

    # Moment equilibrium about A  →  R_B
    dAB = bearing_B - bearing_A
    if abs(dAB) < 1e-12:
        return 0.0, 0.0
    R_B = -Mtot_A / dAB
    R_A = -Ftot - R_B
    return R_A, R_B


def compute_SFD_BMD(
    xs: np.ndarray,
    bearing_A: float,
    bearing_B: float,
    R_Ay: float, R_By: float,
    R_Az: float, R_Bz: float,
    point_loads: List[PointLoad],
    udls: List[UDL],
    applied_moments: List[AppliedMoment],
    axial_loads: List[AxialLoad],
):
    """
    Evaluate V(x), M(x) in both planes and T(x) using singularity functions.
    Returns arrays: Vy, Vz, My, Mz, T, Fx_axial
    """
    n = len(xs)
    Vy = np.zeros(n)
    Vz = np.zeros(n)
    BMy = np.zeros(n)
    BMz = np.zeros(n)
    T   = np.zeros(n)
    Fx  = np.zeros(n)

    # Reactions at A
    Vy  += R_Ay * mac(xs, bearing_A, 0)
    BMy += R_Ay * mac(xs, bearing_A, 1)
    Vz  += R_Az * mac(xs, bearing_A, 0)
    BMz += R_Az * mac(xs, bearing_A, 1)

    # Reactions at B
    Vy  += R_By * mac(xs, bearing_B, 0)
    BMy += R_By * mac(xs, bearing_B, 1)
    Vz  += R_Bz * mac(xs, bearing_B, 0)
    BMz += R_Bz * mac(xs, bearing_B, 1)

    # Point loads
    for pl in point_loads:
        Vy  += pl.Fy * mac(xs, pl.x, 0)
        BMy += pl.Fy * mac(xs, pl.x, 1)
        Vz  += pl.Fz * mac(xs, pl.x, 0)
        BMz += pl.Fz * mac(xs, pl.x, 1)

    # UDLs
    for udl in udls:
        Vy  += udl.wy * mac(xs, udl.x_start, 1) - udl.wy * mac(xs, udl.x_end, 1)
        BMy += udl.wy * mac(xs, udl.x_start, 2) / 2 - udl.wy * mac(xs, udl.x_end, 2) / 2
        Vz  += udl.wz * mac(xs, udl.x_start, 1) - udl.wz * mac(xs, udl.x_end, 1)
        BMz += udl.wz * mac(xs, udl.x_start, 2) / 2 - udl.wz * mac(xs, udl.x_end, 2) / 2

    # Applied moments
    for am in applied_moments:
        BMy += am.My * mac(xs, am.x, 0)
        BMz += am.Mz * mac(xs, am.x, 0)
        # Torsion
        T   += am.Mx * mac(xs, am.x, 0)

    # Axial loads (and their eccentricity moments)
    for al in axial_loads:
        Fx  += al.F * mac(xs, al.x, 0)
        if al.eccentricity_y:
            BMy += al.F * al.eccentricity_y * mac(xs, al.x, 0)
        if al.eccentricity_z:
            BMz += al.F * al.eccentricity_z * mac(xs, al.x, 0)

    # Resultant bending moment
    BM_res = np.sqrt(BMy**2 + BMz**2)
    V_res  = np.sqrt(Vy**2  + Vz**2)

    return Vy, Vz, BMy, BMz, BM_res, V_res, T, Fx


def compute_stresses(
    xs: np.ndarray,
    segments: List[ShaftSegment],
    Vy, Vz, BMy, BMz, BM_res, V_res, T, Fx,
):
    """
    For each x compute:
      - σ_bending  = M·c / I
      - σ_axial    = F / A
      - τ_torsion  = T·c / J
      - τ_transverse = V·Q / (I·b)
      - σ_vonMises
      - τ_Tresca
    """
    n = len(xs)
    sigma_b = np.zeros(n)
    sigma_a = np.zeros(n)
    tau_t   = np.zeros(n)
    tau_v   = np.zeros(n)

    for i, x in enumerate(xs):
        seg = find_segment(x, segments)
        A, I, J, c, Q, b = get_section_props(seg)
        if I < 1e-30: continue
        sigma_b[i] = BM_res[i] * c / I if I > 0 else 0
        sigma_a[i] = Fx[i]    / A if A > 0 else 0
        tau_t[i]   = T[i]     * c / J if J > 0 else 0
        tau_v[i]   = V_res[i] * Q / (I * b) if (I * b) > 0 else 0

    sigma_total = sigma_b + sigma_a
    tau_total   = np.sqrt(tau_t**2 + tau_v**2)

    # Von Mises  σ_vm = sqrt(σ²  + 3τ²)
    sigma_vm  = np.sqrt(sigma_total**2 + 3 * tau_total**2)
    # Tresca    τ_max = sqrt((σ/2)² + τ²)
    tau_tresca = np.sqrt((sigma_total / 2)**2 + tau_total**2)

    return sigma_b, sigma_a, tau_t, tau_v, sigma_total, tau_total, sigma_vm, tau_tresca


# ─────────────────────────────────────────────────────────────────────────────
# PLOTLY THEME HELPER
# ─────────────────────────────────────────────────────────────────────────────
PLOTLY_LAYOUT = dict(
    paper_bgcolor=CARD_BG,
    plot_bgcolor=DARK_BG,
    font=dict(family="JetBrains Mono, monospace", color=TEXT, size=11),
    xaxis=dict(gridcolor=BORDER, zerolinecolor=BORDER, color=TEXT),
    yaxis=dict(gridcolor=BORDER, zerolinecolor=BORDER, color=TEXT),
    legend=dict(bgcolor=CARD_BG, bordercolor=BORDER, borderwidth=1),
    margin=dict(l=50, r=20, t=40, b=40),
)

def styled_fig(**kwargs):
    fig = go.Figure(**kwargs)
    fig.update_layout(**PLOTLY_LAYOUT)
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# CROSS-SECTION STRESS VISUALIZER (Matplotlib → st.pyplot)
# ─────────────────────────────────────────────────────────────────────────────
def plot_cross_section(seg: ShaftSegment, sigma_at_x, tau_at_x, sigma_y_Sy):
    D = seg.outer_d
    d = seg.inner_d
    R = D / 2

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5))
    fig.patch.set_facecolor(CARD_BG)
    for ax in axes:
        ax.set_facecolor(DARK_BG)
        ax.tick_params(colors=TEXT)
        for spine in ax.spines.values():
            spine.set_edgecolor(BORDER)

    # ── LEFT: cross-section geometry ──
    ax0 = axes[0]
    theta = np.linspace(0, 2*np.pi, 300)
    ax0.fill(R*np.cos(theta), R*np.sin(theta), color="#1e3a5f", zorder=1)
    if d > 0:
        ax0.fill((d/2)*np.cos(theta), (d/2)*np.sin(theta), color=DARK_BG, zorder=2)
    ax0.plot(R*np.cos(theta), R*np.sin(theta), color=ACCENT2, lw=1.5, zorder=3)
    if d > 0:
        ax0.plot((d/2)*np.cos(theta), (d/2)*np.sin(theta), color=ACCENT2, lw=1.5, zorder=3)

    # Stress gradient overlay (bending – top/bottom)
    for yy in np.linspace(-R, R, 15):
        if d > 0 and abs(yy) < d/2: continue
        half_w = np.sqrt(max(R**2 - yy**2, 0))
        if d > 0:
            half_wi = np.sqrt(max((d/2)**2 - yy**2, 0)) if abs(yy) < d/2 else 0
        else:
            half_wi = 0
        ratio = abs(yy) / R
        color = plt.cm.RdYlGn_r(ratio)
        ax0.fill_betweenx([yy-R/30, yy+R/30], -half_w, -half_wi, color=color, alpha=0.6, zorder=4)
        ax0.fill_betweenx([yy-R/30, yy+R/30],  half_wi,  half_w,  color=color, alpha=0.6, zorder=4)

    ax0.set_xlim(-R*1.4, R*1.4); ax0.set_ylim(-R*1.4, R*1.4)
    ax0.set_aspect('equal')
    ax0.set_title("Cross-Section", color=TEXT, fontsize=10, fontweight='bold')
    ax0.set_xlabel("z (m)", color=SUBTEXT, fontsize=8)
    ax0.set_ylabel("y (m)", color=SUBTEXT, fontsize=8)

    # Colourbar
    sm = plt.cm.ScalarMappable(cmap='RdYlGn_r', norm=plt.Normalize(0, 1))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax0, shrink=0.7)
    cbar.set_label("σ / σ_max", color=SUBTEXT, fontsize=8)
    cbar.ax.yaxis.set_tick_params(color=SUBTEXT)
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color=TEXT, fontsize=7)

    # ── MIDDLE: bending stress distribution ──
    ax1 = axes[1]
    ys = np.linspace(-R, R, 200)
    A, I, J, c, Q, b = get_section_props(seg)
    sigma_dist = sigma_at_x * ys / R   # linear through thickness
    ax1.fill_betweenx(ys, 0, sigma_dist / 1e6,
                      where=(sigma_dist > 0), color=ACCENT, alpha=0.7, label="+σ (tension)")
    ax1.fill_betweenx(ys, 0, sigma_dist / 1e6,
                      where=(sigma_dist < 0), color=ACCENT2, alpha=0.7, label="-σ (compression)")
    ax1.axvline(0, color=BORDER, lw=1)
    ax1.set_title("Bending Stress σ", color=TEXT, fontsize=10, fontweight='bold')
    ax1.set_xlabel("σ (MPa)", color=SUBTEXT, fontsize=8)
    ax1.set_ylabel("y (m)", color=SUBTEXT, fontsize=8)
    ax1.legend(fontsize=7, facecolor=CARD_BG, edgecolor=BORDER, labelcolor=TEXT)
    ax1.set_ylim(-R*1.1, R*1.1)

    # ── RIGHT: shear stress distribution ──
    ax2 = axes[2]
    # Parabolic shear distribution  τ(y) = (V/I)·Q(y)/b(y)
    tau_dist = []
    ys_tau = np.linspace(-R, R, 200)
    for yy in ys_tau:
        y_abs = abs(yy)
        if y_abs > R: tau_dist.append(0.0); continue
        # Q from y to R
        if d == 0:
            Q_y = (2/3) * (R**3 - y_abs**3)
            b_y = 2 * np.sqrt(max(R**2 - y_abs**2, 0))
        else:
            r_inner = d / 2
            if y_abs < r_inner:
                Q_y = 0; b_y = D - d
            else:
                Q_y = (2/3) * (R**3 - y_abs**3) - (2/3) * (r_inner**3 - min(y_abs, r_inner)**3)
                b_y = 2 * np.sqrt(max(R**2 - y_abs**2, 0))
        tv = tau_at_x * Q_y / Q if Q > 0 else 0
        tau_dist.append(tv)

    tau_dist = np.array(tau_dist)
    ax2.fill_betweenx(ys_tau, 0, tau_dist / 1e6, color=ACCENT3, alpha=0.7, label="τ (shear)")
    ax2.axvline(0, color=BORDER, lw=1)
    ax2.set_title("Shear Stress τ", color=TEXT, fontsize=10, fontweight='bold')
    ax2.set_xlabel("τ (MPa)", color=SUBTEXT, fontsize=8)
    ax2.set_ylabel("y (m)", color=SUBTEXT, fontsize=8)
    ax2.legend(fontsize=7, facecolor=CARD_BG, edgecolor=BORDER, labelcolor=TEXT)
    ax2.set_ylim(-R*1.1, R*1.1)

    plt.tight_layout(pad=1.5)
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# SHAFT GEOMETRY 2D SCHEMATIC
# ─────────────────────────────────────────────────────────────────────────────
def plot_shaft_schematic(
    segments: List[ShaftSegment],
    bearing_A: float, bearing_B: float,
    point_loads: List[PointLoad],
    udls: List[UDL],
    applied_moments: List[AppliedMoment],
    axial_loads: List[AxialLoad],
):
    L_total = segments[-1].x_end
    max_r = max(s.outer_d / 2 for s in segments)

    fig, ax = plt.subplots(figsize=(13, 3.5))
    fig.patch.set_facecolor(CARD_BG)
    ax.set_facecolor(DARK_BG)
    ax.tick_params(colors=TEXT)
    for spine in ax.spines.values():
        spine.set_edgecolor(BORDER)

    # Draw segments
    for seg in segments:
        r = seg.outer_d / 2
        ri = seg.inner_d / 2
        rect = patches.Rectangle(
            (seg.x_start, -r), seg.x_end - seg.x_start, 2*r,
            linewidth=1.2, edgecolor=ACCENT2, facecolor="#1e3a5f", zorder=2
        )
        ax.add_patch(rect)
        if ri > 0:
            rect_h = patches.Rectangle(
                (seg.x_start, -ri), seg.x_end - seg.x_start, 2*ri,
                linewidth=0, facecolor=DARK_BG, zorder=3
            )
            ax.add_patch(rect_h)

    # Bearings
    for bx, label in [(bearing_A, "A"), (bearing_B, "B")]:
        seg = find_segment(bx, segments)
        r   = seg.outer_d / 2
        tri = patches.RegularPolygon(
            (bx, -r - max_r*0.35), numVertices=3, radius=max_r*0.22,
            orientation=np.pi, color=ACCENT3, zorder=5
        )
        ax.add_patch(tri)
        ax.text(bx, -r - max_r*0.75, f"Bearing {label}",
                ha='center', va='top', color=ACCENT3,
                fontsize=7, fontfamily='monospace', fontweight='bold')
        ax.plot([bx, bx], [-r, r], color=ACCENT3, lw=1.5, ls='--', alpha=0.5, zorder=4)

    # Point loads
    for pl in point_loads:
        F  = pl.Fy
        if abs(F) < 1e-9: continue
        seg = find_segment(pl.x, segments)
        r   = seg.outer_d / 2
        top = max_r * 0.3
        sign = 1 if F > 0 else -1
        ax.annotate("", xy=(pl.x, sign * r),
                    xytext=(pl.x, sign * (r + top)),
                    arrowprops=dict(arrowstyle='->', color=ACCENT, lw=2), zorder=6)
        ax.text(pl.x, sign * (r + top + max_r*0.05),
                f"{abs(F/1000):.1f}kN",
                ha='center', va='bottom' if sign > 0 else 'top',
                color=ACCENT, fontsize=7, fontfamily='monospace')

    # UDLs
    for udl in udls:
        w = udl.wy
        if abs(w) < 1e-9: continue
        seg = find_segment((udl.x_start + udl.x_end)/2, segments)
        r   = seg.outer_d / 2
        top = max_r * 0.25
        sign = 1 if w > 0 else -1
        xs_udl = np.linspace(udl.x_start, udl.x_end, 12)
        for xp in xs_udl:
            ax.annotate("", xy=(xp, sign*r),
                        xytext=(xp, sign*(r+top)),
                        arrowprops=dict(arrowstyle='->', color=WARN, lw=1.2), zorder=6)
        ax.plot([udl.x_start, udl.x_end], [sign*(r+top), sign*(r+top)],
                color=WARN, lw=2, zorder=6)
        ax.text((udl.x_start+udl.x_end)/2, sign*(r+top+max_r*0.05),
                f"{abs(w/1000):.1f}kN/m",
                ha='center', color=WARN, fontsize=7, fontfamily='monospace')

    # Torques (curved arrows)
    for am in applied_moments:
        if abs(am.Mx) < 1e-9: continue
        theta_arc = np.linspace(0.3, 2*np.pi - 0.3, 60)
        r_arc = max_r * 0.6
        ax.plot(am.x + r_arc * 0.15 * np.cos(theta_arc),
                r_arc * np.sin(theta_arc),
                color="#c3a6ff", lw=2, zorder=6)
        ax.text(am.x + r_arc*0.15, r_arc + max_r*0.05,
                f"T={am.Mx/1000:.1f}kN·m", ha='center',
                color="#c3a6ff", fontsize=7, fontfamily='monospace')

    # Axial loads
    for al in axial_loads:
        sign = 1 if al.F > 0 else -1
        ax.annotate("", xy=(al.x, 0),
                    xytext=(al.x - sign*max_r*0.5, 0),
                    arrowprops=dict(arrowstyle='->', color="#ffa657", lw=2), zorder=6)
        ax.text(al.x - sign*max_r*0.6, max_r*0.05,
                f"{'T' if sign>0 else 'C'}={abs(al.F/1000):.1f}kN",
                ha='center', color="#ffa657", fontsize=7, fontfamily='monospace')

    ax.set_xlim(-max_r * 0.8, L_total + max_r * 0.8)
    ax.set_ylim(-max_r * 1.4, max_r * 1.4)
    ax.set_aspect('equal')
    ax.set_xlabel("Shaft Length x (m)", color=SUBTEXT, fontsize=8)
    ax.set_title("Shaft Geometry & Loading Schematic", color=TEXT, fontsize=10, fontweight='bold')
    plt.tight_layout()
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# MAIN APP
# ─────────────────────────────────────────────────────────────────────────────
def main():
    # ── HEADER ──────────────────────────────────────────────────────────────
    st.markdown("""
    <div style="border-bottom:2px solid #f78166; padding-bottom:12px; margin-bottom:20px;">
      <h1 style="margin:0; font-size:2.1rem;">⚙ ShaftAnalysisPro</h1>
      <p style="color:#8b949e; font-family:'JetBrains Mono',monospace; font-size:0.8rem; margin:4px 0 0 0;">
        Singularity Functions · Macaulay's Method · Von Mises · Tresca · Step Shafts
      </p>
    </div>
    """, unsafe_allow_html=True)

    # ════════════════════════════════════════════════════════════════════════
    # SIDEBAR – ALL INPUTS
    # ════════════════════════════════════════════════════════════════════════
    with st.sidebar:
        st.markdown('<div class="section-tag">Material</div>', unsafe_allow_html=True)
        mat_preset = st.selectbox("Material Preset", [
            "Custom", "AISI 1045 Steel", "AISI 4140 Steel",
            "Aluminum 6061-T6", "Titanium Ti-6Al-4V"
        ])
        MAT = {
            "AISI 1045 Steel":     (310e6, 205e9, 0.29),
            "AISI 4140 Steel":     (655e6, 207e9, 0.30),
            "Aluminum 6061-T6":    (276e6, 69e9,  0.33),
            "Titanium Ti-6Al-4V":  (880e6, 114e9, 0.34),
            "Custom":              (300e6, 200e9, 0.30),
        }
        Sy_def, E_def, nu_def = MAT[mat_preset]
        col1, col2 = st.columns(2)
        with col1:
            Sy  = st.number_input("Yield Strength (MPa)", 50.0, 2000.0, Sy_def/1e6, 10.0) * 1e6
            E   = st.number_input("Young's Mod (GPa)",    10.0, 400.0,  E_def/1e9,  5.0)  * 1e9
        with col2:
            nu  = st.number_input("Poisson's Ratio",      0.10, 0.50,   nu_def,     0.01)
            FOS_target = st.number_input("Target FOS", 1.0, 5.0, 2.0, 0.1)

        st.markdown("---")
        st.markdown('<div class="section-tag">Shaft Geometry</div>', unsafe_allow_html=True)
        shaft_type = st.selectbox("Shaft Type", ["Solid – Single", "Hollow – Single", "Step Shaft (3-segment)"])

        # Build segments
        segments: List[ShaftSegment] = []
        if shaft_type == "Solid – Single":
            L   = st.slider("Shaft Length (m)", 0.2, 5.0, 1.0, 0.05)
            D   = st.slider("Diameter (mm)", 10, 300, 50, 5) / 1000
            segments.append(ShaftSegment(0, L, D, 0.0))
        elif shaft_type == "Hollow – Single":
            L   = st.slider("Shaft Length (m)", 0.2, 5.0, 1.0, 0.05)
            Do  = st.slider("Outer Ø (mm)", 20, 300, 60, 5)  / 1000
            Di  = st.slider("Inner Ø (mm)", 5,  280, 30, 5)  / 1000
            Di  = min(Di, Do * 0.9)
            segments.append(ShaftSegment(0, L, Do, Di))
        else:  # Step shaft
            L   = st.slider("Total Length (m)", 0.5, 5.0, 1.5, 0.05)
            st.markdown("*Segment 1 (left)*")
            L1  = st.slider("L1 (m)",  0.1, L-0.2, L/3, 0.05)
            D1  = st.slider("D1 (mm)", 20, 300, 60, 5) / 1000
            h1  = st.checkbox("Hollow S1")
            di1 = (st.slider("Di1 (mm)", 5, 280, 30, 5) / 1000 if h1 else 0.0)
            st.markdown("*Segment 2 (middle)*")
            L2  = st.slider("L2 (m)",  0.1, L-L1-0.1, (L-L1)/2, 0.05)
            D2  = st.slider("D2 (mm)", 20, 300, 80, 5) / 1000
            h2  = st.checkbox("Hollow S2")
            di2 = (st.slider("Di2 (mm)", 5, 280, 40, 5) / 1000 if h2 else 0.0)
            st.markdown("*Segment 3 (right)*")
            D3  = st.slider("D3 (mm)", 20, 300, 50, 5) / 1000
            h3  = st.checkbox("Hollow S3")
            di3 = (st.slider("Di3 (mm)", 5, 280, 25, 5) / 1000 if h3 else 0.0)
            L3  = max(L - L1 - L2, 0.05)
            segments.append(ShaftSegment(0,       L1,    D1, di1))
            segments.append(ShaftSegment(L1,      L1+L2, D2, di2))
            segments.append(ShaftSegment(L1+L2,   L,     D3, di3))

        L_total = segments[-1].x_end

        st.markdown("---")
        st.markdown('<div class="section-tag">Supports</div>', unsafe_allow_html=True)
        bearing_A = st.slider("Bearing A (m)", 0.0, float(L_total)*0.45, 0.0, 0.01)
        bearing_B = st.slider("Bearing B (m)", float(L_total)*0.55, float(L_total), float(L_total), 0.01)
        bearing_B = max(bearing_B, bearing_A + 0.05)

        st.markdown("---")
        st.markdown('<div class="section-tag">Loads</div>', unsafe_allow_html=True)

        # ── POINT LOADS ──
        with st.expander("Point Loads (Fy, Fz)"):
            n_pl = st.number_input("# of Point Loads", 0, 8, 1)
            point_loads: List[PointLoad] = []
            for i in range(int(n_pl)):
                st.markdown(f"**Load {i+1}**")
                xp  = st.slider(f"x_{i+1} (m)", 0.0, float(L_total), float(L_total)/2, 0.01, key=f"plx{i}")
                Fy  = st.number_input(f"Fy_{i+1} (N)", -1e6, 1e6, -5000.0, 100.0, key=f"ply{i}")
                Fz  = st.number_input(f"Fz_{i+1} (N)", -1e6, 1e6, 0.0,     100.0, key=f"plz{i}")
                point_loads.append(PointLoad(xp, Fy, Fz))

        # ── UDL ──
        with st.expander("Uniformly Distributed Loads"):
            n_udl = st.number_input("# of UDLs", 0, 5, 0)
            udls: List[UDL] = []
            for i in range(int(n_udl)):
                st.markdown(f"**UDL {i+1}**")
                xs_u = st.slider(f"x_start_{i+1} (m)", 0.0, float(L_total), 0.0,              0.01, key=f"uds{i}")
                xe_u = st.slider(f"x_end_{i+1}   (m)", 0.0, float(L_total), float(L_total)/2, 0.01, key=f"ude{i}")
                wy_u = st.number_input(f"wy_{i+1} (N/m)", -1e5, 1e5, -2000.0, 100.0, key=f"udwy{i}")
                wz_u = st.number_input(f"wz_{i+1} (N/m)", -1e5, 1e5, 0.0,     100.0, key=f"udwz{i}")
                udls.append(UDL(xs_u, xe_u, wy_u, wz_u))

        # ── MOMENTS & TORQUES ──
        with st.expander("Applied Moments & Torques"):
            n_am = st.number_input("# of Applied Moments", 0, 5, 1)
            applied_moments: List[AppliedMoment] = []
            for i in range(int(n_am)):
                st.markdown(f"**Moment {i+1}**")
                xm  = st.slider(f"x_m{i+1} (m)", 0.0, float(L_total), float(L_total)/2, 0.01, key=f"amx{i}")
                Mx  = st.number_input(f"Torque T_{i+1} (N·m)",   -5000.0, 5000.0, 500.0, 10.0, key=f"aMx{i}")
                My  = st.number_input(f"Bend My_{i+1} (N·m)",    -5000.0, 5000.0, 0.0,   10.0, key=f"aMy{i}")
                Mz  = st.number_input(f"Bend Mz_{i+1} (N·m)",    -5000.0, 5000.0, 0.0,   10.0, key=f"aMz{i}")
                applied_moments.append(AppliedMoment(xm, My, Mz, Mx))

        # ── AXIAL LOADS ──
        with st.expander("Axial Loads (± Eccentric)"):
            n_al = st.number_input("# of Axial Loads", 0, 5, 0)
            axial_loads: List[AxialLoad] = []
            for i in range(int(n_al)):
                st.markdown(f"**Axial {i+1}**")
                xa  = st.slider(f"x_a{i+1} (m)", 0.0, float(L_total), 0.0,  0.01, key=f"alx{i}")
                Fa  = st.number_input(f"F_a{i+1} (N)",    -1e5, 1e5, 0.0, 100.0,  key=f"alF{i}")
                ey  = st.number_input(f"Ecc ey_{i+1} (m)", -0.2, 0.2, 0.0, 0.001, key=f"aley{i}")
                ez  = st.number_input(f"Ecc ez_{i+1} (m)", -0.2, 0.2, 0.0, 0.001, key=f"alez{i}")
                axial_loads.append(AxialLoad(xa, Fa, ey, ez))

        st.markdown("---")
        st.markdown('<div class="section-tag">Analysis</div>', unsafe_allow_html=True)
        n_pts = st.slider("Resolution (points)", 200, 2000, 800, 100)
        x_query = st.slider("Cross-section @ x (m)", 0.0, float(L_total), float(L_total)/2, float(L_total)/200)

    # ════════════════════════════════════════════════════════════════════════
    # COMPUTATION
    # ════════════════════════════════════════════════════════════════════════
    xs = np.linspace(0, L_total, n_pts)

    R_Ay, R_By = build_equations(L_total, bearing_A, bearing_B,
                                 point_loads, udls, applied_moments, axial_loads,
                                 segments, plane="y")
    R_Az, R_Bz = build_equations(L_total, bearing_A, bearing_B,
                                 point_loads, udls, applied_moments, axial_loads,
                                 segments, plane="z")

    Vy, Vz, BMy, BMz, BM_res, V_res, T, Fx = compute_SFD_BMD(
        xs, bearing_A, bearing_B, R_Ay, R_By, R_Az, R_Bz,
        point_loads, udls, applied_moments, axial_loads)

    (sigma_b, sigma_a, tau_t, tau_v,
     sigma_total, tau_total, sigma_vm, tau_tresca) = compute_stresses(
        xs, segments, Vy, Vz, BMy, BMz, BM_res, V_res, T, Fx)

    FOS_vm     = Sy / (sigma_vm + 1e-9)
    FOS_tresca = Sy / (2 * tau_tresca + 1e-9)

    # Critical section
    crit_idx_vm = np.argmin(FOS_vm)
    crit_x_vm   = xs[crit_idx_vm]
    crit_FOS_vm = FOS_vm[crit_idx_vm]
    crit_idx_tr = np.argmin(FOS_tresca)
    crit_x_tr   = xs[crit_idx_tr]
    crit_FOS_tr = FOS_tresca[crit_idx_tr]

    # ════════════════════════════════════════════════════════════════════════
    # MAIN PANEL TABS
    # ════════════════════════════════════════════════════════════════════════
    tabs = st.tabs([
        "📊 SFD / BMD",
        "🔬 Stresses",
        "🛡️ Failure Analysis",
        "🔭 Cross-Section",
        "📋 Summary",
    ])

    # ── TAB 1 : SFD / BMD ────────────────────────────────────────────────────
    with tabs[0]:
        st.markdown('<div class="section-tag">Reactions</div>', unsafe_allow_html=True)
        col1, col2, col3, col4 = st.columns(4)
        def metric(c, label, val, unit):
            c.markdown(f"""
            <div class='metric-box'>
              <div class='metric-val'>{val:.2f}</div>
              <div class='metric-label'>{label} ({unit})</div>
            </div>""", unsafe_allow_html=True)

        metric(col1, "R_Ay", R_Ay/1000, "kN")
        metric(col2, "R_By", R_By/1000, "kN")
        metric(col3, "R_Az", R_Az/1000, "kN")
        metric(col4, "R_Bz", R_Bz/1000, "kN")

        # Shaft schematic
        st.markdown("### Schematic")
        fig_schema = plot_shaft_schematic(
            segments, bearing_A, bearing_B,
            point_loads, udls, applied_moments, axial_loads)
        st.pyplot(fig_schema, use_container_width=True)
        plt.close(fig_schema)

        # SFD / BMD Plotly
        st.markdown("### Shear Force & Bending Moment Diagrams")
        fig_sfd = make_subplots(
            rows=2, cols=2,
            subplot_titles=["Shear Force Vy", "Shear Force Vz",
                            "Bending Moment My", "Bending Moment Mz"],
            vertical_spacing=0.14, horizontal_spacing=0.08,
        )
        colors_sfd = [ACCENT, ACCENT2, ACCENT3, WARN]
        pairs = [(Vy/1000, "Vy (kN)", 1, 1),  (Vz/1000, "Vz (kN)", 1, 2),
                 (BMy/1000, "My (kN·m)", 2, 1), (BMz/1000, "Mz (kN·m)", 2, 2)]
        for (ydata, nm, r, c), col in zip(pairs, colors_sfd):
            fig_sfd.add_trace(
                go.Scatter(x=xs, y=ydata, name=nm,
                           line=dict(color=col, width=2),
                           fill='tozeroy', fillcolor=col.replace("#", "rgba(").replace(")", ",0.15)") if "#" in col else col),
                row=r, col=c)
            fig_sfd.add_hline(y=0, line_width=1, line_color=BORDER, row=r, col=c)
            for bx, bl in [(bearing_A, "A"), (bearing_B, "B")]:
                fig_sfd.add_vline(x=bx, line_width=1, line_dash="dot",
                                  line_color=ACCENT3, row=r, col=c)
        fig_sfd.update_layout(**PLOTLY_LAYOUT, height=480,
                               title="SFD & BMD (Macaulay's Method)")
        for i in range(1, 5):
            fig_sfd.update_xaxes(title_text="x (m)", **{}, row=(i-1)//2+1, col=(i-1)%2+1)
        st.plotly_chart(fig_sfd, use_container_width=True)

        # Torque & Axial
        st.markdown("### Torque & Axial Force Diagrams")
        fig_ta = make_subplots(rows=1, cols=2,
                               subplot_titles=["Torque T(x)", "Axial Force Fx(x)"])
        fig_ta.add_trace(go.Scatter(x=xs, y=T/1000, name="Torque (kN·m)",
                                    line=dict(color="#c3a6ff", width=2),
                                    fill='tozeroy', fillcolor="rgba(195,166,255,0.15)"), row=1, col=1)
        fig_ta.add_trace(go.Scatter(x=xs, y=Fx/1000, name="Axial (kN)",
                                    line=dict(color="#ffa657", width=2),
                                    fill='tozeroy', fillcolor="rgba(255,166,87,0.15)"), row=1, col=2)
        fig_ta.update_layout(**PLOTLY_LAYOUT, height=280)
        st.plotly_chart(fig_ta, use_container_width=True)

    # ── TAB 2 : STRESSES ─────────────────────────────────────────────────────
    with tabs[1]:
        st.markdown("### Normal & Shear Stress Distributions Along Shaft")
        fig_s = make_subplots(rows=2, cols=2,
                              subplot_titles=["Bending Stress σ_b", "Axial Stress σ_a",
                                              "Torsional Shear τ_t", "Transverse Shear τ_v (VQ/Ib)"],
                              vertical_spacing=0.14, horizontal_spacing=0.08)
        pairs_s = [
            (sigma_b/1e6, "σ_b (MPa)", ACCENT, 1, 1),
            (sigma_a/1e6, "σ_a (MPa)", "#ffa657", 1, 2),
            (tau_t/1e6,   "τ_t (MPa)", "#c3a6ff", 2, 1),
            (tau_v/1e6,   "τ_v (MPa)", ACCENT3,   2, 2),
        ]
        for ydata, nm, col, r, c in pairs_s:
            fig_s.add_trace(
                go.Scatter(x=xs, y=ydata, name=nm,
                           line=dict(color=col, width=2),
                           fill='tozeroy'),
                row=r, col=c)
            fig_s.add_hline(y=0, line_width=1, line_color=BORDER, row=r, col=c)
            for bx in [bearing_A, bearing_B]:
                fig_s.add_vline(x=bx, line_width=1, line_dash="dot",
                                line_color=ACCENT3, row=r, col=c)
            # Yield line for normal stresses
            if r == 1:
                fig_s.add_hline(y=Sy/1e6, line_width=1, line_color=ACCENT,
                                line_dash="dash", row=r, col=c)
        fig_s.update_layout(**PLOTLY_LAYOUT, height=480,
                             title="Stress Components (Superposition Applied)")
        st.plotly_chart(fig_s, use_container_width=True)

        # Combined stress
        st.markdown("### Combined (Total) Normal + Shear Stress")
        fig_comb = go.Figure()
        fig_comb.add_trace(go.Scatter(x=xs, y=sigma_total/1e6,
                                      name="Total Normal σ (MPa)",
                                      line=dict(color=ACCENT, width=2.5),
                                      fill='tozeroy', fillcolor="rgba(247,129,102,0.12)"))
        fig_comb.add_trace(go.Scatter(x=xs, y=tau_total/1e6,
                                      name="Total Shear τ (MPa)",
                                      line=dict(color=ACCENT2, width=2.5),
                                      fill='tozeroy', fillcolor="rgba(121,192,255,0.12)"))
        fig_comb.add_hline(y=Sy/1e6, line_width=1.5, line_dash="dash",
                           line_color=ACCENT3,
                           annotation_text=f"Sy={Sy/1e6:.0f} MPa",
                           annotation_font_color=ACCENT3)
        fig_comb.update_layout(**PLOTLY_LAYOUT, height=300,
                                xaxis_title="x (m)", yaxis_title="Stress (MPa)")
        st.plotly_chart(fig_comb, use_container_width=True)

    # ── TAB 3 : FAILURE ANALYSIS ─────────────────────────────────────────────
    with tabs[2]:
        st.markdown("### Von Mises & Tresca Stress — Factor of Safety")

        # Stress vs yield
        fig_fail = make_subplots(rows=2, cols=1,
                                 subplot_titles=["Von Mises & Tresca Equivalent Stresses",
                                                 "Factor of Safety Along Shaft"],
                                 vertical_spacing=0.12)
        fig_fail.add_trace(go.Scatter(x=xs, y=sigma_vm/1e6, name="Von Mises σ_vm",
                                      line=dict(color=ACCENT, width=2.5)), row=1, col=1)
        fig_fail.add_trace(go.Scatter(x=xs, y=2*tau_tresca/1e6, name="Tresca 2τ_max",
                                      line=dict(color=ACCENT2, width=2.5, dash="dot")), row=1, col=1)
        fig_fail.add_hline(y=Sy/1e6, line_width=2, line_color=ACCENT3, line_dash="dash",
                           annotation_text=f"Sy = {Sy/1e6:.0f} MPa",
                           annotation_font_color=ACCENT3, row=1, col=1)

        # FOS
        fos_cap = np.clip(FOS_vm, 0, 10)
        fos_tr_cap = np.clip(FOS_tresca, 0, 10)
        fig_fail.add_trace(go.Scatter(x=xs, y=fos_cap, name="FOS (Von Mises)",
                                      line=dict(color=ACCENT3, width=2.5),
                                      fill='tozeroy', fillcolor="rgba(86,211,100,0.10)"), row=2, col=1)
        fig_fail.add_trace(go.Scatter(x=xs, y=fos_tr_cap, name="FOS (Tresca)",
                                      line=dict(color=WARN, width=2, dash="dot")), row=2, col=1)
        fig_fail.add_hline(y=FOS_target, line_width=1.5, line_color=ACCENT,
                           line_dash="dash",
                           annotation_text=f"Target FOS = {FOS_target}",
                           annotation_font_color=ACCENT, row=2, col=1)
        # Mark critical
        fig_fail.add_trace(go.Scatter(
            x=[crit_x_vm], y=[min(crit_FOS_vm, 10)],
            mode='markers', marker=dict(color=ACCENT, size=12, symbol="x"),
            name=f"Critical (VMs) @ x={crit_x_vm:.3f}m"), row=2, col=1)

        fig_fail.update_layout(**PLOTLY_LAYOUT, height=560,
                                legend=dict(bgcolor=CARD_BG, bordercolor=BORDER))
        fig_fail.update_xaxes(title_text="x (m)")
        st.plotly_chart(fig_fail, use_container_width=True)

        # Hot-spot 3D-ish surface
        st.markdown("### Hot-Spot Map (FOS Heatmap along Shaft)")
        # Create 2D representation: x vs angular position (theta)
        theta_vals = np.linspace(0, 2*np.pi, 60)
        X, Th = np.meshgrid(xs, theta_vals)
        # Bending stress varies sinusoidally with theta
        # FOS surface:  σ_vm(x, θ) ≈ √((σ_b·sinθ + σ_a)² + 3τ²)
        sigma_b_2d = np.outer(np.ones_like(theta_vals), sigma_b)
        sigma_a_2d = np.outer(np.ones_like(theta_vals), sigma_a)
        tau_t_2d   = np.outer(np.ones_like(theta_vals), tau_t)
        tau_v_2d   = np.outer(np.sin(theta_vals),       tau_v)  # max at θ=π/2
        sin_th     = np.outer(np.sin(theta_vals), np.ones_like(xs))

        sigma_vm_2d = np.sqrt(
            (sigma_b_2d * sin_th + sigma_a_2d)**2 +
            3 * (tau_t_2d + tau_v_2d)**2
        )
        FOS_2d = np.clip(Sy / (sigma_vm_2d + 1e-9), 0, 8)

        fig_hot = go.Figure(data=go.Heatmap(
            x=xs, y=np.degrees(theta_vals),
            z=FOS_2d,
            colorscale=[
                [0.0,  ACCENT],
                [0.25, WARN],
                [0.5,  "#ffd700"],
                [0.75, ACCENT3],
                [1.0,  "#00ffaa"],
            ],
            zmin=1, zmax=5,
            colorbar=dict(title="FOS", tickfont=dict(color=TEXT)),
        ))
        fig_hot.update_layout(**PLOTLY_LAYOUT, height=320,
                              title="FOS Surface (x vs Angular Position θ)",
                              xaxis_title="x (m)",
                              yaxis_title="θ (degrees)")
        st.plotly_chart(fig_hot, use_container_width=True)

        # Critical section banners
        st.markdown("### ⚠️ Critical Section Analysis")
        col1, col2 = st.columns(2)
        with col1:
            clr  = "safe-banner" if crit_FOS_vm >= FOS_target else "critical-banner"
            icon = "✅" if crit_FOS_vm >= FOS_target else "🔴"
            st.markdown(f"""
            <div class="{clr}">
              <b>{icon} Von Mises Critical Point</b><br>
              x = <span style='color:{ACCENT}'>{crit_x_vm:.4f} m</span><br>
              FOS = <span style='color:{ACCENT}'>{crit_FOS_vm:.3f}</span>
              (target: {FOS_target})<br>
              σ_vm = <span style='color:{WARN}'>{sigma_vm[crit_idx_vm]/1e6:.2f} MPa</span>
            </div>""", unsafe_allow_html=True)
        with col2:
            clr  = "safe-banner" if crit_FOS_tr >= FOS_target else "critical-banner"
            icon = "✅" if crit_FOS_tr >= FOS_target else "🔴"
            st.markdown(f"""
            <div class="{clr}">
              <b>{icon} Tresca Critical Point</b><br>
              x = <span style='color:{ACCENT2}'>{crit_x_tr:.4f} m</span><br>
              FOS = <span style='color:{ACCENT2}'>{crit_FOS_tr:.3f}</span>
              (target: {FOS_target})<br>
              τ_max = <span style='color:{WARN}'>{tau_tresca[crit_idx_tr]/1e6:.2f} MPa</span>
            </div>""", unsafe_allow_html=True)

    # ── TAB 4 : CROSS-SECTION ────────────────────────────────────────────────
    with tabs[3]:
        st.markdown(f"### Cross-Section Stress Distribution @ x = {x_query:.3f} m")
        seg_q  = find_segment(x_query, segments)
        # Interpolate values at x_query
        idx_q      = np.argmin(np.abs(xs - x_query))
        svm_q      = sigma_vm[idx_q]
        sb_q       = sigma_b[idx_q]
        sa_q       = sigma_a[idx_q]
        tt_q       = tau_t[idx_q]
        tv_q       = tau_v[idx_q]
        sigma_q    = sigma_total[idx_q]
        tau_q      = tau_total[idx_q]
        FOS_q      = Sy / (svm_q + 1e-9)

        col1, col2, col3, col4 = st.columns(4)
        metric(col1, "σ_bending", sb_q/1e6, "MPa")
        metric(col2, "τ_torsion", tt_q/1e6, "MPa")
        metric(col3, "σ_von Mises", svm_q/1e6, "MPa")
        metric(col4, "FOS @ x", FOS_q, "—")

        fig_cs = plot_cross_section(seg_q, sb_q, tau_q, Sy)
        st.pyplot(fig_cs, use_container_width=True)
        plt.close(fig_cs)

        # Mohr's circle
        st.markdown("### Mohr's Circle @ Selected Section")
        C  = sigma_q / 2
        R_mohr = np.sqrt((sigma_q / 2)**2 + tau_q**2)
        theta_mohr = np.linspace(0, 2*np.pi, 200)
        fig_mohr = go.Figure()
        fig_mohr.add_trace(go.Scatter(
            x=C + R_mohr * np.cos(theta_mohr),
            y=R_mohr * np.sin(theta_mohr),
            mode='lines', line=dict(color=ACCENT2, width=2), name="Mohr's Circle"
        ))
        fig_mohr.add_trace(go.Scatter(
            x=[sigma_q, 0], y=[tau_q, -tau_q],
            mode='markers+lines',
            marker=dict(color=ACCENT, size=10),
            line=dict(color=ACCENT, width=1.5, dash="dot"),
            name="Stress State"
        ))
        fig_mohr.add_trace(go.Scatter(
            x=[C - R_mohr, C + R_mohr], y=[0, 0],
            mode='markers', marker=dict(color=ACCENT3, size=10, symbol='diamond'),
            name=f"σ_principal: {(C-R_mohr)/1e6:.1f}, {(C+R_mohr)/1e6:.1f} MPa"
        ))
        fig_mohr.update_layout(**PLOTLY_LAYOUT, height=400,
                               title="Mohr's Circle (Plane Stress)",
                               xaxis_title="Normal Stress σ (MPa)",
                               yaxis_title="Shear Stress τ (MPa)",
                               xaxis=dict(gridcolor=BORDER, zerolinecolor=TEXT, scaleanchor="y"),
                               yaxis=dict(gridcolor=BORDER, zerolinecolor=TEXT))
        # Axis values in MPa
        fig_mohr.update_traces(
            selector=dict(name="Mohr's Circle"),
            x=(C + R_mohr * np.cos(theta_mohr)) / 1e6,
            y=(R_mohr * np.sin(theta_mohr)) / 1e6,
        )
        fig_mohr.update_traces(
            selector=dict(name="Stress State"),
            x=[sigma_q/1e6, 0], y=[tau_q/1e6, -tau_q/1e6]
        )
        fig_mohr.update_traces(
            selector=dict(name=f"σ_principal: {(C-R_mohr)/1e6:.1f}, {(C+R_mohr)/1e6:.1f} MPa"),
            x=[(C-R_mohr)/1e6, (C+R_mohr)/1e6], y=[0,0]
        )
        st.plotly_chart(fig_mohr, use_container_width=True)

    # ── TAB 5 : SUMMARY ─────────────────────────────────────────────────────
    with tabs[4]:
        st.markdown("### Engineering Report Summary")

        # Segment table
        st.markdown("#### Shaft Segments")
        rows_seg = []
        for i, seg in enumerate(segments):
            A, I, J, c, Q, b = get_section_props(seg)
            rows_seg.append({
                "Segment": i+1,
                "x_start (m)": seg.x_start,
                "x_end (m)": seg.x_end,
                "Outer D (mm)": seg.outer_d*1000,
                "Inner D (mm)": seg.inner_d*1000,
                "A (mm²)": f"{A*1e6:.2f}",
                "I (mm⁴)": f"{I*1e12:.2f}",
                "J (mm⁴)": f"{J*1e12:.2f}",
            })
        st.dataframe(pd.DataFrame(rows_seg), use_container_width=True)

        # Load summary
        st.markdown("#### Applied Loads")
        load_data = []
        for pl in point_loads:
            load_data.append({"Type": "Point Load", "x (m)": pl.x,
                              "Fy (N)": pl.Fy, "Fz (N)": pl.Fz, "Other": "—"})
        for udl in udls:
            load_data.append({"Type": "UDL", "x (m)": f"{udl.x_start}–{udl.x_end}",
                              "Fy (N)": f"wy={udl.wy} N/m", "Fz (N)": f"wz={udl.wz} N/m", "Other": "—"})
        for am in applied_moments:
            load_data.append({"Type": "Moment/Torque", "x (m)": am.x,
                              "Fy (N)": f"My={am.My} N·m", "Fz (N)": f"Mz={am.Mz} N·m",
                              "Other": f"T={am.Mx} N·m"})
        for al in axial_loads:
            load_data.append({"Type": "Axial", "x (m)": al.x,
                              "Fy (N)": f"F={al.F} N", "Fz (N)": "—",
                              "Other": f"ey={al.eccentricity_y}, ez={al.eccentricity_z} m"})
        if load_data:
            st.dataframe(pd.DataFrame(load_data), use_container_width=True)

        # Global extremes
        st.markdown("#### Global Stress Extremes")
        extremes = {
            "Max Bending Stress σ_b (MPa)":    [f"{np.max(np.abs(sigma_b))/1e6:.3f}",
                                                 f"x = {xs[np.argmax(np.abs(sigma_b))]:.4f} m"],
            "Max Torsional Shear τ_t (MPa)":   [f"{np.max(np.abs(tau_t))/1e6:.3f}",
                                                 f"x = {xs[np.argmax(np.abs(tau_t))]:.4f} m"],
            "Max Transverse Shear τ_v (MPa)":  [f"{np.max(np.abs(tau_v))/1e6:.3f}",
                                                 f"x = {xs[np.argmax(np.abs(tau_v))]:.4f} m"],
            "Max Von Mises σ_vm (MPa)":         [f"{np.max(sigma_vm)/1e6:.3f}",
                                                 f"x = {crit_x_vm:.4f} m"],
            "Min FOS (Von Mises)":              [f"{crit_FOS_vm:.4f}",
                                                 f"x = {crit_x_vm:.4f} m"],
            "Min FOS (Tresca)":                 [f"{crit_FOS_tr:.4f}",
                                                 f"x = {crit_x_tr:.4f} m"],
        }
        df_ext = pd.DataFrame(extremes, index=["Value", "Location"]).T
        df_ext.index.name = "Quantity"
        st.dataframe(df_ext, use_container_width=True)

        # Design verdict
        st.markdown("#### Design Verdict")
        if crit_FOS_vm >= FOS_target and crit_FOS_tr >= FOS_target:
            st.markdown(f"""
            <div class="safe-banner">
              ✅ <b>SAFE — Both Von Mises and Tresca criteria satisfied.</b><br>
              Minimum FOS (VM) = {crit_FOS_vm:.3f} &nbsp;|&nbsp;
              Minimum FOS (Tresca) = {crit_FOS_tr:.3f}<br>
              Target FOS = {FOS_target}
            </div>""", unsafe_allow_html=True)
        else:
            which = []
            if crit_FOS_vm < FOS_target:   which.append(f"Von Mises (FOS={crit_FOS_vm:.3f})")
            if crit_FOS_tr < FOS_target:   which.append(f"Tresca (FOS={crit_FOS_tr:.3f})")
            st.markdown(f"""
            <div class="critical-banner">
              🔴 <b>UNSAFE — Failure predicted by {', '.join(which)}.</b><br>
              Critical location: x = {crit_x_vm:.4f} m &nbsp;|&nbsp; σ_vm = {sigma_vm[crit_idx_vm]/1e6:.2f} MPa<br>
              Recommended action: Increase diameter at critical section or reduce load.
            </div>""", unsafe_allow_html=True)

    # ════════════════════════════════════════════════════════════════════════
    # FOOTER
    # ════════════════════════════════════════════════════════════════════════
    st.markdown("---")
    st.markdown(f"""
    <p style='font-family:JetBrains Mono,monospace; font-size:0.7rem; color:{SUBTEXT};
              text-align:center; margin-top:8px;'>
      ShaftAnalysisPro ·
      Macaulay's Method · Singularity Functions · Von Mises · Tresca · VQ/Ib ·
      Step Shafts · Hollow Sections · Eccentricity
    </p>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
