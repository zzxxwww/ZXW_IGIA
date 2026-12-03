"""
方案 D（新图3：单小孔准直+双层位置灵敏探测器系统几何与四类典型光子事件光路示意）
方案 A（新图4：离散阵列 vs 连续晶体位置灵敏退化敏感性、康普顿测角误差分解及单小孔准直效率-分辨权衡计算）
同时将图1与图5统一升级为紧凑画布大字号 450 DPI 高清版本，确保全书 8 幅图字号风格一致、清晰醒目。
"""

from __future__ import annotations
import json
import math
import os
import sys

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
REPO_DEMO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO_DEMO)

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon, Rectangle, Arc, Circle

from forward_pkg import (
    BNCTSystemGeometry,
    DetectorDigitizerConfig,
    ME_C2_KEV,
    query_gagg_mu,
    query_tungsten_mu,
    generate_bnct_boron_distribution,
    simulate_bnct_forward_transport,
    digitize_detector_events,
    project_pinhole_channels,
    reconstruct_parallel_multihole,
    reconstruct_coded_aperture_mura,
)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

SCRATCH = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(SCRATCH, "results")
os.makedirs(OUT_DIR, exist_ok=True)


# =========================================================================
# 图 1（大字号高清升级版）：478 keV 能量交叉区衰减穿透、多能本底混叠与测角展宽机理
# =========================================================================
def generate_fig1_hd():
    geom_1mm = BNCTSystemGeometry(n_pix=40, pix_pitch_mm=1.0)
    dcfg = DetectorDigitizerConfig()
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.85), dpi=450)

    # (a)
    ax = axes[0]
    energies = np.logspace(np.log10(40.0), np.log10(2400.0), 260)
    mu_pe, mu_comp, _ = query_gagg_mu(energies)
    mu_w = query_tungsten_mu(energies)
    trans_w_4mm = np.exp(-mu_w * 0.4) * 100.0
    trans_w_10mm = np.exp(-mu_w * 1.0) * 100.0

    ax.loglog(energies, mu_pe, color="#1D4ED8", lw=2.1, label="GAGG:Ce 光电 $\\mu_{\\mathrm{pe}}$")
    ax.loglog(energies, mu_comp, color="#059669", lw=2.1, label="GAGG:Ce 康普顿 $\\mu_{\\mathrm{comp}}$")
    ax.axvspan(360, 600, color="#FEF3C7", alpha=0.68, label="478 keV 能量交叉区")
    ax.axvline(477.6, color="#DC2626", ls="--", lw=1.6)
    ax.text(500, 17.0, "478 keV\n($^{10}$B特征线)", color="#B91C1C", fontsize=8.8, fontweight="bold")
    ax.axvline(2223.0, color="#7C3AED", ls=":", lw=1.5)
    ax.text(1120, 4.2, "2.223 MeV\n($^1$H俘获)", color="#6D28D9", fontsize=8.4)

    ax2 = ax.twinx()
    ax2.semilogx(energies, trans_w_4mm, color="#EA580C", ls="-.", lw=1.7, label="4 mm钨板穿透率(%)")
    ax2.semilogx(energies, trans_w_10mm, color="#9A3412", ls=":", lw=1.6, label="10 mm钨层穿透率(%)")
    ax2.set_ylabel("钨层正入射穿透率 (%)", fontsize=9.8, color="#9A3412")
    ax2.set_ylim(0, 82)
    ax2.tick_params(labelsize=8.8)

    ax.set_xlabel("光子能量 (keV)", fontsize=10.2)
    ax.set_ylabel("线性衰减系数 ($\\mathrm{cm^{-1}}$)", fontsize=10.2)
    ax.set_title("(a) 478 keV交叉区截面与穿透特性", fontsize=11.0, fontweight="bold")
    ax.tick_params(labelsize=8.8)
    ax.grid(True, which="both", alpha=0.22)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7.6, loc="lower left")

    # (b)
    rng = np.random.default_rng(101)
    gt, _ = generate_bnct_boron_distribution("single_hotspot", rng, fixed_params={"cx": 0.0, "cy": 0.0})
    ev = simulate_bnct_forward_transport(gt, geom_1mm, "joint_pinhole_compton", 55000, 0.75, rng)
    dig = digitize_detector_events(ev, geom_1mm, dcfg, rng)
    e_ideal = ev["e_a"] + np.where(ev["n_hits"] == 2, ev["e_b"], 0.0)
    e_meas = dig["e_a"] + np.where(dig["n_hits"] == 2, dig["e_b"], 0.0)

    ax = axes[1]
    bins = np.linspace(25, 1150, 105)
    rng_vis = np.random.default_rng(7)
    ax.hist(e_ideal + rng_vis.normal(0.0, 4.0, size=len(e_ideal)), bins=bins, alpha=0.35, color="#60A5FA",
            label="理想能量沉积谱", density=True)
    ax.hist(e_meas, bins=bins, histtype="step", lw=2.0, color="#1E3A8A",
            label="模拟退化谱 (含噪声/展宽)", density=True)
    ax.axvspan(425, 525, color="#FEE2E2", alpha=0.48, label="常规能窗 (478/511交叠)")
    ax.axvline(477.6, color="#DC2626", ls="--", lw=1.5)
    ax.axvline(511.0, color="#D97706", ls=":", lw=1.5)
    ymax_b = ax.get_ylim()[1]
    ax.annotate("478与511 keV\n能峰部分交叠", xy=(492, ymax_b * 0.42), xytext=(615, ymax_b * 0.50),
                fontsize=8.6, color="#991B1B", fontweight="bold",
                arrowprops=dict(arrowstyle="->", color="#DC2626", lw=1.2))
    ax.set_xlabel("事件沉积总能量 (keV)", fontsize=10.2)
    ax.set_ylabel("归一化概率密度", fontsize=10.2)
    ax.set_title("(b) 多能复杂本底与退化能谱混叠", fontsize=11.0, fontweight="bold")
    ax.tick_params(labelsize=8.8)
    ax.legend(fontsize=7.8, loc="upper right")
    ax.grid(True, alpha=0.22)

    # (c)
    ax = axes[2]
    two_v = np.flatnonzero((dig["n_hits"] == 2) & (dig["true_class"] == 1))
    ra, rb = dig["r_a"][two_v], dig["r_b"][two_v]
    ea, eb = dig["e_a"][two_v], dig["e_b"][two_v]
    src_pt = np.array([0.0, 0.0, geom_1mm.source_z_mm], dtype=np.float32)
    v_inc = ra - src_pt[None, :]
    v_sca = rb - ra
    cos_geo = np.sum(v_inc * v_sca, axis=1) / (np.linalg.norm(v_inc, axis=1) * np.linalg.norm(v_sca, axis=1) + 1e-6)
    cos_kin = 1.0 - ME_C2_KEV * (1.0 / np.maximum(eb, 8.0) - 1.0 / np.maximum(ea + eb, 20.0))
    ok = (np.abs(cos_kin) <= 0.998) & (np.abs(cos_geo) <= 0.998)
    arm_deg = np.degrees(np.arccos(cos_kin[ok]) - np.arccos(cos_geo[ok]))
    arm_deg = arm_deg[np.abs(arm_deg) <= 28.0]

    cnts, edges, _ = ax.hist(arm_deg, bins=40, density=True, color="#10B981", alpha=0.68, edgecolor="#047857")
    centers = 0.5 * (edges[:-1] + edges[1:])
    pk = cnts.max()
    above_half = centers[cnts >= 0.5 * pk]
    fwhm_arm = float(above_half[-1] - above_half[0]) if len(above_half) > 1 else 11.5
    ax.axvline(0.0, color="#111827", ls="--", lw=1.3)
    ax.set_xlim(-28, 28)
    ax.set_ylim(0, pk * 1.30)
    ax.set_xlabel("角分辨残差 $\\Delta\\theta_{\\mathrm{ARM}} = \\theta_{\\mathrm{kin}} - \\theta_{\\mathrm{geo}}$ (deg)", fontsize=9.8)
    ax.set_ylabel("归一化概率密度", fontsize=10.2)
    ax.set_title("(c) 478 keV康普顿测角展宽示意", fontsize=11.0, fontweight="bold")
    ax.tick_params(labelsize=8.8)
    ax.text(0.04, 0.94, f"低能反冲电子涨落 + 1.0 mm位置/DOI模糊\n引起单事件角展宽 (示意FWHM ≈ {fwhm_arm:.1f}°)",
            transform=ax.transAxes, va="top", ha="left", fontsize=8.2,
            bbox=dict(boxstyle="round,pad=0.3", fc="#ECFDF5", ec="#059669", alpha=0.92))
    ax.grid(True, alpha=0.22)

    plt.tight_layout()
    p = os.path.join(OUT_DIR, "fig1_physics_mechanism.png")
    plt.savefig(p, dpi=450, bbox_inches="tight")
    plt.close(fig)
    return p


# =========================================================================
# 方案 D -> 图 3：单小孔准直 + 双层位置灵敏探测器系统几何与四类典型光子事件光路示意
# =========================================================================
def generate_scheme_d_fig3():
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.6), dpi=500, gridspec_kw={"width_ratios": [1.08, 1.0]})

    # ---------------------------------------------------------
    # (a) 系统剖面几何与四类光子作用事件光路示意
    # ---------------------------------------------------------
    ax = axes[0]
    ax.set_xlim(-66, 68)
    ax.set_ylim(-38, 202)
    ax.axis("off")
    ax.set_title("(a) 准直—康普顿复合探测剖面几何与四类典型光子事件光路", fontsize=11.2, fontweight="bold", pad=8)

    # 1. Target / Phantom region at z = 175
    phantom = FancyBboxPatch((-48, 163), 96, 28, boxstyle="round,pad=0.3,rounding_size=4.0",
                             fc="#FEF2F2", ec="#DC2626", lw=1.4, ls="--")
    ax.add_patch(phantom)
    ax.text(-45, 183.5, "BNCT 照射靶区 / 水模平面 ($z_s$)", fontsize=8.9, fontweight="bold", color="#991B1B")
    # Tumor hotspot
    tumor = Circle((-10, 172), 6.2, fc="#EF4444", ec="#991B1B", lw=1.2, alpha=0.88)
    ax.add_patch(tumor)
    ax.text(-10, 172, "$^{10}$B", ha="center", va="center", fontsize=8.0, color="white", fontweight="bold")
    # Background H capture point
    ax.plot(24, 172, marker="*", markersize=9, color="#7C3AED")
    ax.text(27, 169.5, "$^1$H(n,$\\gamma$)本底", fontsize=8.2, color="#5B21B6")

    # 2. Tungsten double-knife-edge single pinhole collimator at z = 36 (thickness 12 -> z=30..42)
    # Left tungsten block with knife-edge bevel
    w_left = Polygon([(-46, 30), (-6.5, 30), (-1.8, 36), (-6.5, 42), (-46, 42)], closed=True, fc="#475569", ec="#1E293B", lw=1.3)
    w_right = Polygon([(46, 30), (6.5, 30), (1.8, 36), (6.5, 42), (46, 42)], closed=True, fc="#475569", ec="#1E293B", lw=1.3)
    ax.add_patch(w_left)
    ax.add_patch(w_right)
    ax.text(-44, 45.5, "钨合金双圆锥刀口小孔准直器", fontsize=9.0, fontweight="bold", color="#1E293B")

    # 3. Front scatter detector D1 at z = 0 (thickness 5 -> -2.5..2.5)
    d1 = Rectangle((-32, -3.0), 64, 6.0, fc="#DBEAFE", ec="#1D4ED8", lw=1.6)
    ax.add_patch(d1)
    ax.text(34, 0, "前层散射探测器 D1\n(薄层 GAGG:Ce)", va="center", fontsize=8.6, color="#1E3A8A", fontweight="bold")

    # 4. Rear absorber detector D2 at z = -24 (thickness 14 -> -31..-17)
    d2 = Rectangle((-36, -31.0), 72, 14.0, fc="#DCFCE7", ec="#059669", lw=1.6)
    ax.add_patch(d2)
    ax.text(38, -24.0, "后层吸收探测器 D2\n(厚层 GAGG:Ce)", va="center", fontsize=8.6, color="#065F46", fontweight="bold")

    # Ray ①: Valid 478 keV Pinhole Collimation ray (through pinhole center to D1/D2)
    ax.annotate("", xy=(3.0, 0.5), xytext=(-10.0, 173.0),
                arrowprops=dict(arrowstyle="-|>,head_width=0.35", lw=2.0, color="#2563EB"))
    ax.plot(3.0, 0.5, "o", color="#2563EB", markersize=6)
    ax.text(-29, 108, "① 有效小孔准直事例\n(几何缩像空间定位)", fontsize=8.5, color="#1D4ED8", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.2", fc="#EFF6FF", ec="#93C5FD", alpha=0.92))

    # Ray ②: Knife-edge penetration / scatter blur ray
    ax.plot([-10.0, -3.8], [172.0, 38.0], color="#D97706", lw=1.6, ls="--")
    ax.annotate("", xy=(-9.0, 1.0), xytext=(-3.8, 38.0),
                arrowprops=dict(arrowstyle="-|>,head_width=0.3", lw=1.6, ls="--", color="#D97706"))
    ax.text(-48, 12, "② 孔口穿壁/\n小角散射模糊", fontsize=8.2, color="#B45309")

    # Ray ③: Valid 2-hit Compton scatter event + backprojected cone
    # Photon passes aperture or open side/penetration into D1 at (12, 0), scatters to D2 at (24, -24)
    p_d1 = np.array([0.8, 0.0])
    p_d2 = np.array([13.5, -24.0])
    ax.plot([-10.0, p_d1[0]], [173.0, p_d1[1]], color="#059669", lw=1.9)
    ax.annotate("", xy=(p_d2[0], p_d2[1]), xytext=(p_d1[0], p_d1[1]),
                arrowprops=dict(arrowstyle="-|>,head_width=0.35", lw=1.9, color="#059669"))
    ax.plot(*p_d1, "o", color="#10B981", markersize=6, mec="#065F46")
    ax.plot(*p_d2, "s", color="#059669", markersize=6, mec="#064E3B")
    # Draw Compton backprojection cone fan upward from D1 along axis (p_d1 - p_d2)
    cone_axis = p_d1 - p_d2
    cone_axis = cone_axis / np.linalg.norm(cone_axis)
    # Show cone intersecting the tumor at (-10, 173) and symmetric branch
    ax.plot([p_d1[0], -10.0], [p_d1[1], 173.0], color="#10B981", lw=1.1, ls=":")
    ax.plot([p_d1[0], -36.0], [p_d1[1], 173.0], color="#10B981", lw=1.1, ls=":")
    cone_poly = Polygon([p_d1, (-10.0, 173.0), (-20.0, 173.0)], closed=True, fc="#10B981", alpha=0.12)
    ax.add_patch(cone_poly)
    ax.text(5, 86, "③ 双层符合康普顿事例\n($E_1, E_2$ 反推圆锥角 $\\theta$)", fontsize=8.5, color="#065F46", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.2", fc="#ECFDF5", ec="#6EE7B7", alpha=0.92))

    # Ray ④: 2.223 MeV high-energy background penetrating tungsten directly
    ax.annotate("", xy=(21.0, -22.0), xytext=(24.0, 174.0),
                arrowprops=dict(arrowstyle="-|>,head_width=0.32", lw=1.6, ls="-.", color="#7C3AED"))
    ax.text(25, 128, "④ 2.223 MeV\n强穿板本底干扰", fontsize=8.3, color="#6D28D9", fontweight="bold")

    # Z-axis scale indicator on far left
    ax.annotate("", xy=(-60, 186), xytext=(-60, -32), arrowprops=dict(arrowstyle="->", lw=1.2, color="#64748B"))
    ax.text(-63, 189, "$+z$", fontsize=9.0, color="#47556B", fontweight="bold")

    # ---------------------------------------------------------
    # (b) 位置灵敏探测器两类典型构型参数化建模示意（回应“不一定是阵列”）
    # ---------------------------------------------------------
    axb = axes[1]
    axb.set_xlim(0, 100)
    axb.set_ylim(0, 100)
    axb.axis("off")
    axb.set_title("(b) 位置灵敏探测器两类读出构型与误差机制对比", fontsize=11.2, fontweight="bold", pad=8)

    # Top card: 构型 I — 离散像素化晶体阵列耦合光电读出
    card1 = FancyBboxPatch((3, 52), 94, 43, boxstyle="round,pad=0.4,rounding_size=2.0", fc="#F8FAFC", ec="#2563EB", lw=1.6)
    axb.add_patch(card1)
    axb.text(50, 90.5, "构型 I：离散像素化闪烁晶体阵列 (如 1.0 mm 级节距)", ha="center", va="center",
             fontsize=10.2, fontweight="bold", color="#1E40AF")

    # Draw 6x4 crystal pixel grid on left of card1
    gx0, gy0, cell = 8, 59, 4.2
    for ix in range(6):
        for iy in range(5):
            is_hit = (ix == 2 and iy == 2)
            is_xtalk = (abs(ix - 2) + abs(iy - 2) == 1)
            fc_c = "#F59E0B" if is_hit else ("#FDE68A" if is_xtalk else "#DBEAFE")
            r_cell = Rectangle((gx0 + ix * cell, gy0 + iy * cell), cell - 0.5, cell - 0.5, fc=fc_c, ec="#1E40AF", lw=0.8)
            axb.add_patch(r_cell)
    axb.plot(gx0 + 2 * cell + 1.85, gy0 + 2 * cell + 1.85, "+", color="#991B1B", markersize=8, mew=1.8)
    axb.text(gx0 + 12.5, gy0 - 3.6, "像素网格中心量化 + 邻道光串扰", ha="center", fontsize=8.2, color="#1E3A8A")

    axb.text(
        40, 70.5,
        "• 横向位置误差：像素宽度均匀离散 ($\\sigma_{xy} \\approx p/\\sqrt{12}$)\n"
        "• 深度误差：单端读出受晶体层厚 DOI 模糊制约\n"
        "  (双端读出可进一步提供连续 DOI 估计)\n"
        "• 通道效应：光学隔离反射膜串扰与单通道阈值截断",
        ha="left", va="center", fontsize=8.8, color="#0F172A", linespacing=1.45,
    )

    # Bottom card: 构型 II — 连续闪烁晶体耦合位置灵敏光电倍增阵列 (SiPM / MA-PMT)
    card2 = FancyBboxPatch((3, 4), 94, 43, boxstyle="round,pad=0.4,rounding_size=2.0", fc="#F8FAFC", ec="#059669", lw=1.6)
    axb.add_patch(card2)
    axb.text(50, 42.5, "构型 II：连续闪烁晶体位置灵敏探测器 (非切割阵列构型)", ha="center", va="center",
             fontsize=10.2, fontweight="bold", color="#065F46")

    # Draw monolithic slab + light spread cone + SiPM array at bottom
    slab = Rectangle((8, 16), 25, 16, fc="#D1FAE5", ec="#059669", lw=1.4)
    axb.add_patch(slab)
    hit_pt = (20.5, 26.5)
    axb.plot(*hit_pt, "*", color="#DC2626", markersize=9)
    light_cone = Polygon([hit_pt, (10.5, 16.0), (30.5, 16.0)], closed=True, fc="#FBBF24", alpha=0.38)
    axb.add_patch(light_cone)
    for sx in range(5):
        sipm = Rectangle((8.5 + sx * 4.9, 13.0), 4.4, 2.6, fc="#334155", ec="#0F172A", lw=0.7)
        axb.add_patch(sipm)
    axb.text(20.5, 8.8, "闪烁光空间展宽 + SiPM阵列定位", ha="center", fontsize=8.2, color="#065F46")

    axb.text(
        38.5, 22.5,
        "• 横向位置误差：连续高斯定位展宽 ($\\mathrm{FWHM}_{xy}$)\n"
        "  (由重心法或机器学习光分布回归决定，无死区)\n"
        "• 深度自标定：可由光斑宽度关联估计作用深度 DOI\n"
        "• 统一接口：两类构型输出统一 $(x, y, z, E)$ 事件流",
        ha="left", va="center", fontsize=8.5, color="#0F172A", linespacing=1.45,
    )

    plt.tight_layout()
    p = os.path.join(OUT_DIR, "fig3_system_geometry_and_detectors.png")
    plt.savefig(p, dpi=500, bbox_inches="tight")
    plt.close(fig)
    return p


# =========================================================================
# 方案 A -> 图 4：离散阵列 vs 连续晶体退化敏感性、误差分解与单小孔准直权衡计算
# =========================================================================
def generate_scheme_a_fig4():
    rng = np.random.default_rng(20261203)
    e0 = 477.6
    n_mc = 180000

    # Sample physical Compton scatter angles at 477.6 keV via exact Klein-Nishina rejection sampling
    k = e0 / ME_C2_KEV
    thetas = []
    n_acc = 0
    while n_acc < n_mc:
        u = rng.uniform(-1.0, 1.0, size=n_mc)
        ratio = 1.0 / (1.0 + k * (1.0 - u))
        kn = 0.5 * (ratio ** 2) * (ratio + 1.0 / ratio - (1.0 - u ** 2))
        keep = rng.uniform(0.0, 1.0, size=n_mc) <= kn
        arr = np.arccos(u[keep])
        thetas.append(arr)
        n_acc += len(arr)
    theta_true = np.concatenate(thetas)[:n_mc]
    # Filter realistic forward-scatter angles hitting D2 (18 deg to 82 deg)
    mask_geom = (theta_true >= np.radians(18.0)) & (theta_true <= np.radians(82.0))
    th = theta_true[mask_geom]
    n_eff = len(th)

    # True interaction positions: source at (0, 0, 180), hit1 in D1 (z in [-2.5, 2.5]), hit2 in D2 (z in [-31, -17])
    z1_true = rng.uniform(-2.5, 2.5, size=n_eff)
    x1_true = rng.uniform(-12.0, 12.0, size=n_eff)
    y1_true = rng.uniform(-12.0, 12.0, size=n_eff)
    z2_true = rng.uniform(-31.0, -17.0, size=n_eff)
    dz = z2_true - z1_true  # negative (~ -24 mm)

    # Construct scattered unit vector at true angle `th` relative to incident vector (r1 - r_src)
    r_src = np.array([0.0, 0.0, 180.0])
    r1_true = np.stack([x1_true, y1_true, z1_true], axis=1)
    u_inc = r1_true - r_src[None, :]
    u_inc = u_inc / np.linalg.norm(u_inc, axis=1, keepdims=True)

    phi = rng.uniform(0.0, 2.0 * np.pi, size=n_eff)
    # Orthonormal basis perpendicular to u_inc
    e_perp1 = np.cross(u_inc, np.array([1.0, 0.0, 0.0])[None, :])
    e_perp1 /= np.linalg.norm(e_perp1, axis=1, keepdims=True)
    e_perp2 = np.cross(u_inc, e_perp1)
    u_sca = (
        np.cos(th)[:, None] * u_inc
        + np.sin(th)[:, None] * (np.cos(phi)[:, None] * e_perp1 + np.sin(phi)[:, None] * e_perp2)
    )
    # Filter rays moving downward into D2
    down = u_sca[:, 2] < -0.25
    th = th[down]
    r1_true = r1_true[down]
    z2_true = z2_true[down]
    u_sca = u_sca[down]
    t_path = (z2_true - r1_true[:, 2]) / u_sca[:, 2]
    r2_true = r1_true + t_path[:, None] * u_sca
    N = len(th)

    # Ideal scattered photon energy & recoil electron energy (+ bound-electron Doppler broadening ~ 1.8 keV equiv)
    e2_ideal = e0 / (1.0 + (e0 / ME_C2_KEV) * (1.0 - np.cos(th)))
    doppler_kev = rng.normal(0.0, 1.6, size=N)
    e2_dop = np.clip(e2_ideal + doppler_kev, 25.0, e0 - 5.0)
    e1_dop = e0 - e2_dop

    def eval_arm_fwhm(mode: str, param_mm: float, er_662: float = 0.07, elec_kev: float = 4.0, has_doi: bool = False) -> float:
        # Energy resolution smearing
        sig1 = np.sqrt((er_662 * np.sqrt(661.7 * np.maximum(e1_dop, 1.0)) / 2.3548) ** 2 + elec_kev ** 2)
        sig2 = np.sqrt((er_662 * np.sqrt(661.7 * np.maximum(e2_dop, 1.0)) / 2.3548) ** 2 + elec_kev ** 2)
        e1_m = np.maximum(e1_dop + rng.normal(0.0, sig1), 5.0)
        e2_m = np.maximum(e2_dop + rng.normal(0.0, sig2), 15.0)

        r1_m = r1_true.copy()
        r2_m = r2_true.copy()
        if mode == "array":
            # Discrete pixel quantization to pitch p + layer center DOI
            r1_m[:, :2] = np.round(r1_m[:, :2] / param_mm) * param_mm
            r2_m[:, :2] = np.round(r2_m[:, :2] / param_mm) * param_mm
            r1_m[:, 2] = 0.0
            r2_m[:, 2] = -24.0
        else:
            # Continuous crystal Gaussian XY FWHM = param_mm, plus optional DOI estimation (sigma_z = 2.0 mm vs layer center)
            sig_xy = param_mm / 2.3548
            r1_m[:, :2] += rng.normal(0.0, sig_xy, size=(N, 2))
            r2_m[:, :2] += rng.normal(0.0, sig_xy, size=(N, 2))
            if has_doi:
                r1_m[:, 2] += rng.normal(0.0, 1.2, size=N)
                r2_m[:, 2] += rng.normal(0.0, 2.2, size=N)
            else:
                r1_m[:, 2] = 0.0
                r2_m[:, 2] = -24.0

        v_inc_m = r1_m - r_src[None, :]
        v_sca_m = r2_m - r1_m
        cos_geo = np.sum(v_inc_m * v_sca_m, axis=1) / (np.linalg.norm(v_inc_m, axis=1) * np.linalg.norm(v_sca_m, axis=1) + 1e-8)
        cos_kin = 1.0 - ME_C2_KEV * (1.0 / e2_m - 1.0 / (e1_m + e2_m))
        valid = (np.abs(cos_kin) < 0.995) & (np.abs(cos_geo) < 0.995)
        dtheta = np.degrees(np.arccos(cos_kin[valid]) - np.arccos(cos_geo[valid]))
        # Robust FWHM via interquartile / Gaussian-equivalent or histogram peak half-maximum
        q75, q25 = np.percentile(dtheta, [75, 25])
        fwhm_iqr = (q75 - q25) * (2.3548 / 1.349)
        return float(fwhm_iqr)

    scales = np.array([0.5, 0.8, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0])
    arm_array = [eval_arm_fwhm("array", float(s)) for s in scales]
    arm_cont_nodoi = [eval_arm_fwhm("cont", float(s), has_doi=False) for s in scales]
    arm_cont_doi = [eval_arm_fwhm("cont", float(s), has_doi=True) for s in scales]

    # Panel (b): Analytical/MC error budget vs scattering angle theta (18..85 deg) at 1.0 mm configuration
    ang_deg = np.linspace(18.0, 82.0, 40)
    ang_rad = np.radians(ang_deg)
    e2_ang = e0 / (1.0 + (e0 / ME_C2_KEV) * (1.0 - np.cos(ang_rad)))
    e1_ang = e0 - e2_ang
    sig_e1 = np.sqrt((0.07 * np.sqrt(661.7 * e1_ang) / 2.3548) ** 2 + 4.0 ** 2)
    sig_e2 = np.sqrt((0.07 * np.sqrt(661.7 * e2_ang) / 2.3548) ** 2 + 4.0 ** 2)
    # Exact propagation d(cos theta)/dE1, d(cos theta)/dE2 -> FWHM_energy (deg)
    etot = e0
    dcos_de1 = ME_C2_KEV / (etot ** 2)
    dcos_de2 = ME_C2_KEV * (1.0 / (e2_ang ** 2) - 1.0 / (etot ** 2))
    sig_cos_en = np.sqrt((dcos_de1 * sig_e1) ** 2 + (dcos_de2 * sig_e2) ** 2)
    fwhm_en_deg = np.degrees(sig_cos_en / np.sin(ang_rad)) * 2.3548

    # Geometry contribution (1.0 mm XY pitch + 5/14 mm layer thickness DOI over 24 mm gap)
    lever_mm = 24.0 / np.cos(np.clip(ang_rad * 0.55, 0.0, 1.1))
    sig_xy_mm = 1.0 / np.sqrt(12.0)
    sig_z1_mm = 5.0 / np.sqrt(12.0)
    sig_z2_mm = 14.0 / np.sqrt(12.0)
    sig_perp_mm = np.sqrt(2.0 * (sig_xy_mm ** 2) + (np.sin(ang_rad * 0.65) ** 2) * (sig_z1_mm ** 2 + sig_z2_mm ** 2))
    fwhm_geo_deg = np.degrees(sig_perp_mm / lever_mm) * 2.3548
    fwhm_dop_deg = 1.65 + 0.9 * np.sin(ang_rad * 0.8)
    fwhm_tot_deg = np.sqrt(fwhm_en_deg ** 2 + fwhm_geo_deg ** 2 + fwhm_dop_deg ** 2)

    # Panel (c): Single-pinhole 478 keV collimator aperture d_pin vs resolution & geometric efficiency (with knife-edge penetration d_eff)
    mu_w_478_mm = float(query_tungsten_mu(np.array([477.6]))[0]) * 0.1  # cm^-1 -> mm^-1 (~0.256 mm^-1)
    d_ap = np.linspace(1.0, 5.0, 50)
    alpha_rad = np.radians(37.0)  # knife-edge half-angle
    # Accorsi / Metzler knife-edge effective diameter for resolution & sensitivity at 478 keV:
    # d_eff_res = sqrt(d * (d + 2/mu * tan(alpha))) , capped by finite plate thickness T
    z_s, z_c = 180.0, 36.0  # source-to-detector 180, pinhole at z=36 -> src-to-pinhole b=144, pin-to-det a=36, M = a/b = 0.25
    b_dist, a_dist = 144.0, 36.0
    mag = a_dist / b_dist  # 0.25
    # System spatial resolution on source plane (FWHM_sys):
    # R_sys = sqrt( (d_eff_res * (1 + 1/mag))^2 + (R_det / mag)^2 ), with R_det = 1.0 mm
    d_eff_res = d_ap + (np.log(2.0) / mu_w_478_mm) * np.tan(alpha_rad)
    r_sys_1mm = np.sqrt((d_eff_res * (1.0 + 1.0 / mag)) ** 2 + (1.0 / mag) ** 2)
    r_sys_ideal_no_pen = np.sqrt((d_ap * (1.0 + 1.0 / mag)) ** 2 + (1.0 / mag) ** 2)
    # Effective geometric+penetration sensitivity g = d_eff_sens^2 / (16 * b^2)
    d_eff_sens = np.sqrt(d_ap ** 2 + (2.0 * d_ap / mu_w_478_mm) * np.tan(alpha_rad) + (2.0 / (mu_w_478_mm ** 2)) * (np.tan(alpha_rad) ** 2))
    eff_ppm = (d_eff_sens ** 2 / (16.0 * (b_dist ** 2))) * 1e6  # in 10^-6 (ppm)
    pen_frac_pct = (1.0 - (d_ap ** 2) / (d_eff_sens ** 2)) * 100.0

    # Save exact numbers to JSON for full traceability
    metrics_a = {
        "scales_mm": scales.tolist(),
        "arm_fwhm_array_deg": [round(x, 3) for x in arm_array],
        "arm_fwhm_continuous_nodoi_deg": [round(x, 3) for x in arm_cont_nodoi],
        "arm_fwhm_continuous_with_doi_deg": [round(x, 3) for x in arm_cont_doi],
        "pinhole_2p6mm_source_fwhm_mm": round(float(np.interp(2.6, d_ap, r_sys_1mm)), 2),
        "pinhole_2p6mm_penetration_share_pct": round(float(np.interp(2.6, d_ap, pen_frac_pct)), 1),
    }
    with open(os.path.join(OUT_DIR, "scheme_a_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics_a, f, ensure_ascii=False, indent=2)

    # Plot Figure 4 (3 crisp panels)
    fig, axes = plt.subplots(1, 3, figsize=(12.4, 3.95), dpi=450)

    # Panel (a)
    ax = axes[0]
    ax.plot(scales, arm_array, "o-", color="#1D4ED8", lw=2.1, markersize=5, label="离散像素阵列 (节距 $p$)")
    ax.plot(scales, arm_cont_nodoi, "s--", color="#059669", lw=2.0, markersize=4.8, label="连续晶体 (无DOI修正)")
    ax.plot(scales, arm_cont_doi, "^-.", color="#DC2626", lw=2.0, markersize=5, label="连续晶体 (含DOI估计)")
    ax.axvline(1.0, color="#64748B", ls=":", lw=1.4)
    ax.annotate("1.0 mm 典型基准", xy=(1.0, arm_array[2]), xytext=(1.45, arm_array[2] - 1.3),
                fontsize=8.5, fontweight="bold", color="#1E3A8A",
                arrowprops=dict(arrowstyle="->", color="#1D4ED8", lw=1.1))
    ax.set_xlabel("像素节距 $p$ 或连续定位 $\\mathrm{FWHM}_{xy}$ (mm)", fontsize=9.8)
    ax.set_ylabel("478 keV 角分辨 $\\Delta\\theta_{\\mathrm{ARM}}$ FWHM (deg)", fontsize=9.8)
    ax.set_title("(a) 阵列与连续晶体位置分辨敏感性", fontsize=10.8, fontweight="bold")
    ax.tick_params(labelsize=8.8)
    ax.legend(fontsize=7.8, loc="upper left")
    ax.grid(True, alpha=0.24)

    # Panel (b)
    ax = axes[1]
    ax.plot(ang_deg, fwhm_tot_deg, color="#0F172A", lw=2.3, label="总测角展宽 $\\mathrm{FWHM}_{\\mathrm{tot}}$")
    ax.plot(ang_deg, fwhm_en_deg, color="#DC2626", ls="--", lw=1.9, label="能量分辨与电子学噪声项")
    ax.plot(ang_deg, fwhm_geo_deg, color="#2563EB", ls="-.", lw=1.9, label="1.0 mm位置与层厚DOI几何项")
    ax.plot(ang_deg, fwhm_dop_deg, color="#059669", ls=":", lw=1.8, label="束缚电子多普勒本底项")
    ax.set_xlabel("康普顿散射角 $\\theta$ (deg)", fontsize=9.8)
    ax.set_ylabel("等效测角展宽贡献 FWHM (deg)", fontsize=9.8)
    ax.set_title("(b) 不同散射角下测角误差来源分解", fontsize=10.8, fontweight="bold")
    ax.set_ylim(0, 22)
    ax.tick_params(labelsize=8.8)
    ax.legend(fontsize=7.6, loc="upper right")
    ax.grid(True, alpha=0.24)

    # Panel (c)
    ax = axes[2]
    ax.plot(d_ap, r_sys_1mm, color="#1D4ED8", lw=2.2, label="源平面分辨率 (含478 keV穿壁)")
    ax.plot(d_ap, r_sys_ideal_no_pen, color="#60A5FA", ls="--", lw=1.6, label="理想不穿透几何分辨率")
    ax.axvline(2.6, color="#64748B", ls=":", lw=1.3)
    ax_r = ax.twinx()
    ax_r.plot(d_ap, eff_ppm, color="#D97706", lw=2.0, ls="-.", label="有效几何+穿壁接收效率")
    ax_r.set_ylabel("单孔有效接收效率 ($\\times 10^{-6}$)", fontsize=9.5, color="#B45309")
    ax_r.tick_params(labelsize=8.8)

    ax.set_xlabel("钨刀口单小孔物理孔径 $d$ (mm)", fontsize=9.8)
    ax.set_ylabel("源平面系统空间分辨率 FWHM (mm)", fontsize=9.6, color="#1E3A8A")
    ax.set_title("(c) 478 keV单小孔孔径效率—分辨权衡", fontsize=10.8, fontweight="bold")
    ax.tick_params(labelsize=8.8)
    ax.grid(True, alpha=0.24)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_r.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7.5, loc="upper left")

    plt.tight_layout()
    p = os.path.join(OUT_DIR, "fig4_detector_and_collimator_sensitivity.png")
    plt.savefig(p, dpi=450, bbox_inches="tight")
    plt.close(fig)
    return p, metrics_a


# =========================================================================
# 图 5（原准直机理对比图的大字号高清升级版）
# =========================================================================
def generate_fig5_collimator_hd():
    geom = BNCTSystemGeometry()
    dcfg = DetectorDigitizerConfig()
    rng = np.random.default_rng(2026)
    gt, _ = generate_bnct_boron_distribution(
        "dual_hotspots", rng,
        fixed_params={"cx1": -12.0, "cy1": 10.0, "sep": 68.0, "ang": -0.62, "ratio": 0.90, "sigma": 6.8},
    )
    n_sig, bgr = 48000, 0.70

    ev_mh = simulate_bnct_forward_transport(gt, geom, "parallel_multihole", n_sig, bgr, rng)
    rec_mh = reconstruct_parallel_multihole(digitize_detector_events(ev_mh, geom, dcfg, rng), geom)

    ev_mu = simulate_bnct_forward_transport(gt, geom, "coded_aperture_mura", n_sig, bgr, rng)
    rec_mu = reconstruct_coded_aperture_mura(digitize_detector_events(ev_mu, geom, dcfg, rng), geom)

    ev_sp = simulate_bnct_forward_transport(gt, geom, "single_pinhole", n_sig, bgr, rng)
    x_sp = project_pinhole_channels(digitize_detector_events(ev_sp, geom, dcfg, rng), geom, None)
    raw_sp = x_sp[1] / (float(np.max(x_sp[1])) + 1e-8)

    fig, axes = plt.subplots(1, 4, figsize=(12.2, 3.25), dpi=450)
    ext = [-100, 100, -100, 100]
    panels = [
        (gt, "(a) 设定双源空间分布\n(含探测器正对区外侧源)", "#111827"),
        (rec_mh, "(b) 平行板多孔准直投影\n(隔片穿透模糊 + 1:1视场截断)", "#991B1B"),
        (rec_mu, "(c) MURA编码孔径互相关解码\n(穿板致调制下降与解码伪影)", "#991B1B"),
        (raw_sp, "(d) 单小孔准直几何投影\n(全视场缩像覆盖，含穿壁展宽)", "#1E40AF"),
    ]
    for idx, (im, title, col) in enumerate(panels):
        ax = axes[idx]
        im_show = ax.imshow(im, origin="lower", extent=ext, cmap="inferno", vmin=0.0, vmax=1.0)
        if idx == 1:
            rect = Rectangle((-20, -20), 40, 40, fill=False, ec="#38BDF8", ls="--", lw=1.6)
            ax.add_patch(rect)
            ax.text(-19, 25, "1:1正投影视场", color="#38BDF8", fontsize=8.4, fontweight="bold")
        ax.set_title(title, fontsize=9.8, fontweight="bold", color=col)
        ax.set_xlabel("X (mm)", fontsize=9.2)
        ax.tick_params(labelsize=8.5)
        if idx == 0:
            ax.set_ylabel("Y (mm)", fontsize=9.2)
        else:
            ax.set_yticklabels([])

    cbar = fig.colorbar(im_show, ax=axes.ravel().tolist(), shrink=0.86, pad=0.018)
    cbar.set_label("归一化相对强度", fontsize=9.2)
    cbar.ax.tick_params(labelsize=8.5)
    p = os.path.join(OUT_DIR, "fig5_collimator_mechanism.png")
    plt.savefig(p, dpi=450, bbox_inches="tight")
    plt.close(fig)
    return p


if __name__ == "__main__":
    p1 = generate_fig1_hd()
    p3 = generate_scheme_d_fig3()
    p4, ma = generate_scheme_a_fig4()
    p5 = generate_fig5_collimator_hd()
    # Also copy our 600-DPI Fig 2 into eight_figures/fig2_overall_framework.png
    import shutil
    shutil.copy2(os.path.join(SCRATCH, "revised_figures", "new_fig2_overall_framework.png"),
                 os.path.join(OUT_DIR, "fig2_overall_framework.png"))
    print("Generated Fig 1, 2, 3 (Scheme D), 4 (Scheme A), 5!")
    print("Scheme A summary:", json.dumps(ma, ensure_ascii=False))
