"""
生成定稿 3 图精简版插图（零玩具蒙特卡罗伪数据，全部基于 NIST 标准截面表、解析核物理公式与几何模型示意）：
  - fig1_physics_mechanism.png (450 DPI):
      (a) NIST XCOM 标准截面插值：GAGG:Ce 光电/康普顿衰减系数与 4/10 mm 钨层正入射穿透率
      (b) 解析高斯能量响应函数与 Klein-Nishina 连续坪：478 keV 与 511 keV 能峰交叠及 2.223 MeV 康普顿散射坪示意
      (c) 解析康普顿运动学与误差传递：478 keV 散射角对应的反冲电子沉积能量及能量噪声引起的测角展宽理论曲线
  - fig2_overall_framework.png (600 DPI): 复用已审定大字号高清技术路线框图
  - fig3_system_geometry_and_detectors.png (500 DPI): 前期简化准直—双层位置灵敏探测几何模型与两类读出构型示意
"""

from __future__ import annotations
import os
import shutil
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon, Rectangle, Circle

REPO_DEMO = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, REPO_DEMO)
from forward_pkg import ME_C2_KEV, query_gagg_mu, query_tungsten_mu

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

SCRATCH = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(SCRATCH, "results", "proposal_figures")
os.makedirs(OUT_DIR, exist_ok=True)


def generate_pure_analytical_fig1():
    fig, axes = plt.subplots(1, 3, figsize=(12.3, 3.85), dpi=450)

    # ---------------------------------------------------------
    # (a) NIST XCOM 线性衰减系数与比尔-朗伯钨板穿透率理论曲线
    # ---------------------------------------------------------
    ax = axes[0]
    energies = np.logspace(np.log10(40.0), np.log10(2400.0), 300)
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
    ax.text(1100, 4.2, "2.223 MeV\n($^1$H俘获)", color="#6D28D9", fontsize=8.4)

    ax2 = ax.twinx()
    ax2.semilogx(energies, trans_w_4mm, color="#EA580C", ls="-.", lw=1.7, label="4 mm钨层穿透率(%)")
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
    ax.legend(h1 + h2, l1 + l2, fontsize=7.5, loc="lower left")

    # ---------------------------------------------------------
    # (b) 解析高斯能量响应函数与 Klein-Nishina 散射坪：478/511 keV 交叠机理
    # ---------------------------------------------------------
    ax = axes[1]
    e_grid = np.linspace(120.0, 720.0, 600)
    de = e_grid[1] - e_grid[0]

    def sigma_det(e_kev: np.ndarray | float) -> np.ndarray | float:
        # 典型闪烁体分辨率 (662 keV 处 FWHM ~ 7.2% -> 478 keV 处约 8.5%) 叠加 4.0 keV 电子学噪声
        sig_scint = (0.072 * 661.7 / 2.35482) * np.sqrt(np.maximum(e_kev, 1.0) / 661.7)
        return np.sqrt(sig_scint ** 2 + 4.0 ** 2)

    def gauss_peak(e_x: np.ndarray, e0_val: float, weight: float) -> np.ndarray:
        s = sigma_det(e0_val)
        return weight * np.exp(-0.5 * ((e_x - e0_val) / s) ** 2) / (np.sqrt(2.0 * np.pi) * s)

    # 解析 Klein-Nishina 反冲电子连续谱 (E_gamma = 2223 keV 及 478/511 散射连续底) 经高斯分辨率卷积
    def kn_compton_continuum(e_x: np.ndarray, e_inc: float, total_weight: float) -> np.ndarray:
        alpha = e_inc / ME_C2_KEV
        t_max = e_inc * (2.0 * alpha) / (1.0 + 2.0 * alpha)
        t_fine = np.linspace(5.0, t_max - 0.5, 400)
        eps = t_fine / e_inc
        # d(sigma)/dT 比例核
        ds_dt = 2.0 + (eps ** 2) / ((alpha ** 2) * ((1.0 - eps) ** 2)) + (eps / (1.0 - eps)) * (eps - 2.0 / alpha)
        ds_dt = np.maximum(ds_dt, 0.0)
        ds_dt /= (np.trapezoid(ds_dt, t_fine) + 1e-12)
        # 离散高斯展宽积分
        sig_t = sigma_det(t_fine)
        diff = (e_x[:, None] - t_fine[None, :]) / sig_t[None, :]
        ker = np.exp(-0.5 * diff ** 2) / (np.sqrt(2.0 * np.pi) * sig_t[None, :])
        spec = np.trapezoid(ker * ds_dt[None, :], t_fine, axis=1)
        return total_weight * spec

    pk_478 = gauss_peak(e_grid, 477.6, 0.42)
    pk_511 = gauss_peak(e_grid, 511.0, 0.24)
    cont_bg = kn_compton_continuum(e_grid, 2223.0, 0.68) + kn_compton_continuum(e_grid, 477.6, 0.22)
    tot_spec = pk_478 + pk_511 + cont_bg

    ax.axvspan(435, 520, color="#FEE2E2", alpha=0.52, label="常规能窗 (混入511与散射坪)")
    ax.plot(e_grid, tot_spec, color="#0F172A", lw=2.1, label="复合退化总响应谱 (解析)")
    ax.fill_between(e_grid, 0, pk_478, color="#3B82F6", alpha=0.35, label="478 keV 目标全能峰响应")
    ax.plot(e_grid, pk_511, color="#D97706", ls="--", lw=1.8, label="511 keV 湮灭邻峰交叠")
    ax.plot(e_grid, cont_bg, color="#7C3AED", ls="-.", lw=1.6, label="2.223 MeV等康普顿散射坪")

    ymax_b = float(tot_spec.max()) * 1.28
    ax.set_ylim(0, ymax_b)
    ax.set_xlim(150, 680)
    ax.annotate("FWHM≈8.5%下\n两峰显著交叠", xy=(496, float(tot_spec[np.argmin(np.abs(e_grid - 496))])),
                xytext=(548, ymax_b * 0.48), fontsize=8.3, color="#991B1B", fontweight="bold",
                arrowprops=dict(arrowstyle="->", color="#DC2626", lw=1.2))
    ax.set_xlabel("沉积能量 $E_{\\mathrm{dep}}$ (keV)", fontsize=10.2)
    ax.set_ylabel("相对响应概率密度 ($\\mathrm{keV^{-1}}$)", fontsize=10.0)
    ax.set_title("(b) 有限能量分辨下多能峰交叠机理", fontsize=11.0, fontweight="bold")
    ax.tick_params(labelsize=8.8)
    ax.legend(fontsize=7.3, loc="upper left")
    ax.grid(True, alpha=0.22)

    # ---------------------------------------------------------
    # (c) 解析康普顿运动学：478 keV 反冲电子能量与能量噪声测角误差传递
    # ---------------------------------------------------------
    ax = axes[2]
    theta_deg = np.linspace(16.0, 105.0, 200)
    theta_rad = np.radians(theta_deg)
    e0 = 477.6
    e2 = e0 / (1.0 + (e0 / ME_C2_KEV) * (1.0 - np.cos(theta_rad)))
    e1 = e0 - e2  # 反冲电子沉积能量

    # 标准康普顿公式误差传递: cos(theta) = 1 - m_e c^2 * (1/E2 - 1/(E1+E2))
    s1 = sigma_det(e1)
    s2 = sigma_det(e2)
    dcos_de1 = ME_C2_KEV / (e0 ** 2)
    dcos_de2 = ME_C2_KEV * (1.0 / (e2 ** 2) - 1.0 / (e0 ** 2))
    sig_cos = np.sqrt((dcos_de1 * s1) ** 2 + (dcos_de2 * s2) ** 2)
    fwhm_theta_en = np.degrees(sig_cos / np.sin(theta_rad)) * 2.35482

    ax.plot(theta_deg, e1, color="#059669", lw=2.2, label="前层反冲电子能量 $E_1(\\theta)$")
    ax.axhspan(0, 80, color="#ECFDF5", alpha=0.55)
    ax.set_xlabel("康普顿散射角 $\\theta$ (deg)", fontsize=10.2)
    ax.set_ylabel("反冲电子沉积能量 $E_1$ (keV)", fontsize=10.0, color="#065F46")
    ax.set_ylim(0, 265)
    ax.tick_params(labelsize=8.8)

    ax_r = ax.twinx()
    ax_r.plot(theta_deg, fwhm_theta_en, color="#DC2626", ls="--", lw=2.0, label="能量噪声致测角展宽 $\\mathrm{FWHM}_\\theta$")
    ax_r.set_ylabel("能量项测角展宽 $\\mathrm{FWHM}_\\theta$ (deg)", fontsize=9.6, color="#991B1B")
    ax_r.set_ylim(3.0, 14.5)
    ax_r.tick_params(labelsize=8.8)

    ax.text(46, 15, "中小角度 $E_1$ 仅数十 keV\n易受噪声与阈值制约", fontsize=8.1, color="#065F46", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#A7F3D0", alpha=0.88))
    ax.set_title("(c) 478 keV散射能量与测角误差传递", fontsize=11.0, fontweight="bold")
    ax.grid(True, alpha=0.22)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_r.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7.5, loc="upper left")

    plt.tight_layout()
    p = os.path.join(OUT_DIR, "fig1_physics_mechanism.png")
    plt.savefig(p, dpi=450, bbox_inches="tight")
    plt.close(fig)
    return p


def generate_clean_fig3_simplified_model():
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.7), dpi=500, gridspec_kw={"width_ratios": [1.10, 1.0]})

    # (a) 分区域准直—康普顿复合探测简化几何模型（含 6LiF 热中子屏蔽与准直隔离腔）
    ax = axes[0]
    ax.set_xlim(-68, 70)
    ax.set_ylim(-40, 204)
    ax.axis("off")
    ax.set_title("(a) 前期简化分区域准直—康普顿复合探测几何模型示意", fontsize=10.9, fontweight="bold", pad=8)

    # 3D Water Phantom & 2D Reference Target Plane
    phantom = FancyBboxPatch((-48, 157), 96, 34, boxstyle="round,pad=0.3,rounding_size=4.0",
                             fc="#EFF6FF", ec="#2563EB", lw=1.4, ls="--")
    ax.add_patch(phantom)
    ax.text(-45, 184.2, "三维水模体积 (含组织散射/衰减)", fontsize=8.6, fontweight="bold", color="#1E3A8A")
    ax.plot([-46, 46], [171, 171], color="#64748B", ls=":", lw=1.1)
    ax.text(-45, 161.2, "单视角二维参考平面 $z_s$", fontsize=7.8, color="#334155")

    tumor = Circle((-8, 171), 6.0, fc="#EF4444", ec="#991B1B", lw=1.2, alpha=0.92, zorder=4)
    ax.add_patch(tumor)
    ax.text(-8, 171, "$^{10}$B", ha="center", va="center", fontsize=7.9, color="white", fontweight="bold", zorder=5)
    ax.plot(26, 178, marker="*", markersize=8.5, color="#7C3AED", zorder=4)
    ax.text(28.5, 176.5, "$^1$H(n,$\\gamma$)本底", fontsize=8.0, color="#5B21B6")

    # 6LiF Thermal Neutron Shielding Layer in front of collimator/detector (z = 47..50)
    lif = Rectangle((-39, 47.0), 78, 3.2, fc="#FEF3C7", ec="#D97706", lw=1.1)
    ax.add_patch(lif)
    ax.text(40.5, 48.5, "$^6$LiF 热中子屏蔽层\n(滤除热中子)", va="center", fontsize=8.0, fontweight="bold", color="#92400E")

    # Central Tungsten Knife-Edge Pinhole + Vertical Shielding Baffle Walls (isolating central pinhole zone [-14, 14] on D1!)
    w_left = Polygon([(-16.5, 30), (-5.5, 30), (-1.6, 36), (-5.5, 42), (-16.5, 42)], closed=True, fc="#475569", ec="#1E293B", lw=1.2)
    w_right = Polygon([(16.5, 30), (5.5, 30), (1.6, 36), (5.5, 42), (16.5, 42)], closed=True, fc="#475569", ec="#1E293B", lw=1.2)
    baffle_l = Rectangle((-16.5, 3.5), 3.0, 26.5, fc="#64748B", ec="#1E293B", lw=1.0)
    baffle_r = Rectangle((13.5, 3.5), 3.0, 26.5, fc="#64748B", ec="#1E293B", lw=1.0)
    for p_patch in (w_left, w_right, baffle_l, baffle_r):
        ax.add_patch(p_patch)
    ax.text(-61.5, 34.5, "中心厚钨刀口\n小孔与防串扰侧壁", fontsize=8.0, fontweight="bold", color="#1E293B")

    # Open Peripheral Compton Coincidence Window Labels (|x| > 16.5 mm)
    ax.annotate("", xy=(17.5, 36), xytext=(38.5, 36), arrowprops=dict(arrowstyle="<->", lw=1.2, color="#059669"))
    ax.text(28.0, 39.5, "外围符合散射窗", ha="center", fontsize=7.9, fontweight="bold", color="#065F46")

    # Front scatter detector D1 (z = 0) & Rear absorber detector D2 (z = -24)
    d1 = Rectangle((-38, -3.0), 76, 6.0, fc="#DBEAFE", ec="#1D4ED8", lw=1.5)
    d2 = Rectangle((-40, -31.0), 80, 14.0, fc="#DCFCE7", ec="#059669", lw=1.5)
    ax.add_patch(d1)
    ax.add_patch(d2)
    ax.text(39.5, 0.0, "前层散射层 D1", va="center", fontsize=8.4, color="#1E3A8A", fontweight="bold")
    ax.text(41.5, -24.0, "后层吸收层 D2", va="center", fontsize=8.4, color="#065F46", fontweight="bold")

    # Ray ①: Valid Pinhole Collimation Ray into isolated central zone of D1
    ax.annotate("", xy=(1.8, 0.5), xytext=(-8.0, 171.0),
                arrowprops=dict(arrowstyle="-|>,head_width=0.33", lw=2.0, color="#2563EB"))
    ax.plot(1.8, 0.5, "o", color="#2563EB", markersize=5.8)
    ax.text(-61.5, 114, "① 中心小孔准直事例\n(独立腔体防穿板淹没)", fontsize=8.0, color="#1D4ED8", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.2", fc="#EFF6FF", ec="#93C5FD", alpha=0.92))

    # Ray ②: Knife-edge penetration / scatter near aperture
    ax.plot([-8.0, -2.8], [171.0, 37.5], color="#D97706", lw=1.5, ls="--")
    ax.annotate("", xy=(-6.5, 0.8), xytext=(-2.8, 37.5),
                arrowprops=dict(arrowstyle="-|>,head_width=0.28", lw=1.5, ls="--", color="#D97706"))
    ax.text(-61.5, 11, "② 刀口穿壁/散射", fontsize=7.9, color="#B45309")

    # Ray ③: High-efficiency Unobstructed Peripheral 2-hit Compton Event (entering outer coincidence window!)
    p_d1 = np.array([25.0, 0.0])
    p_d2 = np.array([31.5, -24.0])
    ax.plot([-8.0, p_d1[0]], [171.0, p_d1[1]], color="#059669", lw=1.9)
    ax.annotate("", xy=(p_d2[0], p_d2[1]), xytext=(p_d1[0], p_d1[1]),
                arrowprops=dict(arrowstyle="-|>,head_width=0.33", lw=1.9, color="#059669"))
    ax.plot(*p_d1, "o", color="#10B981", markersize=5.8, mec="#065F46")
    ax.plot(*p_d2, "s", color="#059669", markersize=5.8, mec="#064E3B")
    # Backprojected cone passing through (-8, 171)
    ax.plot([p_d1[0], -8.0], [p_d1[1], 171.0], color="#10B981", lw=1.1, ls=":")
    ax.plot([p_d1[0], 12.0], [p_d1[1], 171.0], color="#10B981", lw=1.1, ls=":")
    cone_poly = Polygon([p_d1, (-8.0, 171.0), (12.0, 171.0)], closed=True, fc="#10B981", alpha=0.13)
    ax.add_patch(cone_poly)
    ax.text(8, 86, "③ 外围窗双层符合康普顿\n(大立体角高几何效率)", fontsize=8.0, color="#065F46", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.2", fc="#ECFDF5", ec="#6EE7B7", alpha=0.92))

    # Ray ④: 2.223 MeV high-energy gamma background
    ax.annotate("", xy=(-24.0, -22.0), xytext=(26.0, 178.0),
                arrowprops=dict(arrowstyle="-|>,head_width=0.30", lw=1.4, ls="-.", color="#7C3AED"))
    ax.text(19, 133, "④ 2.223 MeV\n强穿透本底", fontsize=8.0, color="#6D28D9", fontweight="bold")

    ax.annotate("", xy=(-65.5, 188), xytext=(-65.5, -32), arrowprops=dict(arrowstyle="->", lw=1.2, color="#64748B"))
    ax.text(-68.0, 191, "$+z$", fontsize=8.8, color="#47556B", fontweight="bold")

    # (b) 位置灵敏探测器两类读出构型参数化建模示意
    axb = axes[1]
    axb.set_xlim(0, 100)
    axb.set_ylim(0, 100)
    axb.axis("off")
    axb.set_title("(b) 位置灵敏探测器两类典型构型建模示意", fontsize=11.0, fontweight="bold", pad=8)

    card1 = FancyBboxPatch((3, 52), 94, 43, boxstyle="round,pad=0.4,rounding_size=2.0", fc="#F8FAFC", ec="#2563EB", lw=1.6)
    axb.add_patch(card1)
    axb.text(50, 90.5, "构型 I：离散像素化闪烁晶体阵列 (如 1.0 mm 级节距)", ha="center", va="center",
             fontsize=10.0, fontweight="bold", color="#1E40AF")

    gx0, gy0, cell = 8, 59, 4.2
    for ix in range(6):
        for iy in range(5):
            is_hit = (ix == 2 and iy == 2)
            is_xtalk = (abs(ix - 2) + abs(iy - 2) == 1)
            fc_c = "#F59E0B" if is_hit else ("#FDE68A" if is_xtalk else "#DBEAFE")
            r_cell = Rectangle((gx0 + ix * cell, gy0 + iy * cell), cell - 0.5, cell - 0.5, fc=fc_c, ec="#1E40AF", lw=0.8)
            axb.add_patch(r_cell)
    axb.plot(gx0 + 2 * cell + 1.85, gy0 + 2 * cell + 1.85, "+", color="#991B1B", markersize=8, mew=1.8)
    axb.text(gx0 + 12.5, gy0 - 3.6, "像素网格量化 + 邻道光串扰", ha="center", fontsize=8.2, color="#1E3A8A")

    axb.text(
        40, 70.5,
        "• 横向定位：像素网格中心离散化 ($\\sigma_{xy} \\approx p/\\sqrt{12}$)\n"
        "• 深度响应：单端读出受晶体层厚 DOI 不确定度制约\n"
        "  (双端读出可进一步提供轴向作用深度估计)\n"
        "• 通道效应：光学反射膜串扰与单通道阈值截断",
        ha="left", va="center", fontsize=8.6, color="#0F172A", linespacing=1.45,
    )

    card2 = FancyBboxPatch((3, 4), 94, 43, boxstyle="round,pad=0.4,rounding_size=2.0", fc="#F8FAFC", ec="#059669", lw=1.6)
    axb.add_patch(card2)
    axb.text(50, 42.5, "构型 II：连续闪烁晶体位置灵敏探测器 (非切割阵列构型)", ha="center", va="center",
             fontsize=10.0, fontweight="bold", color="#065F46")

    slab = Rectangle((8, 16), 25, 16, fc="#D1FAE5", ec="#059669", lw=1.4)
    axb.add_patch(slab)
    hit_pt = (20.5, 26.5)
    axb.plot(*hit_pt, "*", color="#DC2626", markersize=9)
    light_cone = Polygon([hit_pt, (10.5, 16.0), (30.5, 16.0)], closed=True, fc="#FBBF24", alpha=0.38)
    axb.add_patch(light_cone)
    for sx in range(5):
        sipm = Rectangle((8.5 + sx * 4.9, 13.0), 4.4, 2.6, fc="#334155", ec="#0F172A", lw=0.7)
        axb.add_patch(sipm)
    axb.text(20.5, 8.8, "闪烁光空间展宽 + SiPM阵列读出", ha="center", fontsize=8.2, color="#065F46")

    axb.text(
        38.5, 22.5,
        "• 横向定位：连续光分布重心/回归定位 ($\\mathrm{FWHM}_{xy}$)\n"
        "  (晶体无切割死区，空间响应连续平滑)\n"
        "• 深度关联：可结合光斑展宽宽度估计作用深度 DOI\n"
        "• 统一接口：两类构型均输出标准 $(x, y, z, E)$ 事件流",
        ha="left", va="center", fontsize=8.5, color="#0F172A", linespacing=1.45,
    )

    plt.tight_layout()
    p = os.path.join(OUT_DIR, "fig3_simplified_simulation_model.png")
    plt.savefig(p, dpi=500, bbox_inches="tight")
    plt.close(fig)
    return p


if __name__ == "__main__":
    p1 = generate_pure_analytical_fig1()
    p3 = generate_clean_fig3_simplified_model()
    print("Generated Fig 1 and Fig 3 in:", OUT_DIR)
