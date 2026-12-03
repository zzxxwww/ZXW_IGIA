"""
生成 600 DPI 超高清、大字号、左对齐规范排版的图2总体技术路线流程图。
"""

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

SCRATCH = os.path.dirname(os.path.abspath(__file__))
OUT_PNG = os.path.join(SCRATCH, "revised_figures", "new_fig2_overall_framework.png")
os.makedirs(os.path.dirname(OUT_PNG), exist_ok=True)


def draw_high_clarity_fig2():
    fig, ax = plt.subplots(figsize=(10.2, 5.25), dpi=600)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 51.5)
    ax.axis("off")

    def draw_box(
        x, y, w, h, title, body_lines, fc, ec, title_col,
        title_fs=13.4, body_fs=11.3, header_ratio=0.73, align_left=True, pad_left=1.5
    ):
        box = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.30,rounding_size=1.0",
            fc=fc, ec=ec, lw=2.2,
        )
        ax.add_patch(box)
        div_y = y + h * header_ratio
        ax.plot([x + 1.0, x + w - 1.0], [div_y, div_y], color=ec, lw=1.0, alpha=0.38)
        ax.text(
            x + w / 2, y + h * (header_ratio + (1.0 - header_ratio) * 0.48),
            title, ha="center", va="center",
            fontsize=title_fs, fontweight="bold", color=title_col,
        )
        if align_left:
            ax.text(
                x + pad_left, y + h * (header_ratio * 0.48),
                "\n".join(body_lines),
                ha="left", va="center",
                fontsize=body_fs, color="#0F172A", linespacing=1.40,
            )
        else:
            ax.text(
                x + w / 2, y + h * (header_ratio * 0.48),
                "\n".join(body_lines),
                ha="center", va="center",
                fontsize=body_fs, color="#0F172A", linespacing=1.38,
            )

    def arrow(x1, y1, x2, y2, col="#334155", lw=2.3):
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>,head_width=0.46,head_length=0.72", lw=lw, color=col),
        )

    # Top Main Title
    ax.text(
        50, 49.6,
        "BNCT 478 keV 位置灵敏探测器智能伽马成像总体技术路线",
        ha="center", va="center", fontsize=16.0, fontweight="bold", color="#0F172A",
    )

    # Top Row (y = 22.8 .. 46.5)
    # 1. 模块一
    draw_box(
        0.7, 22.8, 29.8, 23.6,
        "模块一：粒子输运与响应模拟",
        [
            "• 478 keV信号与511/2223 keV本底",
            "• 像素阵列 / 连续晶体位置灵敏建模",
            "• 能量展宽、位置/DOI与噪声修正",
            "• 构建多源形态标注模拟数据集",
        ],
        fc="#ECFDF5", ec="#059669", title_col="#065F46",
        title_fs=13.2, body_fs=11.0, header_ratio=0.75, pad_left=1.3,
    )

    # 2. 前端事例甄别与解析
    draw_box(
        33.5, 23.6, 23.2, 22.0,
        "前端事例甄别与解析",
        [
            "• 位置-能量-余弦自洽特征",
            "• 甄别有效准直与康普顿事例",
            "• 抑制多能本底与散射伪事例",
            "• 恢复双点康普顿散射顺序",
        ],
        fc="#FFFBEB", ec="#D97706", title_col="#92400E",
        title_fs=13.0, body_fs=10.9, header_ratio=0.75, pad_left=1.2,
    )

    arrow(30.8, 34.6, 33.2, 34.6, "#059669")

    # 3. 双特征分支
    draw_box(
        59.6, 35.6, 19.6, 10.8,
        "小孔准直特征分支",
        [
            "针孔投影与穿壁退化校正",
            "提取局部空间位置与边缘",
        ],
        fc="#EFF6FF", ec="#2563EB", title_col="#1E40AF",
        title_fs=12.6, body_fs=10.8, header_ratio=0.61, align_left=False,
    )

    draw_box(
        59.6, 22.8, 19.6, 10.8,
        "康普顿散射特征分支",
        [
            "列表圆锥反投影特征映射",
            "大感受野聚合散射方向信息",
        ],
        fc="#F5F3FF", ec="#7C3AED", title_col="#5B21B6",
        title_fs=12.6, body_fs=10.8, header_ratio=0.61, align_left=False,
    )

    arrow(57.0, 37.5, 59.3, 41.0, "#2563EB")
    arrow(57.0, 31.8, 59.3, 28.2, "#7C3AED")

    # 4. 联合解析与重建
    draw_box(
        82.1, 23.6, 17.2, 22.0,
        "联合解析与重建",
        [
            "• 跨通道自适应融合",
            "• 轻量化解析网络",
            "• 结合统计迭代精修",
            "• 快速重建源分布图",
        ],
        fc="#FEF2F2", ec="#DC2626", title_col="#991B1B",
        title_fs=13.0, body_fs=10.9, header_ratio=0.75, pad_left=1.1,
    )

    arrow(79.5, 41.0, 81.8, 36.6, "#DC2626")
    arrow(79.5, 28.2, 81.8, 32.6, "#DC2626")

    # Bottom Row (y = 1.2 .. 18.8)
    # 5. 模块二
    draw_box(
        0.7, 1.2, 47.4, 17.6,
        "模块二：分步基准与联合解析成像软件包",
        [
            "• 路线A 小孔准直解析成像：评估单孔穿壁校正与低计数表现",
            "• 路线B 康普顿散射解析成像：评估宽圆锥伪影抑制与分辨力",
            "• 路线C 准直—康普顿联合重建：对比直接解析与融合迭代优化",
        ],
        fc="#F0F9FF", ec="#0284C7", title_col="#075985",
        title_fs=13.2, body_fs=10.9, header_ratio=0.70, pad_left=1.5,
    )

    # 6. 模块三
    draw_box(
        51.3, 1.2, 48.0, 17.6,
        "模块三：统一基准多方案评估与适用边界阐释",
        [
            "• 统一通量对比小孔准直、康普顿散射及联合重建精度与耗时",
            "• 阐明特定几何下平行板多孔视场受限与编码板穿板伪影机理",
            "• 交付两套软件包、多工况标注模拟数据集与性能评估报告",
        ],
        fc="#F8FAFC", ec="#334155", title_col="#0F172A",
        title_fs=13.2, body_fs=10.9, header_ratio=0.70, pad_left=1.5,
    )

    arrow(15.6, 22.5, 20.5, 19.1, "#0284C7")
    arrow(90.7, 23.3, 80.5, 19.1, "#DC2626")
    arrow(48.4, 10.0, 51.0, 10.0, "#334155")

    plt.tight_layout(pad=0.2)
    plt.savefig(OUT_PNG, dpi=600, bbox_inches="tight")
    plt.close(fig)
    print("Saved polished 600-DPI Fig 2:", OUT_PNG, os.path.getsize(OUT_PNG))


if __name__ == "__main__":
    draw_high_clarity_fig2()
