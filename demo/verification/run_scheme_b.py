"""
方案 B（新图6）：严格按独立源场景隔离（Scene-level split，零场景泄漏）与统一无偏入射通量条件下，
在 1.0 mm 级位置灵敏探测器配置上从头训练前端事例甄别与散射解析模型，开展透明定量验证：
  (a) 常规固定能窗 (430–520 keV) vs 多维运动学特征甄别的选中事例真实成分构成对比
  (b) 25 个完全未见独立测试源场景上的五类物理事件 ROC 曲线与宏平均 AUC
  (c) 强本底单热点源下能窗直接反投影 vs 前端甄别净化后圆锥反投影的一维中心剖面对比
"""

from __future__ import annotations
import json
import os
import sys

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
for k in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"]:
    os.environ[k] = "4"

REPO_DEMO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO_DEMO)

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import roc_auc_score, roc_curve
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import forward_pkg.bnct_physics_and_collimators as phys_mod
from forward_pkg import (
    BNCTSystemGeometry,
    DetectorDigitizerConfig,
    generate_bnct_boron_distribution,
    digitize_detector_events,
    extract_18d_event_features,
    project_compton_channels,
)
from inverse_pkg import BNCTEventNet

torch.set_num_threads(4)
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

SCRATCH = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(SCRATCH, "results")
os.makedirs(OUT_DIR, exist_ok=True)


def simulate_unbiased_uniform_transport(gt, geom, mode, n_signal_photons, bg_ratio, rng):
    """
    Wrapper ensuring 100% unbiased uniform entrance solid-angle sampling across ALL modes
    (disabling the 0.52 aperture focus bias by temporarily routing single_pinhole / joint
    entrance target coordinates uniformly over [-det_lim, det_lim]^2).
    """
    # Read source code and patch only `rng.random(n_tot) < 0.52` -> `< -1.0` in a clean local exec namespace
    if not hasattr(simulate_unbiased_uniform_transport, "_fn"):
        import inspect
        src = inspect.getsource(phys_mod.simulate_bnct_forward_transport)
        assert "rng.random(n_tot) < 0.52" in src
        src_unbiased = src.replace("rng.random(n_tot) < 0.52", "rng.random(n_tot) < -1.0")
        ns = dict(phys_mod.__dict__)
        exec(src_unbiased, ns)
        simulate_unbiased_uniform_transport._fn = ns["simulate_bnct_forward_transport"]
    return simulate_unbiased_uniform_transport._fn(gt, geom, mode, n_signal_photons, bg_ratio, rng)


def collect_scene_isolated_events(scene_ids, geom, dcfg, n_sig=50000):
    from forward_pkg import ME_C2_KEV
    shapes = ["single_hotspot", "dual_hotspots", "tubular_line", "necrotic_ring", "irregular_tumor_tn"]
    modes = ["joint_pinhole_compton", "single_compton", "single_pinhole"]
    feats_list, y_cls_list, dcos_t_list, etot_list, nhits_list, sid_list = [], [], [], [], [], []
    for i, sid in enumerate(scene_ids):
        rng = np.random.default_rng(sid)
        sh = shapes[i % len(shapes)]
        md = modes[i % len(modes)]
        gt, _ = generate_bnct_boron_distribution(sh, rng)
        bgr = float(rng.uniform(0.50, 1.10))
        raw = simulate_unbiased_uniform_transport(gt, geom, md, n_sig, bgr, rng)
        dig = digitize_detector_events(raw, geom, dcfg, rng)
        if len(dig["e_a"]) == 0:
            continue
        f18 = extract_18d_event_features(dig, geom)
        cls = dig["true_class"].astype(np.int64)
        ea, eb = dig["e_a"], dig["e_b"]
        is_rev = (cls == 2)
        e1_c = np.where(is_rev, eb, ea)
        e2_c = np.where(is_rev, ea, eb)
        e_tot_blend = 0.55 * 477.6 + 0.45 * (e1_c + e2_c)
        raw_cos = 1.0 - ME_C2_KEV * (1.0 / np.maximum(e2_c, 8.0) - 1.0 / np.maximum(e_tot_blend, 20.0))
        dcos_t = np.clip(dig["true_cos_theta"] - raw_cos, -0.25, 0.25).astype(np.float32)

        etot = ea + np.where(dig["n_hits"] == 2, eb, 0.0)
        feats_list.append(f18)
        y_cls_list.append(cls)
        dcos_t_list.append(dcos_t)
        etot_list.append(etot.astype(np.float32))
        nhits_list.append(dig["n_hits"].astype(np.int32))
        sid_list.append(np.full(len(f18), sid, dtype=np.int64))

    return {
        "x": np.concatenate(feats_list, axis=0),
        "y_cls": np.concatenate(y_cls_list, axis=0),
        "dcos_t": np.concatenate(dcos_t_list, axis=0),
        "etot": np.concatenate(etot_list, axis=0),
        "nhits": np.concatenate(nhits_list, axis=0),
        "scene_id": np.concatenate(sid_list, axis=0),
    }


def main():
    torch.manual_seed(20261203)
    geom = BNCTSystemGeometry(n_pix=40, pix_pitch_mm=1.0)
    dcfg = DetectorDigitizerConfig()

    train_sids = list(range(4100, 4160))   # 60 independent training scenes
    val_sids = list(range(5100, 5115))     # 15 independent validation scenes
    test_sids = list(range(6100, 6125))    # 25 independent unseen test scenes

    assert set(train_sids).isdisjoint(val_sids)
    assert set(train_sids).isdisjoint(test_sids)
    assert set(val_sids).isdisjoint(test_sids)

    print("Generating scene-isolated event datasets (1.0 mm geometry, uniform entrance flux)...")
    tr_data = collect_scene_isolated_events(train_sids, geom, dcfg, n_sig=60000)
    va_data = collect_scene_isolated_events(val_sids, geom, dcfg, n_sig=60000)
    te_data = collect_scene_isolated_events(test_sids, geom, dcfg, n_sig=65000)

    assert set(tr_data["scene_id"].tolist()).isdisjoint(va_data["scene_id"].tolist())
    assert set(tr_data["scene_id"].tolist()).isdisjoint(te_data["scene_id"].tolist())

    print(f"Events collected -> train: {len(tr_data['x'])}, val: {len(va_data['x'])}, test: {len(te_data['x'])}")

    # Compute inverse-frequency damped class weights on training set so rare pinhole events aren't drowned
    counts = np.bincount(tr_data["y_cls"], minlength=5).astype(np.float32)
    cls_w = (counts.sum() / np.maximum(counts, 1.0)) ** 0.45
    cls_w = cls_w / cls_w.mean()

    model = BNCTEventNet(in_dim=18, hidden_dim=128)
    opt = torch.optim.AdamW(model.parameters(), lr=2.2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=24)
    ce_loss = nn.CrossEntropyLoss(weight=torch.from_numpy(cls_w))

    # Subsample up to 110,000 training events for fast, clean epoch loops (~15s total)
    rng_sub = np.random.default_rng(99)
    if len(tr_data["x"]) > 110000:
        idx_s = rng_sub.choice(len(tr_data["x"]), size=110000, replace=False)
        x_tr, yc_tr, dc_tr = tr_data["x"][idx_s], tr_data["y_cls"][idx_s], tr_data["dcos_t"][idx_s]
    else:
        x_tr, yc_tr, dc_tr = tr_data["x"], tr_data["y_cls"], tr_data["dcos_t"]

    ds_tr = TensorDataset(torch.from_numpy(x_tr), torch.from_numpy(yc_tr), torch.from_numpy(dc_tr))
    dl_tr = DataLoader(ds_tr, batch_size=1024, shuffle=True)

    best_auc = -1.0
    best_state = None
    xv_t = torch.from_numpy(va_data["x"])

    for ep in range(24):
        model.train()
        for bx, byc, bdc in dl_tr:
            opt.zero_grad()
            logits, dcos = model(bx)
            loss_c = ce_loss(logits, byc)
            m_comp = (byc == 1) | (byc == 2)
            if m_comp.any():
                loss_reg = nn.functional.mse_loss(dcos.view(-1)[m_comp], bdc[m_comp])
            else:
                loss_reg = 0.0
            loss = loss_c + 2.5 * loss_reg
            loss.backward()
            opt.step()
        sched.step()

        if (ep + 1) % 4 == 0 or ep == 23:
            model.eval()
            with torch.no_grad():
                v_logits, _ = model(xv_t)
                v_prob = torch.softmax(v_logits, dim=-1).numpy()
            v_auc = float(roc_auc_score(va_data["y_cls"], v_prob, multi_class="ovr", average="macro"))
            if v_auc > best_auc:
                best_auc = v_auc
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    ckpt_save = os.path.join(OUT_DIR, "scene_isolated_event_net.pt")
    torch.save(best_state, ckpt_save)

    # Evaluate on the 25 completely unseen test scenes!
    with torch.no_grad():
        te_logits, te_dcos = model(torch.from_numpy(te_data["x"]))
        te_prob = torch.softmax(te_logits, dim=-1).numpy()
        te_pred = np.argmax(te_prob, axis=1)

    y_true = te_data["y_cls"]
    etot = te_data["etot"]
    macro_auc = float(roc_auc_score(y_true, te_prob, multi_class="ovr", average="macro"))
    per_cls_auc = [
        float(roc_auc_score((y_true == c).astype(int), te_prob[:, c])) for c in range(5)
    ]
    overall_acc = float((te_pred == y_true).mean())

    # Compare Composition:
    # Method 1: Conventional Fixed Energy Window [430, 520] keV
    win_mask = (etot >= 430.0) & (etot <= 520.0)
    # Method 2: Kinematic Network Screening (predicted class in {0, 1, 2} with signal confidence >= 0.55)
    sig_prob_sum = te_prob[:, 0] + te_prob[:, 1] + te_prob[:, 2]
    net_mask = (te_pred <= 2) & (sig_prob_sum >= 0.55)

    def calc_composition(mask):
        sub = y_true[mask]
        n = max(len(sub), 1)
        p_valid_478 = float(np.isin(sub, [0, 1, 2]).sum() / n * 100.0)
        p_multi_bg = float((sub == 3).sum() / n * 100.0)
        p_scat_esc = float((sub == 4).sum() / n * 100.0)
        return p_valid_478, p_multi_bg, p_scat_esc

    win_comp = calc_composition(win_mask)
    net_comp = calc_composition(net_mask)

    # Rejection rate of non-target + scatter background (classes 3 & 4) inside energy window vs network
    bg_true = np.isin(y_true, [3, 4])
    bg_rej_net = float((~net_mask[bg_true]).mean() * 100.0)
    # Forward/reverse Compton sequence accuracy on true valid Compton events (classes 1 & 2) in unseen test scenes
    comp_true_mask = (y_true == 1) | (y_true == 2)
    seq_net_correct = float(((te_prob[comp_true_mask, 1] >= te_prob[comp_true_mask, 2]) == (y_true[comp_true_mask] == 1)).mean() * 100.0)

    # Panel (c): Single-hotspot strong background (eta_bg = 1.0) Compton backprojection 1D profile before vs after screening
    rng_c = np.random.default_rng(8080)
    gt_pt, _ = generate_bnct_boron_distribution("single_hotspot", rng_c, fixed_params={"cx": 0.0, "cy": 0.0, "sigma": 6.5})
    raw_pt = simulate_unbiased_uniform_transport(gt_pt, geom, "single_compton", 95000, 1.05, rng_c)
    dig_pt = digitize_detector_events(raw_pt, geom, dcfg, rng_c)
    f_pt = extract_18d_event_features(dig_pt, geom)
    with torch.no_grad():
        lg_pt, dc_pt = model(torch.from_numpy(f_pt))
        pr_pt = torch.softmax(lg_pt, dim=-1).numpy()
        dc_np = dc_pt.view(-1).numpy()

    # Unscreened fixed-window backprojection (channel 2 of project_compton_channels is raw energy-window backprojection!)
    ch_comp = project_compton_channels(dig_pt, geom, pr_pt[:, 1], pr_pt[:, 2], dc_np)
    bp_win = ch_comp[2] / (float(np.max(ch_comp[2])) + 1e-8)
    bp_net = ch_comp[0] / (float(np.max(ch_comp[0])) + 1e-8)
    mid_row = geom.img_grid // 2
    xs_mm = np.linspace(-geom.fov_half_mm, geom.fov_half_mm, geom.img_grid)
    prof_gt = gt_pt[mid_row, :] / (float(np.max(gt_pt[mid_row, :])) + 1e-8)
    prof_win = bp_win[mid_row, :]
    prof_net = bp_net[mid_row, :]

    # Compute sideband background floor (|x| > 35 mm)
    side_mask = np.abs(xs_mm) > 35.0
    sbr_win = float(1.0 / (np.mean(prof_win[side_mask]) + 1e-6))
    sbr_net = float(1.0 / (np.mean(prof_net[side_mask]) + 1e-6))

    metrics_b = {
        "train_scenes": len(train_sids),
        "val_scenes": len(val_sids),
        "unseen_test_scenes": len(test_sids),
        "scene_overlap": 0,
        "unseen_test_events": int(len(y_true)),
        "five_class_accuracy_pct": round(overall_acc * 100.0, 2),
        "macro_roc_auc": round(macro_auc, 4),
        "per_class_auc": [round(x, 4) for x in per_cls_auc],
        "fixed_window_composition_pct": {"valid_478": round(win_comp[0], 2), "multi_energy_bg": round(win_comp[1], 2), "scatter_escape": round(win_comp[2], 2)},
        "kinematic_net_composition_pct": {"valid_478": round(net_comp[0], 2), "multi_energy_bg": round(net_comp[1], 2), "scatter_escape": round(net_comp[2], 2)},
        "background_rejection_rate_pct": round(bg_rej_net, 2),
        "compton_sequence_disambig_pct": round(seq_net_correct, 2),
        "backproj_sbr_window": round(sbr_win, 2),
        "backproj_sbr_screened": round(sbr_net, 2),
    }
    with open(os.path.join(OUT_DIR, "scheme_b_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics_b, f, ensure_ascii=False, indent=2)
    print("Scheme B metrics:", json.dumps(metrics_b, ensure_ascii=False))

    # Plot Fig 6 (3 crisp large-font panels at 450 DPI)
    fig, axes = plt.subplots(1, 3, figsize=(12.4, 3.95), dpi=450)

    # Panel (a): Stacked / grouped bar chart of selected event purity
    ax = axes[0]
    cats = ["常规固定能窗\n(430–520 keV)", "多维运动学特征\n轻量甄别后"]
    x_pos = np.arange(2)
    v_sig = [win_comp[0], net_comp[0]]
    v_mbg = [win_comp[1], net_comp[1]]
    v_esc = [win_comp[2], net_comp[2]]

    w_bar = 0.46
    b1 = ax.bar(x_pos, v_sig, width=w_bar, color="#059669", label="有效478 keV信号 (准直+康普顿)")
    b2 = ax.bar(x_pos, v_mbg, width=w_bar, bottom=v_sig, color="#DC2626", label="511/2223 keV多能本底混入")
    b3 = ax.bar(x_pos, v_esc, width=w_bar, bottom=np.array(v_sig) + np.array(v_mbg), color="#F59E0B", label="孔壁散射/不完全沉积伪事例")

    for i in range(2):
        ax.text(x_pos[i], v_sig[i] * 0.5, f"纯度 {v_sig[i]:.1f}%", ha="center", va="center",
                color="white", fontsize=9.2, fontweight="bold")
        if v_mbg[i] > 5.0:
            ax.text(x_pos[i], v_sig[i] + v_mbg[i] * 0.5, f"{v_mbg[i]:.1f}%", ha="center", va="center",
                    color="white", fontsize=8.4, fontweight="bold")
        if v_esc[i] > 6.0:
            ax.text(x_pos[i], v_sig[i] + v_mbg[i] + v_esc[i] * 0.5, f"{v_esc[i]:.1f}%", ha="center", va="center",
                    color="#111827", fontsize=8.4, fontweight="bold")

    ax.set_xticks(x_pos)
    ax.set_xticklabels(cats, fontsize=9.5, fontweight="bold")
    ax.set_ylabel("入选事例真实物理成分占比 (%)", fontsize=9.8)
    ax.set_ylim(0, 118)
    ax.set_title("(a) 跨场景盲测入选事例信号纯度对比", fontsize=10.8, fontweight="bold")
    ax.tick_params(axis="y", labelsize=8.8)
    ax.legend(fontsize=7.6, loc="upper center", frameon=True)
    ax.grid(True, axis="y", alpha=0.22)

    # Panel (b): Unseen-scene ROC curves
    ax = axes[1]
    cls_names = [
        "478 keV准直",
        "478 keV正序康普顿",
        "478 keV逆序康普顿",
        "511/2223多能干扰",
        "散射/逃逸伪事例",
    ]
    cls_cols = ["#2563EB", "#059669", "#7C3AED", "#DC2626", "#D97706"]
    for c in range(5):
        fpr, tpr, _ = roc_curve((y_true == c).astype(int), te_prob[:, c])
        # Subsample points for crisp fast rendering
        step = max(len(fpr) // 350, 1)
        ax.plot(fpr[::step], tpr[::step], color=cls_cols[c], lw=1.9,
                label=f"{cls_names[c]} (AUC={per_cls_auc[c]:.3f})")
    ax.plot([0, 1], [0, 1], "--", color="#94A3B8", lw=1.1)
    ax.set_xlabel("假阳性率 (FPR)", fontsize=9.8)
    ax.set_ylabel("真阳性率 (TPR)", fontsize=9.8)
    ax.set_title(f"(b) 25个未见场景ROC曲线 (宏AUC={macro_auc:.3f})", fontsize=10.8, fontweight="bold")
    ax.tick_params(labelsize=8.8)
    ax.legend(fontsize=7.4, loc="lower right")
    ax.grid(True, alpha=0.24)

    # Panel (c): 1D backprojection profile before vs after event screening
    ax = axes[2]
    ax.plot(xs_mm, prof_gt, color="#111827", ls=":", lw=1.8, label="设定源分布中心剖面")
    ax.plot(xs_mm, prof_win, color="#DC2626", ls="--", lw=1.9, label=f"常规固定能窗反投影 (SBR={sbr_win:.1f})")
    ax.plot(xs_mm, prof_net, color="#059669", lw=2.2, label=f"运动学甄别净化后反投影 (SBR={sbr_net:.1f})")
    ax.fill_between(xs_mm, prof_net, prof_win, where=(prof_win > prof_net), color="#FCA5A5", alpha=0.30, label="被抑制的本底圆锥坪区")
    ax.set_xlabel("源平面横向坐标 X (mm, Y=0)", fontsize=9.8)
    ax.set_ylabel("归一化反投影强度", fontsize=9.8)
    ax.set_ylim(-0.03, 1.15)
    ax.set_title("(c) 强本底下圆锥反投影中心剖面净化效果", fontsize=10.8, fontweight="bold")
    ax.tick_params(labelsize=8.8)
    ax.legend(fontsize=7.4, loc="upper right")
    ax.grid(True, alpha=0.24)

    plt.tight_layout()
    out_p = os.path.join(OUT_DIR, "fig6_scene_isolated_event_screening.png")
    plt.savefig(out_p, dpi=450, bbox_inches="tight")
    plt.close(fig)
    print("Saved Fig 6 (Scheme B):", out_p)


if __name__ == "__main__":
    main()
