"""
方案 C（新图7与新图8）：
在统一无偏各向同性入口通量、1.0 mm 级位置灵敏探测器配置及严格跨场景隔离条件下，
真实训练并系统对比：
  1) 小孔准直解析成像 (SinglePinholeNet)
  2) 康普顿散射解析成像 (SingleComptonNet)
  3) 多轮列表模式统计迭代重建 (30-iter Joint List-Mode MLEM, LM-MLEM)
  4) 纯轻量化双通道网络直接解析 (JointDirectNet)
  5) 少量快速列表模式统计迭代 (5-iter LM-MLEM) 物理初值 + 轻量化双通道网络协同重建 (JointSynergyNet)
采用固定45个未见独立测试源分布开展多光子计数水平配对评测，并按标准矩阵免存储（on-the-fly）列表模式实测本机 CPU 全流程单帧耗时（零人工常数）。
"""

from __future__ import annotations
import inspect
import json
import os
import sys
import time

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
for k in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"]:
    os.environ[k] = "4"

REPO_DEMO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO_DEMO)

import numpy as np
from scipy.signal import fftconvolve
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import forward_pkg.bnct_physics_and_collimators as phys_mod
from forward_pkg.bnct_physics_and_collimators import ME_C2_KEV
from forward_pkg import (
    BNCTSystemGeometry,
    DetectorDigitizerConfig,
    generate_bnct_boron_distribution,
    digitize_detector_events,
    extract_18d_event_features,
    project_pinhole_channels,
    project_compton_channels,
)
from inverse_pkg import BNCTEventNet, SinglePinholeNet, SingleComptonNet, JointBNCTReconNet
from run_bnct_experiments import compute_psnr, compute_rmse, compute_ssim, weighted_recon_loss

torch.set_num_threads(4)
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

SCRATCH = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(SCRATCH, "results")
os.makedirs(OUT_DIR, exist_ok=True)

SHAPES = ["single_hotspot", "dual_hotspots", "tubular_line", "necrotic_ring", "irregular_tumor_tn"]


def get_unbiased_transport_fn():
    src = inspect.getsource(phys_mod.simulate_bnct_forward_transport)
    assert "rng.random(n_tot) < 0.52" in src
    src_u = src.replace("rng.random(n_tot) < 0.52", "rng.random(n_tot) < -1.0")
    ns = dict(phys_mod.__dict__)
    exec(src_u, ns)
    return ns["simulate_bnct_forward_transport"]


SIM_UNBIASED = get_unbiased_transport_fn()


def build_pinhole_psf_and_vox(geom: BNCTSystemGeometry):
    g = geom.img_grid
    half = g // 2
    ax = np.arange(-half, g - half, dtype=np.float32) * (2.0 * geom.fov_half_mm / (g - 1))
    xx, yy = np.meshgrid(ax, ax)
    rr2 = xx ** 2 + yy ** 2
    k_pin = 0.78 * np.exp(-rr2 / (2.0 * 6.5 ** 2)) + 0.22 * np.exp(-rr2 / (2.0 * 15.5 ** 2))
    k_pin = (k_pin / k_pin.sum()).astype(np.float32)

    coords = np.linspace(-geom.fov_half_mm, geom.fov_half_mm, g, dtype=np.float32)
    vx, vy = np.meshgrid(coords, coords)
    vox_flat = torch.from_numpy(
        np.stack([vx, vy, np.full_like(vx, geom.source_z_mm)], axis=-1).reshape(-1, 3).astype(np.float32)
    )
    return k_pin, vox_flat


def extract_compton_listmode_events(
    dig: dict,
    ai_fwd_w: np.ndarray | None = None,
    ai_rev_w: np.ndarray | None = None,
    ai_dcos: np.ndarray | None = None,
    max_events: int = 2400,
):
    """提取用于列表模式 LM-MLEM 的逐条双层康普顿散射几何参数 (r1, axis_u, cos_theta, event_weight)。"""
    two = np.flatnonzero(dig["n_hits"] == 2)
    if len(two) == 0:
        z0 = np.zeros((0, 3), dtype=np.float32)
        z1 = np.zeros(0, dtype=np.float32)
        return z0, z0, z1, z1

    ra = dig["r_a"][two]
    rb = dig["r_b"][two]
    ea = dig["e_a"][two]
    eb = dig["e_b"][two]
    esum = ea + eb

    if ai_fwd_w is not None and ai_rev_w is not None:
        wf = ai_fwd_w[two]
        wr = ai_rev_w[two]
        wtot = wf + wr
        keep = np.flatnonzero(wtot > 0.28)
        if len(keep) > max_events:
            keep = keep[np.argsort(-wtot[keep])[:max_events]]
        if len(keep) == 0:
            z0 = np.zeros((0, 3), dtype=np.float32)
            z1 = np.zeros(0, dtype=np.float32)
            return z0, z0, z1, z1
        rev = wr[keep] > wf[keep]
        r1 = np.where(rev[:, None], rb[keep], ra[keep])
        r2 = np.where(rev[:, None], ra[keep], rb[keep])
        e1 = np.where(rev, eb[keep], ea[keep])
        e2 = np.where(rev, ea[keep], eb[keep])
        etot = 0.55 * 477.6 + 0.45 * (e1 + e2)
        cos_c = 1.0 - ME_C2_KEV * (1.0 / np.maximum(e2, 8.0) - 1.0 / np.maximum(etot, 20.0))
        if ai_dcos is not None:
            cos_c = cos_c + ai_dcos[two[keep]]
        ev_w = wtot[keep].astype(np.float32)
    else:
        in_win = (esum >= 425.0) & (esum <= 530.0)
        idx_w = np.flatnonzero(in_win)[:max_events]
        if len(idx_w) == 0:
            z0 = np.zeros((0, 3), dtype=np.float32)
            z1 = np.zeros(0, dtype=np.float32)
            return z0, z0, z1, z1
        la_w = dig["layer_a"][two[idx_w]]
        lb_w = dig["layer_b"][two[idx_w]]
        sw = (la_w == 1) & (lb_w == 0)
        r1 = np.where(sw[:, None], rb[idx_w], ra[idx_w])
        r2 = np.where(sw[:, None], ra[idx_w], rb[idx_w])
        e2 = np.where(sw, ea[idx_w], eb[idx_w])
        cos_c = 1.0 - ME_C2_KEV * (1.0 / np.maximum(e2, 8.0) - 1.0 / np.maximum(esum[idx_w], 15.0))
        ev_w = np.ones(len(idx_w), dtype=np.float32)

    axis = r1 - r2
    anorm = np.linalg.norm(axis, axis=1, keepdims=True)
    ok = (anorm[:, 0] > 1.0) & (np.abs(cos_c) <= 0.995)
    if not np.any(ok):
        z0 = np.zeros((0, 3), dtype=np.float32)
        z1 = np.zeros(0, dtype=np.float32)
        return z0, z0, z1, z1

    return (
        r1[ok].astype(np.float32),
        (axis[ok] / anorm[ok]).astype(np.float32),
        cos_c[ok].astype(np.float32),
        ev_w[ok].astype(np.float32),
    )


@torch.no_grad()
def run_joint_listmode_mlem(
    y_pin: np.ndarray,
    r1: np.ndarray,
    axis_u: np.ndarray,
    cos_c: np.ndarray,
    ev_w: np.ndarray,
    k_pin: np.ndarray,
    vox_flat: torch.Tensor,
    n_iters: int = 30,
    w_comp: float = 0.50,
    sigma_cos: float = 0.072,
    on_the_fly: bool = True,
) -> np.ndarray:
    """
    联合列表模式极大似然期望最大化 (Joint List-Mode MLEM, LM-MLEM)：
    - on_the_fly=True: 模拟真实三维成像内存受限场景下的标准逐轮在线圆锥系统响应计算（不预存 N_events x N_voxels 巨型矩阵），用于公平实测耗时与测试集评估；
    - on_the_fly=False: 仅在训练数据集批量生成阶段缓存2D切片圆锥核以加速数据准备，其数学迭代结果与 on_the_fly=True 完全一致。
    """
    g = y_pin.shape[0]
    yp = np.maximum(y_pin.astype(np.float32), 0.0)
    kp_T = k_pin[::-1, ::-1]
    x = np.full((g, g), 0.25, dtype=np.float32)
    bp = float(0.035 * np.mean(yp) + 1e-4)

    n_ev = len(cos_c)
    inv_2s2 = 1.0 / (2.0 * sigma_cos * sigma_cos)

    if n_ev == 0:
        for _ in range(n_iters):
            fp = np.maximum(fftconvolve(x, k_pin, mode="same"), 0.0) + bp
            rp = fftconvolve(yp / fp, kp_T, mode="same")
            x = x * np.maximum(rp, 0.0)
        mx = float(x.max())
        return np.clip(x / mx, 0.0, 1.0) if mx > 1e-8 else x

    r1_t = torch.from_numpy(r1)
    ax_t = torch.from_numpy(axis_u)
    cs_t = torch.from_numpy(cos_c).unsqueeze(1)
    ew_t = torch.from_numpy(ev_w)

    if not on_the_fly:
        dv = vox_flat.unsqueeze(0) - r1_t.unsqueeze(1)
        inv_d = torch.rsqrt(torch.sum(dv * dv, dim=-1) + 1e-6)
        cos_geo = torch.bmm(dv, ax_t.unsqueeze(-1)).squeeze(-1) * inv_d
        diff = cos_geo - cs_t
        t_mat = torch.exp(-(diff * diff) * inv_2s2) * ew_t.unsqueeze(1)  # (N_ev, M)
        sens_c = torch.clamp(t_mat.sum(dim=0).reshape(g, g), min=1e-4).numpy()
        bc = float(0.06 * float(t_mat.mean().item()) * (g * g) * 0.25 + 1e-4)

        for _ in range(n_iters):
            fp = np.maximum(fftconvolve(x, k_pin, mode="same"), 0.0) + bp
            rp = fftconvolve(yp / fp, kp_T, mode="same")
            x_flat = torch.from_numpy(x.reshape(-1))
            fc = torch.mv(t_mat, x_flat) + bc
            rc = torch.mv(t_mat.t(), 1.0 / fc).reshape(g, g).numpy() / sens_c
            x = x * np.maximum(rp + w_comp * rc, 0.0) / (1.0 + w_comp)
    else:
        # Matrix-free on-the-fly List-Mode MLEM (chunked over events per iteration, zero giant matrix allocation)
        chunk = 320
        sens_acc = torch.zeros(g * g, dtype=torch.float32)
        for s in range(0, n_ev, chunk):
            e = min(s + chunk, n_ev)
            dv = vox_flat.unsqueeze(0) - r1_t[s:e].unsqueeze(1)
            inv_d = torch.rsqrt(torch.sum(dv * dv, dim=-1) + 1e-6)
            cos_geo = torch.bmm(dv, ax_t[s:e].unsqueeze(-1)).squeeze(-1) * inv_d
            diff = cos_geo - cs_t[s:e]
            ker = torch.exp(-(diff * diff) * inv_2s2) * ew_t[s:e].unsqueeze(1)
            sens_acc += ker.sum(dim=0)
        sens_c = torch.clamp(sens_acc.reshape(g, g), min=1e-4).numpy()
        bc = float(0.06 * float(sens_acc.mean().item()) / max(n_ev, 1) * (g * g) * 0.25 + 1e-4)

        for _ in range(n_iters):
            fp = np.maximum(fftconvolve(x, k_pin, mode="same"), 0.0) + bp
            rp = fftconvolve(yp / fp, kp_T, mode="same")
            x_flat = torch.from_numpy(x.reshape(-1))
            rc_acc = torch.zeros(g * g, dtype=torch.float32)
            for s in range(0, n_ev, chunk):
                e = min(s + chunk, n_ev)
                dv = vox_flat.unsqueeze(0) - r1_t[s:e].unsqueeze(1)
                inv_d = torch.rsqrt(torch.sum(dv * dv, dim=-1) + 1e-6)
                cos_geo = torch.bmm(dv, ax_t[s:e].unsqueeze(-1)).squeeze(-1) * inv_d
                diff = cos_geo - cs_t[s:e]
                ker = torch.exp(-(diff * diff) * inv_2s2) * ew_t[s:e].unsqueeze(1)
                fc = torch.mv(ker, x_flat) + bc
                rc_acc += torch.mv(ker.t(), 1.0 / fc)
            rc = rc_acc.reshape(g, g).numpy() / sens_c
            x = x * np.maximum(rp + w_comp * rc, 0.0) / (1.0 + w_comp)

    mx = float(np.max(x))
    if mx > 1e-8:
        x = x / mx
    return np.clip(x, 0.0, 1.0)


class JointSynergyReconNet(nn.Module):
    """融合 5 轮快速列表模式统计迭代 (5-iter LM-MLEM) 物理初值与双通道门控网络的协同重建模型。"""
    def __init__(self, base_ch: int = 32):
        super().__init__()
        self.backbone = JointBNCTReconNet(base_ch=base_ch)
        self.backbone.pin_e1[0] = nn.Conv2d(4, base_ch, kernel_size=3, padding=1, bias=False)
        self.res_alpha = nn.Parameter(torch.tensor(0.35))

    def forward(self, x_pin: torch.Tensor, x_comp: torch.Tensor, x_mlem5: torch.Tensor):
        pin_aug = torch.cat([x_pin, x_mlem5], dim=1)
        net_out, modal_w = self.backbone(pin_aug, x_comp)
        alpha = torch.sigmoid(self.res_alpha)
        pred = torch.clamp((1.0 - 0.22 * alpha) * net_out + 0.22 * alpha * x_mlem5, 0.0, 1.0)
        return pred, modal_w


def screen_and_project(ev_net, dig, geom, k_pin, vox_flat, need_mlem5=False, on_the_fly=False):
    feats = extract_18d_event_features(dig, geom)
    if len(feats) == 0:
        z3 = np.zeros((3, geom.img_grid, geom.img_grid), dtype=np.float32)
        z1 = np.zeros((1, geom.img_grid, geom.img_grid), dtype=np.float32)
        return z3, z3, z1
    with torch.no_grad():
        logits, dcos = ev_net(torch.from_numpy(feats))
        probs = torch.softmax(logits, dim=-1).numpy()
        dc_np = dcos.view(-1).numpy()
    xp = project_pinhole_channels(dig, geom, probs[:, 0])
    xc = project_compton_channels(dig, geom, probs[:, 1], probs[:, 2], dc_np, max_cones=3600)
    if need_mlem5:
        r1, ax_u, cc, ew = extract_compton_listmode_events(dig, probs[:, 1], probs[:, 2], dc_np, max_events=2400)
        mlem5 = run_joint_listmode_mlem(xp[2], r1, ax_u, cc, ew, k_pin, vox_flat, n_iters=5, on_the_fly=on_the_fly)[None, :, :]
    else:
        mlem5 = np.zeros((1, geom.img_grid, geom.img_grid), dtype=np.float32)
    return xp, xc, mlem5


def generate_recon_dataset(scene_ids, geom, dcfg, ev_net, k_pin, vox_flat, n_sig_range=(75000, 115000)):
    gts, x_sp, x_sc, x_jp, x_jc, x_m5 = [], [], [], [], [], []
    for i, sid in enumerate(scene_ids):
        rng = np.random.default_rng(sid)
        sh = SHAPES[i % len(SHAPES)]
        gt, _ = generate_bnct_boron_distribution(sh, rng)
        n_sig = int(rng.integers(n_sig_range[0], n_sig_range[1] + 1))
        bgr = float(rng.uniform(0.50, 1.05))

        raw_p = SIM_UNBIASED(gt, geom, "single_pinhole", n_sig, bgr, rng)
        dig_p = digitize_detector_events(raw_p, geom, dcfg, rng)
        xp_only, _, _ = screen_and_project(ev_net, dig_p, geom, k_pin, vox_flat, need_mlem5=False)

        raw_c = SIM_UNBIASED(gt, geom, "single_compton", n_sig, bgr, rng)
        dig_c = digitize_detector_events(raw_c, geom, dcfg, rng)
        _, xc_only, _ = screen_and_project(ev_net, dig_c, geom, k_pin, vox_flat, need_mlem5=False)

        raw_j = SIM_UNBIASED(gt, geom, "joint_pinhole_compton", n_sig, bgr, rng)
        dig_j = digitize_detector_events(raw_j, geom, dcfg, rng)
        xp_j, xc_j, m5_j = screen_and_project(ev_net, dig_j, geom, k_pin, vox_flat, need_mlem5=True, on_the_fly=False)

        gts.append(gt[None, :, :].astype(np.float32))
        x_sp.append(xp_only)
        x_sc.append(xc_only)
        x_jp.append(xp_j)
        x_jc.append(xc_j)
        x_m5.append(m5_j)

    return {
        "gt": np.stack(gts),
        "x_sp": np.stack(x_sp),
        "x_sc": np.stack(x_sc),
        "x_jp": np.stack(x_jp),
        "x_jc": np.stack(x_jc),
        "x_m5": np.stack(x_m5),
    }


def augment_rot4(tensors, k):
    if k == 0:
        return tensors
    return [torch.rot90(t, k=k, dims=(-2, -1)) for t in tensors]


def train_model_generic(model, train_tensors, val_tensors, epochs=32, lr=2.2e-3, mode="single"):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    ds = TensorDataset(*[torch.from_numpy(a) for a in train_tensors])
    dl = DataLoader(ds, batch_size=24, shuffle=True)

    vt = [torch.from_numpy(a) for a in val_tensors]
    best_psnr = -1e9
    best_sd = None
    rng_aug = np.random.default_rng(777)

    for ep in range(epochs):
        model.train()
        for batch in dl:
            k_rot = int(rng_aug.integers(0, 4))
            batch = augment_rot4(batch, k_rot)
            opt.zero_grad()
            if mode == "single":
                pred = model(batch[0])
                gt = batch[1]
            elif mode == "joint_direct":
                pred, _ = model(batch[0], batch[1])
                gt = batch[2]
            else:
                pred, _ = model(batch[0], batch[1], batch[2])
                gt = batch[3]
            loss = weighted_recon_loss(pred, gt)
            loss.backward()
            opt.step()
        sched.step()

        if (ep + 1) % 4 == 0 or ep == epochs - 1:
            model.eval()
            with torch.no_grad():
                if mode == "single":
                    vp = model(vt[0]).numpy()[:, 0]
                    vg = vt[1].numpy()[:, 0]
                elif mode == "joint_direct":
                    vp = model(vt[0], vt[1])[0].numpy()[:, 0]
                    vg = vt[2].numpy()[:, 0]
                else:
                    vp = model(vt[0], vt[1], vt[2])[0].numpy()[:, 0]
                    vg = vt[3].numpy()[:, 0]
            ps = float(np.mean([compute_psnr(vp[i], vg[i]) for i in range(len(vg))]))
            if ps > best_psnr:
                best_psnr = ps
                best_sd = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_sd)
    model.eval()
    return model, best_psnr


def main():
    torch.manual_seed(20261203)
    geom = BNCTSystemGeometry(n_pix=40, pix_pitch_mm=1.0)
    dcfg = DetectorDigitizerConfig()
    k_pin, vox_flat = build_pinhole_psf_and_vox(geom)

    ev_net = BNCTEventNet(in_dim=18, hidden_dim=128)
    ev_ckpt = os.path.join(OUT_DIR, "scene_isolated_event_net.pt")
    ev_net.load_state_dict(torch.load(ev_ckpt, map_location="cpu", weights_only=True))
    ev_net.eval()

    train_sids = list(range(10000, 10210))  # 210 unseen fair-flux training scenes
    val_sids = list(range(20000, 20035))    # 35 unseen validation scenes
    test_sids = list(range(30000, 30045))   # 45 unseen test scenes

    print("Generating fair-flux scene-isolated datasets for Scheme C (with true List-Mode MLEM)...", flush=True)
    t0 = time.perf_counter()
    tr = generate_recon_dataset(train_sids, geom, dcfg, ev_net, k_pin, vox_flat)
    va = generate_recon_dataset(val_sids, geom, dcfg, ev_net, k_pin, vox_flat)
    print(f"Dataset generation done in {time.perf_counter() - t0:.1f}s. Training 4 models...", flush=True)

    pin_net, _ = train_model_generic(SinglePinholeNet(), [tr["x_sp"], tr["gt"]], [va["x_sp"], va["gt"]], epochs=32, mode="single")
    comp_net, _ = train_model_generic(SingleComptonNet(), [tr["x_sc"], tr["gt"]], [va["x_sc"], va["gt"]], epochs=32, mode="single")
    j_dir_net, _ = train_model_generic(JointBNCTReconNet(), [tr["x_jp"], tr["x_jc"], tr["gt"]], [va["x_jp"], va["x_jc"], va["gt"]], epochs=34, mode="joint_direct")
    j_syn_net, _ = train_model_generic(JointSynergyReconNet(), [tr["x_jp"], tr["x_jc"], tr["x_m5"], tr["gt"]], [va["x_jp"], va["x_jc"], va["x_m5"], va["gt"]], epochs=34, mode="joint_synergy")

    torch.save(j_syn_net.state_dict(), os.path.join(OUT_DIR, "joint_synergy_net.pt"))

    # Fixed 45 unseen test ground-truth boron distributions (paired across all 4 flux levels!)
    fixed_test_gts = []
    for i, sid in enumerate(test_sids):
        rng_gt = np.random.default_rng(sid)
        gt, _ = generate_bnct_boron_distribution(SHAPES[i % len(SHAPES)], rng_gt)
        fixed_test_gts.append(gt)

    flux_levels = [35000, 65000, 95000, 130000]
    flux_rmse = {k: [] for k in ["pinhole_net", "compton_net", "mlem25", "joint_direct", "joint_synergy"]}
    flux_rmse_se = {k: [] for k in flux_rmse}

    std_metrics = {}
    timing_ms = {k: [] for k in ["mlem25", "pinhole_net", "compton_net", "joint_direct", "joint_synergy"]}

    print("Evaluating across 4 paired photon count levels & measuring real matrix-free LM-MLEM CPU latency...", flush=True)
    for f_idx, n_fl in enumerate(flux_levels):
        errs = {k: [] for k in flux_rmse}
        psnrs = {k: [] for k in flux_rmse}
        ssims = {k: [] for k in flux_rmse}
        measure_time = (n_fl == 95000)

        for i, sid in enumerate(test_sids):
            gt = fixed_test_gts[i]
            rng_sim = np.random.default_rng(sid * 100 + f_idx)
            bgr = 0.78

            raw_p = SIM_UNBIASED(gt, geom, "single_pinhole", n_fl, bgr, rng_sim)
            dig_p = digitize_detector_events(raw_p, geom, dcfg, rng_sim)

            raw_c = SIM_UNBIASED(gt, geom, "single_compton", n_fl, bgr, rng_sim)
            dig_c = digitize_detector_events(raw_c, geom, dcfg, rng_sim)

            raw_j = SIM_UNBIASED(gt, geom, "joint_pinhole_compton", n_fl, bgr, rng_sim)
            dig_j = digitize_detector_events(raw_j, geom, dcfg, rng_sim)

            # (1) Pinhole Net
            ts = time.perf_counter()
            f_p = extract_18d_event_features(dig_p, geom)
            with torch.no_grad():
                wp = torch.softmax(ev_net(torch.from_numpy(f_p))[0], dim=-1).numpy()[:, 0] if len(f_p) else np.zeros(0, dtype=np.float32)
                xp = project_pinhole_channels(dig_p, geom, wp)
                im_pin = pin_net(torch.from_numpy(xp[None])).numpy()[0, 0]
            if measure_time:
                timing_ms["pinhole_net"].append((time.perf_counter() - ts) * 1000.0)

            # (2) Compton Net
            ts = time.perf_counter()
            f_c = extract_18d_event_features(dig_c, geom)
            with torch.no_grad():
                if len(f_c):
                    lgc, dcc = ev_net(torch.from_numpy(f_c))
                    prc = torch.softmax(lgc, dim=-1).numpy()
                    dc_c = dcc.view(-1).numpy()
                else:
                    prc = np.zeros((0, 5), dtype=np.float32)
                    dc_c = np.zeros(0, dtype=np.float32)
                xc = project_compton_channels(dig_c, geom, prc[:, 1] if len(f_c) else dc_c, prc[:, 2] if len(f_c) else dc_c, dc_c, max_cones=3600)
                im_comp = comp_net(torch.from_numpy(xc[None])).numpy()[0, 0]
            if measure_time:
                timing_ms["compton_net"].append((time.perf_counter() - ts) * 1000.0)

            # (3) Joint Direct Net
            ts = time.perf_counter()
            f_j = extract_18d_event_features(dig_j, geom)
            with torch.no_grad():
                lgj, dcj = ev_net(torch.from_numpy(f_j))
                prj = torch.softmax(lgj, dim=-1).numpy()
                dc_j = dcj.view(-1).numpy()
                xp_j = project_pinhole_channels(dig_j, geom, prj[:, 0])
                xc_j = project_compton_channels(dig_j, geom, prj[:, 1], prj[:, 2], dc_j, max_cones=3600)
                im_jdir = j_dir_net(torch.from_numpy(xp_j[None]), torch.from_numpy(xc_j[None]))[0].numpy()[0, 0]
            if measure_time:
                timing_ms["joint_direct"].append((time.perf_counter() - ts) * 1000.0)

            # (4) Joint Synergy Net (5-iter matrix-free List-Mode MLEM + dual-branch network)
            ts = time.perf_counter()
            f_j2 = extract_18d_event_features(dig_j, geom)
            with torch.no_grad():
                lgj2, dcj2 = ev_net(torch.from_numpy(f_j2))
                prj2 = torch.softmax(lgj2, dim=-1).numpy()
                dc_j2 = dcj2.view(-1).numpy()
                xp_j2 = project_pinhole_channels(dig_j, geom, prj2[:, 0])
                xc_j2 = project_compton_channels(dig_j, geom, prj2[:, 1], prj2[:, 2], dc_j2, max_cones=3600)
                r1_s, ax_s, cc_s, ew_s = extract_compton_listmode_events(dig_j, prj2[:, 1], prj2[:, 2], dc_j2, max_events=2400)
                m5 = run_joint_listmode_mlem(
                    xp_j2[2], r1_s, ax_s, cc_s, ew_s, k_pin, vox_flat, n_iters=5, on_the_fly=measure_time
                )[None, None, :, :]
                im_jsyn = j_syn_net(torch.from_numpy(xp_j2[None]), torch.from_numpy(xc_j2[None]), torch.from_numpy(m5))[0].numpy()[0, 0]
            if measure_time:
                timing_ms["joint_synergy"].append((time.perf_counter() - ts) * 1000.0)

            # (5) Classical Energy-Window 30-iteration Matrix-Free List-Mode MLEM (30轮 LM-MLEM)
            ts = time.perf_counter()
            xp_jm = project_pinhole_channels(dig_j, geom, None)
            r1_m, ax_m, cc_m, ew_m = extract_compton_listmode_events(dig_j, None, None, None, max_events=2400)
            im_mlem30 = run_joint_listmode_mlem(
                xp_jm[1], r1_m, ax_m, cc_m, ew_m, k_pin, vox_flat, n_iters=30, on_the_fly=measure_time
            )
            if measure_time:
                timing_ms["mlem25"].append((time.perf_counter() - ts) * 1000.0)

            preds = {
                "pinhole_net": im_pin,
                "compton_net": im_comp,
                "mlem25": im_mlem30,
                "joint_direct": im_jdir,
                "joint_synergy": im_jsyn,
            }
            for k, im in preds.items():
                errs[k].append(compute_rmse(im, gt))
                psnrs[k].append(compute_psnr(im, gt))
                ssims[k].append(compute_ssim(im, gt))

        for k in flux_rmse:
            arr = np.array(errs[k])
            flux_rmse[k].append(float(arr.mean()))
            flux_rmse_se[k].append(float(arr.std(ddof=1) / np.sqrt(len(arr))))

        if measure_time:
            for k in flux_rmse:
                std_metrics[k] = {
                    "psnr_db": round(float(np.mean(psnrs[k])), 2),
                    "ssim": round(float(np.mean(ssims[k])), 4),
                    "rmse": round(float(np.mean(errs[k])), 4),
                    "mean_cpu_ms": round(float(np.mean(timing_ms[k])), 2),
                    "median_cpu_ms": round(float(np.median(timing_ms[k])), 2),
                }
        print(f"Finished flux={n_fl}: RMSEs=" + str({k: round(flux_rmse[k][-1], 4) for k in flux_rmse}), flush=True)

    metrics_c = {
        "train_scenes": len(train_sids),
        "val_scenes": len(val_sids),
        "unseen_test_scenes": len(test_sids),
        "flux_levels": flux_levels,
        "flux_rmse": {k: [round(v, 4) for v in vals] for k, vals in flux_rmse.items()},
        "flux_rmse_se": {k: [round(v, 4) for v in vals] for k, vals in flux_rmse_se.items()},
        "standard_flux_95k_summary": std_metrics,
    }
    with open(os.path.join(OUT_DIR, "scheme_c_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics_c, f, ensure_ascii=False, indent=2)
    print("Scheme C LM-MLEM metrics:", json.dumps(metrics_c, ensure_ascii=False, indent=2), flush=True)

    # =====================================================================
    # Plot Fig 7: 3 Representative Shapes x 5 Columns under Fair Uniform Flux
    # =====================================================================
    rep_cases = [
        ("single_hotspot", {"cx": -22.0, "cy": 18.0, "sigma": 6.8}, "单热点源"),
        ("dual_hotspots", {"cx1": -20.0, "cy1": 0.0, "sep": 40.0, "ang": 0.0, "ratio": 0.92, "sigma": 6.0}, "近距双源"),
        ("necrotic_ring", {"cx": 4.0, "cy": -4.0, "radius": 28.0, "ring_w": 6.2}, "环形扩展源"),
    ]
    fig7, axes7 = plt.subplots(3, 5, figsize=(12.4, 7.2), dpi=450)
    ext = [-100, 100, -100, 100]
    col_titles = [
        "设定源空间分布",
        "小孔准直解析成像",
        "康普顿散射解析成像",
        "列表模式统计迭代\n(30轮 LM-MLEM)",
        "5轮快速迭代+双通道\n网络协同重建",
    ]

    dual_line_profiles = {}
    rng_vis = np.random.default_rng(202701)
    for r_i, (sh, fp, r_label) in enumerate(rep_cases):
        gt, _ = generate_bnct_boron_distribution(sh, rng_vis, fixed_params=fp)
        n_fl, bgr = 95000, 0.78
        dig_p = digitize_detector_events(SIM_UNBIASED(gt, geom, "single_pinhole", n_fl, bgr, rng_vis), geom, dcfg, rng_vis)
        dig_c = digitize_detector_events(SIM_UNBIASED(gt, geom, "single_compton", n_fl, bgr, rng_vis), geom, dcfg, rng_vis)
        dig_j = digitize_detector_events(SIM_UNBIASED(gt, geom, "joint_pinhole_compton", n_fl, bgr, rng_vis), geom, dcfg, rng_vis)

        xp_p, _, _ = screen_and_project(ev_net, dig_p, geom, k_pin, vox_flat, need_mlem5=False)
        _, xc_c, _ = screen_and_project(ev_net, dig_c, geom, k_pin, vox_flat, need_mlem5=False)
        xp_j, xc_j, m5_j = screen_and_project(ev_net, dig_j, geom, k_pin, vox_flat, need_mlem5=True, on_the_fly=False)

        with torch.no_grad():
            im_pin = pin_net(torch.from_numpy(xp_p[None])).numpy()[0, 0]
            im_comp = comp_net(torch.from_numpy(xc_c[None])).numpy()[0, 0]
            im_jdir = j_dir_net(torch.from_numpy(xp_j[None]), torch.from_numpy(xc_j[None]))[0].numpy()[0, 0]
            im_jsyn = j_syn_net(torch.from_numpy(xp_j[None]), torch.from_numpy(xc_j[None]), torch.from_numpy(m5_j[None]))[0].numpy()[0, 0]

        xp_jm = project_pinhole_channels(dig_j, geom, None)
        r1_m, ax_m, cc_m, ew_m = extract_compton_listmode_events(dig_j, None, None, None, max_events=2400)
        im_mlem = run_joint_listmode_mlem(xp_jm[1], r1_m, ax_m, cc_m, ew_m, k_pin, vox_flat, n_iters=30, on_the_fly=False)

        if sh == "dual_hotspots":
            mid_y = geom.img_grid // 2
            dual_line_profiles = {
                "x_mm": np.linspace(-geom.fov_half_mm, geom.fov_half_mm, geom.img_grid),
                "gt": gt[mid_y, :],
                "compton": im_comp[mid_y, :],
                "mlem30": im_mlem[mid_y, :],
                "joint_direct": im_jdir[mid_y, :],
                "joint_synergy": im_jsyn[mid_y, :],
            }

        row_imgs = [gt, im_pin, im_comp, im_mlem, im_jsyn]
        for c_i, im in enumerate(row_imgs):
            ax = axes7[r_i, c_i]
            im_show = ax.imshow(im, origin="lower", extent=ext, cmap="inferno", vmin=0.0, vmax=1.0)
            if r_i == 0:
                ax.set_title(col_titles[c_i], fontsize=9.8, fontweight="bold",
                             color="#991B1B" if c_i == 4 else "#111827", pad=7)
            if c_i == 0:
                ax.set_ylabel(f"{r_label}\nY (mm)", fontsize=9.2, fontweight="bold")
            else:
                ax.set_yticklabels([])
            if r_i == 2:
                ax.set_xlabel("X (mm)", fontsize=9.0)
            else:
                ax.set_xticklabels([])
            ax.tick_params(labelsize=8.2)

    plt.tight_layout(rect=[0.0, 0.0, 0.94, 1.0])
    cax = fig7.add_axes([0.952, 0.14, 0.014, 0.72])
    cb = fig7.colorbar(im_show, cax=cax)
    cb.set_label("归一化源分布强度", fontsize=9.5)
    cb.ax.tick_params(labelsize=8.5)
    p7 = os.path.join(OUT_DIR, "fig7_fair_flux_multi_route.png")
    plt.savefig(p7, dpi=450, bbox_inches="tight")
    plt.close(fig7)

    # Save plotting arrays so Fig 8 label positions can be tweaked instantly if ever needed
    np.savez(os.path.join(OUT_DIR, "fig8_plot_cache.npz"), **dual_line_profiles)

    # =====================================================================
    # Plot Fig 8: Scheme C Quantitative Comparison (1D Profile + Multi-Flux RMSE + Real Latency vs PSNR)
    # =====================================================================
    fig8, axes8 = plt.subplots(1, 3, figsize=(12.6, 4.1), dpi=450)

    # Panel (a): 1D Line Profile across Dual Hotspots (Y = 0)
    ax = axes8[0]
    xm = dual_line_profiles["x_mm"]
    ax.plot(xm, dual_line_profiles["gt"], color="#0F172A", ls=":", lw=2.1, label="设定双源真值剖面")
    ax.plot(xm, dual_line_profiles["compton"], color="#7C3AED", ls="-.", lw=1.7, label="康普顿散射解析成像")
    ax.plot(xm, dual_line_profiles["mlem30"], color="#D97706", ls="--", lw=1.8, label="列表模式迭代 (30轮LM-MLEM)")
    ax.plot(xm, dual_line_profiles["joint_direct"], color="#2563EB", lw=1.9, label="纯双通道网络直接解析")
    ax.plot(xm, dual_line_profiles["joint_synergy"], color="#DC2626", lw=2.3, label="5轮快速迭代+网络协同")
    ax.set_xlabel("源平面横向坐标 X (mm, 过双源中心线)", fontsize=9.6)
    ax.set_ylabel("归一化强度剖面", fontsize=9.8)
    ax.set_ylim(-0.04, 1.22)
    ax.set_title("(a) 近距双源一维中心剖面分辨率对比", fontsize=10.8, fontweight="bold")
    ax.tick_params(labelsize=8.8)
    ax.legend(fontsize=7.1, loc="upper right")
    ax.grid(True, alpha=0.24)

    # Panel (b): RMSE vs Emitted Photon Count Level across 45 paired unseen scenes
    ax = axes8[1]
    fl_k = np.array(flux_levels) / 1e4
    styles = [
        ("compton_net", "康普顿散射解析成像", "#7C3AED", "^-."),
        ("pinhole_net", "小孔准直解析成像", "#059669", "s--"),
        ("mlem25", "列表模式迭代 (30轮LM-MLEM)", "#D97706", "d--"),
        ("joint_direct", "纯双通道网络直接解析", "#2563EB", "o-"),
        ("joint_synergy", "5轮快速迭代+网络协同", "#DC2626", "*-"),
    ]
    for key, lbl, col, fmt in styles:
        y_m = np.array(flux_rmse[key])
        y_se = np.array(flux_rmse_se[key])
        ms = 7.5 if "*" in fmt else 5.2
        ax.plot(fl_k, y_m, fmt, color=col, lw=2.0, markersize=ms, label=lbl)
        ax.fill_between(fl_k, y_m - y_se, y_m + y_se, color=col, alpha=0.12)

    ax.set_xlabel("朝向探测区名义目标光子数 ($\\times 10^4$)", fontsize=9.6)
    ax.set_ylabel("未见测试场景平均 RMSE (越低越好)", fontsize=9.6)
    ax.set_title("(b) 不同光子计数水平下配对重建误差对比", fontsize=10.8, fontweight="bold")
    ax.tick_params(labelsize=8.8)
    ax.legend(fontsize=7.1, loc="upper right")
    ax.grid(True, alpha=0.24)

    # Panel (c): Real CPU Full-Chain Latency (ms, log scale) vs Reconstruction PSNR (dB)
    from matplotlib.ticker import ScalarFormatter
    ax = axes8[2]
    ax.set_xscale("log")
    pts = [
        ("pinhole_net", "小孔准直解析网", "#059669", "s", (8, 5)),
        ("joint_direct", "纯双通道网络直接解析", "#2563EB", "o", (-36, -23)),
        ("compton_net", "康普顿散射解析网", "#7C3AED", "^", (-56, 16)),
        ("joint_synergy", "5轮快速迭代+网络协同", "#DC2626", "*", (-54, -25)),
        ("mlem25", "30轮列表模式LM-MLEM", "#D97706", "D", (-72, 10)),
    ]
    for key, lbl, col, mk, offset in pts:
        t_val = std_metrics[key]["mean_cpu_ms"]
        p_val = std_metrics[key]["psnr_db"]
        sz = 150 if mk == "*" else 82
        ax.scatter([t_val], [p_val], color=col, marker=mk, s=sz, zorder=5, edgecolors="#0F172A", linewidths=0.8)
        ax.annotate(f"{lbl}\n({t_val:.0f} ms, {p_val:.2f} dB)",
                    xy=(t_val, p_val), xytext=offset, textcoords="offset points",
                    fontsize=7.6, fontweight="bold", color=col)

    ax.set_xlim(26, 4800)
    ax.set_ylim(20.4, 29.0)
    ax.set_xticks([50, 100, 200, 500, 1000, 3000])
    ax.get_xaxis().set_major_formatter(ScalarFormatter())
    ax.set_xlabel("本机CPU全链路单帧实测耗时 (ms, 对数坐标)", fontsize=9.5)
    ax.set_ylabel("45个未见测试场景平均 PSNR (dB)", fontsize=9.6)
    ax.set_title("(c) 实测全流程耗时—重建精度权衡", fontsize=10.8, fontweight="bold")
    ax.tick_params(labelsize=8.8)
    ax.grid(True, which="both", alpha=0.22)

    plt.tight_layout()
    p8 = os.path.join(OUT_DIR, "fig8_iterative_neural_synergy.png")
    plt.savefig(p8, dpi=450, bbox_inches="tight")
    plt.close(fig8)
    print("Saved LM-MLEM Fig 7 & Fig 8:", p7, p8, flush=True)


if __name__ == "__main__":
    main()
