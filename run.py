from pathlib import Path
import argparse, json, sys, os, runpy, datetime, shutil

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
sys.path[:0] = [str(ROOT), str(ROOT / "demo")]
sys.dont_write_bytecode = True
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
for k in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"]:
    os.environ[k] = "4"

parser = argparse.ArgumentParser(description="智能伽马成像前期简化数值原型启动与自检工具")
parser.add_argument("--action", choices=["check", "train", "evaluate", "figures", "app"], default="check")
args = parser.parse_args()

import numpy as np
import torch

torch.set_num_threads(4)
torch.set_num_interop_threads(1)


def load(klass, name):
    model = klass().eval()
    model.load_state_dict(
        torch.load(ROOT / "demo" / "checkpoints" / name, map_location="cpu", weights_only=True),
        strict=True,
    )
    return model


def check():
    import scipy, matplotlib, sklearn, yaml, streamlit
    from inverse_pkg import BNCTEventNet, SinglePinholeNet, SingleComptonNet, JointBNCTReconNet
    from forward_pkg import (
        BNCTSystemGeometry,
        DetectorDigitizerConfig,
        generate_bnct_boron_distribution,
        simulate_bnct_forward_transport,
        digitize_detector_events,
        extract_18d_event_features,
        project_pinhole_channels,
        project_compton_channels,
    )

    rng = np.random.default_rng(20261203)
    with torch.inference_mode():
        models = [
            load(BNCTEventNet, "bnct_event_net.pt"),
            load(SinglePinholeNet, "single_pinhole_net.pt"),
            load(SingleComptonNet, "single_compton_net.pt"),
            load(JointBNCTReconNet, "joint_bnct_net.pt"),
        ]
        geom = BNCTSystemGeometry(n_pix=40, pix_pitch_mm=1.0)
        gt, _ = generate_bnct_boron_distribution("single_hotspot", rng)
        raw = simulate_bnct_forward_transport(gt, geom, "joint_pinhole_compton", 5000, 0.65, rng)
        dig = digitize_detector_events(raw, geom, DetectorDigitizerConfig(), rng)
        features = extract_18d_event_features(dig, geom)
        assert len(features) > 0
        logits, dc = models[0](torch.from_numpy(features))
        prob = torch.softmax(logits, dim=-1).numpy()
        xp = project_pinhole_channels(dig, geom, prob[:, 0])
        xc = project_compton_channels(dig, geom, prob[:, 1], prob[:, 2], dc.numpy())
        pin = models[1](torch.from_numpy(xp[None]))
        comp = models[2](torch.from_numpy(xc[None]))
        joint, _ = models[3](torch.from_numpy(xp[None]), torch.from_numpy(xc[None]))
        for t in [logits, dc, pin, comp, joint]:
            assert torch.isfinite(t).all()

    benchmark = ROOT / "demo" / "data" / "bnct_benchmark_test.npz"
    with np.load(benchmark, allow_pickle=False) as arrays:
        for key in arrays.files:
            assert arrays[key].size > 0 and np.isfinite(arrays[key]).all()

    report = {
        "status": "passed",
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "models_loaded": 4,
        "geometry_1mm_supported": True,
        "events_tested": int(len(features)),
        "output_shape": list(joint.shape),
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))


def backup_outputs():
    dest = ROOT / "运行备份" / datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    for name in ["checkpoints", "data", "results"]:
        src = ROOT / "demo" / name
        if src.exists():
            shutil.copytree(src, dest / name)
    print("Backup saved to:", dest, flush=True)


if args.action == "check":
    check()
elif args.action == "app":
    check()
    from streamlit.web import cli
    sys.argv = ["streamlit", "run", str(ROOT / "demo" / "app.py"), "--server.address", "127.0.0.1", "--browser.gatherUsageStats", "false"]
    cli.main()
else:
    check()
    backup_outputs()
    if args.action == "train":
        runpy.run_module("run_bnct_experiments", run_name="__main__")
    if args.action in ["train", "evaluate", "figures"]:
        runpy.run_module("generate_bnct_figures", run_name="__main__")
