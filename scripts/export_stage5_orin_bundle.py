import copy
import json
import sys
from pathlib import Path
from typing import Dict, Tuple
import numpy as np
import torch
from sklearn.metrics import accuracy_score
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from datasets.mcc5_dataset import MCC5Dataset, load_mcc5_task_arrays
from models.reprg_net import RepRGNet
from models.sota_baselines import build_sota_baseline

TASK_NAME = "T1_20to40"
SEED = 42
BUNDLE_DIR = ROOT / "deploy_orin"
ONNX_DIR = BUNDLE_DIR / "onnx"
CKPT_DIR = ROOT / "outputs" / "checkpoints"

EXPORT_MODELS = [
    "WDCNN_MM",
    "ResNet1D_MM",
    "MobileNet1D_MM",
    "SE_MMNet",
    "LateFusion_MM",
    "CrossAttn_MM",
    "RepRGNet_Unfused",
    "RepRGNet",
]


def stratified_subset(vib: np.ndarray, cur: np.ndarray, y: np.ndarray, total_n: int, seed: int = 2026):
    """按类别均衡抽样，保证校准集与真机精度验证集 24 类全覆盖。"""
    rng = np.random.default_rng(seed)
    classes = np.unique(y)
    per_cls = max(1, total_n // len(classes))
    idx_list = []
    for c in classes:
        c_idx = np.where(y == c)[0]
        take = min(per_cls, len(c_idx))
        idx_list.append(rng.choice(c_idx, size=take, replace=False))
    sel = np.concatenate(idx_list)
    rng.shuffle(sel)
    return vib[sel], cur[sel], y[sel]


def build_normalized_eval_arrays(task_data: Dict) -> Dict[str, np.ndarray]:
    """用 MCC5Dataset 管线生成已标准化、与第 4 阶段完全同分布的校准集和真机验证集。"""
    stats = task_data["stats"]

    # 1. 校准集：从源域训练集分层抽取 512 个干净样本（24 类均衡）
    tr_v, tr_c, tr_y, _ = task_data["train"]
    cal_v_raw, cal_c_raw, cal_y = stratified_subset(tr_v, tr_c, tr_y, total_n=512, seed=42)
    cal_ds = MCC5Dataset(cal_v_raw, cal_c_raw, cal_y, np.zeros_like(cal_y), stats=stats)
    cal_v = np.stack([cal_ds[i][0].numpy() for i in range(len(cal_ds))], axis=0).astype(np.float32)
    cal_c = np.stack([cal_ds[i][1].numpy() for i in range(len(cal_ds))], axis=0).astype(np.float32)

    # 2. 真机验证集 A (Clean)：从目标域测试集分层抽取 1920 个样本（每类 80 个）
    te_v, te_c, te_y, _ = task_data["test"]
    ev_v_raw, ev_c_raw, ev_y = stratified_subset(te_v, te_c, te_y, total_n=1920, seed=2026)
    clean_ds = MCC5Dataset(ev_v_raw, ev_c_raw, ev_y, np.zeros_like(ev_y), stats=stats, eval_seed=2026)
    clean_v = np.stack([clean_ds[i][0].numpy() for i in range(len(clean_ds))], axis=0).astype(np.float32)
    clean_c = np.stack([clean_ds[i][1].numpy() for i in range(len(clean_ds))], axis=0).astype(np.float32)

    # 3. 真机验证集 B (Vib_Dead)：同批样本振动置零，验证 TensorRT 量化后门控是否依然完好
    dead_ds = MCC5Dataset(ev_v_raw, ev_c_raw, ev_y, np.zeros_like(ev_y), stats=stats, drop_vib=True, eval_seed=2026)
    dead_v = np.stack([dead_ds[i][0].numpy() for i in range(len(dead_ds))], axis=0).astype(np.float32)
    dead_c = np.stack([dead_ds[i][1].numpy() for i in range(len(dead_ds))], axis=0).astype(np.float32)

    return {
        "calib_vib": cal_v,
        "calib_cur": cal_c,
        "eval_clean_vib": clean_v,
        "eval_clean_cur": clean_c,
        "eval_y": ev_y.astype(np.int64),
        "eval_dead_vib": dead_v,
        "eval_dead_cur": dead_c,
    }


@torch.no_grad()
def eval_numpy_subset(model: torch.nn.Module, vib: np.ndarray, cur: np.ndarray, y: np.ndarray, device: torch.device) -> float:
    model.eval()
    preds = []
    bs = 128
    for i in range(0, len(y), bs):
        vb = torch.from_numpy(vib[i : i + bs]).to(device)
        cb = torch.from_numpy(cur[i : i + bs]).to(device)
        preds.append(model(vb, cb).argmax(dim=1).cpu().numpy())
    return float(accuracy_score(y, np.concatenate(preds)) * 100.0)


def load_trained_model(export_name: str, num_classes: int, device: torch.device) -> Tuple[torch.nn.Module, float]:
    ckpt_model_name = "RepRGNet" if export_name.startswith("RepRGNet") else export_name
    ckpt_path = CKPT_DIR / f"stage4_{TASK_NAME}_{ckpt_model_name}_seed{SEED}.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"未找到权重文件: {ckpt_path}")

    if ckpt_model_name == "RepRGNet":
        model = RepRGNet(
            num_classes=num_classes,
            base_ch=24,
            feat_dim=128,
            vib_in_ch=3,
            cur_in_ch=3,
            use_instance_norm=True,
            use_rel_gate=True,
            use_proto_gate=True,
            gamma_ood=10.0,
            beta_ent=0.0,
            dropout=0.2,
        )
    else:
        model = build_sota_baseline(ckpt_model_name, num_classes=num_classes, vib_in_ch=3, cur_in_ch=3)

    model.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True))
    model.eval()
    if export_name == "RepRGNet":
        model.switch_to_deploy()

    params_k = sum(p.numel() for p in model.parameters()) / 1e3
    return model.to(device), params_k


def export_one_onnx(model: torch.nn.Module, out_path: Path, device: torch.device) -> float:
    """导出 opset 17 单文件 ONNX（禁用 MHA fastpath 确保 TensorRT 10.7 原生解析），并返回最大误差。"""
    model_cpu = copy.deepcopy(model).cpu().eval()
    dv = torch.randn(1, 3, 2048, dtype=torch.float32)
    dc = torch.randn(1, 3, 2048, dtype=torch.float32)

    old_mha = torch.backends.mha.get_fastpath_enabled()
    torch.backends.mha.set_fastpath_enabled(False)
    try:
        with torch.no_grad():
            pt_out = model_cpu(dv, dc).numpy()

        export_kwargs = dict(
            input_names=["vib", "cur"],
            output_names=["logits"],
            dynamic_axes={"vib": {0: "batch"}, "cur": {0: "batch"}, "logits": {0: "batch"}},
            opset_version=17,
            do_constant_folding=True,
        )
        # PyTorch 2.6+ 显式使用 legacy TorchScript 导出，避免外部 .onnx.data 分片与 TRT 算子兼容问题
        try:
            torch.onnx.export(model_cpu, (dv, dc), str(out_path), dynamo=False, **export_kwargs)
        except TypeError:
            torch.onnx.export(model_cpu, (dv, dc), str(out_path), **export_kwargs)
    finally:
        torch.backends.mha.set_fastpath_enabled(old_mha)

    # 若安装了 onnxruntime，立即做数值一致性校验
    max_err = -1.0
    try:
        import onnxruntime as ort
        sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
        ort_out = sess.run(None, {"vib": dv.numpy(), "cur": dc.numpy()})[0]
        max_err = float(np.max(np.abs(pt_out - ort_out)))
    except Exception:
        pass
    return max_err


def main():
    ONNX_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"[1/3] 加载 {TASK_NAME} 数据并生成均衡校准/验证数据包...")
    task_data = load_mcc5_task_arrays(TASK_NAME)
    arrays = build_normalized_eval_arrays(task_data)
    npz_path = BUNDLE_DIR / "calib_eval_T1.npz"
    np.savez(npz_path, **arrays)
    print(
        f"  已保存: {npz_path} ({npz_path.stat().st_size / (1024**2):.1f} MB) | "
        f"Calib={len(arrays['calib_vib'])}, EvalClean={len(arrays['eval_y'])}, EvalDead={len(arrays['eval_y'])}"
    )

    print("\n[2/3] 逐模型导出 ONNX (opset=17) 并记录 PyTorch FP32 基准精度...")
    ref_info = {}
    for name in EXPORT_MODELS:
        model, params_k = load_trained_model(name, num_classes=task_data["num_classes"], device=device)
        acc_clean = eval_numpy_subset(model, arrays["eval_clean_vib"], arrays["eval_clean_cur"], arrays["eval_y"], device)
        acc_dead = eval_numpy_subset(model, arrays["eval_dead_vib"], arrays["eval_dead_cur"], arrays["eval_y"], device)

        onnx_path = ONNX_DIR / f"{name}.onnx"
        ort_err = export_one_onnx(model, onnx_path, device)
        size_kb = onnx_path.stat().st_size / 1024.0

        ref_info[name] = {
            "params_k": round(params_k, 2),
            "onnx_kb": round(size_kb, 1),
            "ort_max_err": ort_err,
            "pt_clean_acc": round(acc_clean, 2),
            "pt_vibdead_acc": round(acc_dead, 2),
        }
        err_str = f"{ort_err:.2e}" if ort_err >= 0 else "N/A(no ort)"
        print(
            f"  [OK] {name:18s} | Params={params_k:6.1f}K | ONNX={size_kb:7.1f} KB | "
            f"ORT_Err={err_str:11s} | PT_Clean={acc_clean:6.2f}% | PT_VibDead={acc_dead:6.2f}%"
        )

    meta_path = BUNDLE_DIR / "pt_ref_metrics.json"
    meta_path.write_text(json.dumps(ref_info, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[3/3] 打包完成！输出目录: {BUNDLE_DIR}")
    print("  接下来请新建 deploy_orin/orin_benchmark_trt10.py，然后整包 scp 到 Orin Nano Super。")


if __name__ == "__main__":
    main()
