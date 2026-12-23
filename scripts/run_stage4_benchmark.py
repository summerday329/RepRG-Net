import argparse
import copy
import csv
import json
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from datasets.mcc5_dataset import MCC5Dataset, load_mcc5_task_arrays
from models.reprg_net import CrossDomainProtoAlignLoss, RepRGNet
from models.sota_baselines import LateFusion_MM, build_sota_baseline
from utils.md_logger import ExperimentMDLogger

ALL_TASKS = [
    "T1_20to40",
    "T2_40to20",
    "T3_1k2k_to_3k",
    "T4_2k3k_to_1k",
    "T5_torque_to_speed",
]

ALL_MODELS = [
    "WDCNN_MM",
    "ResNet1D_MM",
    "MobileNet1D_MM",
    "SE_MMNet",
    "LateFusion_MM",
    "CrossAttn_MM",
    "CrossAttn_MM_Aug",
    "RepRGNet",
]

STRESS_SCENARIOS = [
    ("Clean", dict(vib_snr_db=None, cur_snr_db=None, drop_vib=False, drop_cur=False)),
    ("Both_0dB", dict(vib_snr_db=0.0, cur_snr_db=0.0, drop_vib=False, drop_cur=False)),
    ("Both_-4dB", dict(vib_snr_db=-4.0, cur_snr_db=-4.0, drop_vib=False, drop_cur=False)),
    ("Vib_-6dB", dict(vib_snr_db=-6.0, cur_snr_db=None, drop_vib=False, drop_cur=False)),
    ("Vib_Dead", dict(vib_snr_db=None, cur_snr_db=None, drop_vib=True, drop_cur=False)),
    ("Cur_-6dB", dict(vib_snr_db=None, cur_snr_db=-6.0, drop_vib=False, drop_cur=False)),
    ("Cur_Dead", dict(vib_snr_db=None, cur_snr_db=None, drop_vib=False, drop_cur=True)),
]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def add_gpu_awgn(x: torch.Tensor, snr_db: torch.Tensor) -> torch.Tensor:
    sig_pow = (x * x).mean(dim=-1, keepdim=True) + 1e-8
    snr_lin = torch.pow(10.0, snr_db.view(-1, 1, 1) / 10.0)
    noise_std = torch.sqrt(sig_pow / snr_lin)
    return x + torch.randn_like(x) * noise_std


def apply_training_corruption(
    vib: torch.Tensor,
    cur: torch.Tensor,
    warmup_phase: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    bsz = vib.size(0)
    device = vib.device
    v_aug = vib.clone()
    c_aug = cur.clone()
    vib_aux_ok = torch.ones(bsz, dtype=torch.bool, device=device)
    cur_aux_ok = torch.ones(bsz, dtype=torch.bool, device=device)
    u = torch.rand(bsz, device=device)

    if warmup_phase:
        clean_mask = u < 0.85
        m_mild = ~clean_mask
        if m_mild.any():
            n = int(m_mild.sum())
            v_aug[m_mild] = add_gpu_awgn(v_aug[m_mild], torch.empty(n, device=device).uniform_(0.0, 12.0))
            c_aug[m_mild] = add_gpu_awgn(c_aug[m_mild], torch.empty(n, device=device).uniform_(4.0, 16.0))
        return v_aug, c_aug, vib_aux_ok, cur_aux_ok, clean_mask

    clean_mask = u < 0.50

    m_bn = (u >= 0.50) & (u < 0.62)
    if m_bn.any():
        n = int(m_bn.sum())
        v_aug[m_bn] = add_gpu_awgn(v_aug[m_bn], torch.empty(n, device=device).uniform_(-4.0, 10.0))
        c_aug[m_bn] = add_gpu_awgn(c_aug[m_bn], torch.empty(n, device=device).uniform_(2.0, 14.0))

    m_vn = (u >= 0.62) & (u < 0.74)
    if m_vn.any():
        n = int(m_vn.sum())
        v_aug[m_vn] = add_gpu_awgn(v_aug[m_vn], torch.empty(n, device=device).uniform_(-8.0, 0.0))
        vib_aux_ok[m_vn] = False

    m_cn = (u >= 0.74) & (u < 0.86)
    if m_cn.any():
        n = int(m_cn.sum())
        c_aug[m_cn] = add_gpu_awgn(c_aug[m_cn], torch.empty(n, device=device).uniform_(-8.0, 0.0))
        cur_aux_ok[m_cn] = False

    m_vd = (u >= 0.86) & (u < 0.93)
    if m_vd.any():
        v_aug[m_vd] = 0.0
        vib_aux_ok[m_vd] = False

    m_cd = u >= 0.93
    if m_cd.any():
        c_aug[m_cd] = 0.0
        cur_aux_ok[m_cd] = False

    return v_aug, c_aug, vib_aux_ok, cur_aux_ok, clean_mask


@torch.no_grad()
def measure_complexity(model: nn.Module, device: torch.device) -> Tuple[float, float]:
    """统计部署态参数量 (K) 与 MACs (M)。"""
    m = copy.deepcopy(model).to(device).eval()
    params_k = sum(p.numel() for p in m.parameters()) / 1e3
    macs_m = -1.0
    try:
        from thop import profile
        dv = torch.randn(1, 3, 2048, device=device)
        dc = torch.randn(1, 3, 2048, device=device)
        macs, _ = profile(m, inputs=(dv, dc), verbose=False)
        macs_m = float(macs) / 1e6
    except Exception:
        pass
    return params_k, macs_m


@torch.no_grad()
def evaluate_model(model: nn.Module, loader: DataLoader, device: torch.device) -> Tuple[float, float]:
    model.eval()
    preds, targets = [], []
    for vib, cur, y, _ in loader:
        vib = vib.to(device, non_blocking=True)
        cur = cur.to(device, non_blocking=True)
        logits = model(vib, cur)
        preds.append(logits.argmax(dim=1).cpu().numpy())
        targets.append(y.numpy())
    y_true = np.concatenate(targets)
    y_pred = np.concatenate(preds)
    acc = accuracy_score(y_true, y_pred) * 100.0
    f1 = f1_score(y_true, y_pred, average="macro") * 100.0
    return acc, f1


def train_and_eval_one(
    task_data: Dict,
    task_name: str,
    model_name: str,
    seed: int,
    batch_size: int,
    device: torch.device,
    ckpt_dir: Path,
) -> Dict:
    set_seed(seed)
    stats = task_data["stats"]
    num_classes = task_data["num_classes"]

    tr_ds = MCC5Dataset(*task_data["train"], stats=stats)
    va_ds = MCC5Dataset(*task_data["val"], stats=stats)
    tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=True)
    va_loader = DataLoader(va_ds, batch_size=batch_size * 2, shuffle=False, num_workers=0, pin_memory=True)

    is_ours = model_name == "RepRGNet"
    is_aug_baseline = model_name == "CrossAttn_MM_Aug"
    is_late_fusion = model_name == "LateFusion_MM"

    if is_ours:
        epochs = 50
        warmup_epochs = 12
        lr = 1.5e-3
        weight_decay = 2e-4
        model = RepRGNet(
            num_classes=num_classes,
            base_ch=24,
            feat_dim=128,
            use_instance_norm=True,
            use_rel_gate=True,
            use_proto_gate=True,
            gamma_ood=10.0,
            dropout=0.2,
        ).to(device)
        proto_v_loss = CrossDomainProtoAlignLoss(num_classes, 128, max_domains=8, external_proto=True).to(device)
        proto_c_loss = CrossDomainProtoAlignLoss(num_classes, 128, max_domains=8, external_proto=True).to(device)
        proto_f_loss = CrossDomainProtoAlignLoss(num_classes, 128, max_domains=8, external_proto=False).to(device)
        opt_params = list(model.parameters()) + list(proto_f_loss.parameters())
    else:
        epochs = 50 if is_aug_baseline else 40
        warmup_epochs = 12 if is_aug_baseline else 0
        lr = 1.5e-3 if model_name == "MobileNet1D_MM" else 1e-3
        weight_decay = 1e-4
        model = build_sota_baseline(model_name, num_classes=num_classes).to(device)
        proto_v_loss = proto_c_loss = proto_f_loss = None
        opt_params = list(model.parameters())

    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.AdamW(opt_params, lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_val_score = -1.0
    best_ckpt = ckpt_dir / f"stage4_{task_name}_{model_name}_seed{seed}.pt"

    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        is_warmup = ep <= warmup_epochs

        for vib, cur, y, dom in tr_loader:
            vib = vib.to(device, non_blocking=True)
            cur = cur.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            dom = dom.to(device, non_blocking=True)

            if is_ours or is_aug_baseline:
                vib_in, cur_in, vib_aux_ok, cur_aux_ok, clean_mask = apply_training_corruption(
                    vib, cur, warmup_phase=is_warmup
                )
            else:
                vib_in, cur_in = vib, cur
                vib_aux_ok = cur_aux_ok = clean_mask = None

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type="cuda", enabled=(device.type == "cuda")):
                if is_ours:
                    out = model.forward_with_details(vib_in, cur_in, clean_mask=clean_mask)
                    loss = criterion(out["logits"], y)
                    if vib_aux_ok.any():
                        loss = loss + 0.8 * criterion(out["logits_v"][vib_aux_ok], y[vib_aux_ok])
                    if cur_aux_ok.any():
                        loss = loss + 0.8 * criterion(out["logits_c"][cur_aux_ok], y[cur_aux_ok])
                    if clean_mask.any():
                        g_reg = (out["g_phys_v"][clean_mask] ** 2).mean() + (out["g_phys_c"][clean_mask] ** 2).mean()
                        loss = loss + 0.10 * g_reg
                    both_ok = vib_aux_ok & cur_aux_ok
                    if both_ok.any():
                        loss_p = (
                            proto_v_loss(out["f_v"][both_ok], y[both_ok], dom[both_ok], prototypes=model.fusion.proto_v)
                            + proto_c_loss(out["f_c"][both_ok], y[both_ok], dom[both_ok], prototypes=model.fusion.proto_c)
                            + proto_f_loss(out["f_fused"][both_ok], y[both_ok], dom[both_ok])
                        ) / 3.0
                        loss = loss + 0.15 * loss_p
                elif is_late_fusion:
                    assert isinstance(model, LateFusion_MM)
                    _, lv, lc = model.forward_branches(vib_in, cur_in)
                    loss = criterion(lv, y) + criterion(lc, y)
                else:
                    logits = model(vib_in, cur_in)
                    loss = criterion(logits, y)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total_loss += loss.item() * len(y)

        scheduler.step()

        # 跳过退化热身期选最佳源域验证集模型
        if ep > warmup_epochs or not (is_ours or is_aug_baseline):
            if is_ours:
                model.eval()
                pv_l, pc_l, pf_l, yt_l = [], [], [], []
                with torch.no_grad():
                    for vb, cb, yb, _ in va_loader:
                        o = model.forward_with_details(vb.to(device), cb.to(device), clean_mask=None)
                        pf_l.append(o["logits"].argmax(1).cpu().numpy())
                        pv_l.append(o["logits_v"].argmax(1).cpu().numpy())
                        pc_l.append(o["logits_c"].argmax(1).cpu().numpy())
                        yt_l.append(yb.numpy())
                yt = np.concatenate(yt_l)
                val_f1 = f1_score(yt, np.concatenate(pf_l), average="macro") * 100.0
                acc_v = accuracy_score(yt, np.concatenate(pv_l)) * 100.0
                acc_c = accuracy_score(yt, np.concatenate(pc_l)) * 100.0
                val_score = val_f1 + 0.05 * (acc_v + acc_c)
            else:
                _, val_f1 = evaluate_model(model, va_loader, device)
                val_score = val_f1

            if val_score > best_val_score:
                best_val_score = val_score
                torch.save(model.state_dict(), best_ckpt)

        if ep == 1 or ep == epochs:
            print(f"  [{task_name} | {model_name:16s} | s{seed}] Ep {ep:02d}/{epochs} | Loss={total_loss / len(tr_ds):.4f}")

    train_sec = time.time() - t0
    model.load_state_dict(torch.load(best_ckpt, map_location=device, weights_only=True))

    # 本文方法切换为部署态等价网络，再统计复杂度与测试精度
    if is_ours:
        model.switch_to_deploy()

    params_k, macs_m = measure_complexity(model, device)

    metrics = {}
    for sc_name, sc_kwargs in STRESS_SCENARIOS:
        te_ds = MCC5Dataset(*task_data["test"], stats=stats, eval_seed=2026, **sc_kwargs)
        te_loader = DataLoader(te_ds, batch_size=batch_size * 2, shuffle=False, num_workers=0, pin_memory=True)
        acc, f1 = evaluate_model(model, te_loader, device)
        metrics[sc_name] = {"acc": round(acc, 4), "f1": round(f1, 4)}

    record = {
        "task": task_name,
        "model": model_name,
        "seed": seed,
        "params_k": round(params_k, 2),
        "macs_m": round(macs_m, 2),
        "train_sec": round(train_sec, 1),
        "metrics": metrics,
    }
    print(
        f"  >>> [完成] {task_name} | {model_name:16s} | s{seed} | "
        f"Params={params_k:.1f}K, MACs={macs_m:.1f}M | "
        f"Clean={metrics['Clean']['acc']:.2f}% (F1={metrics['Clean']['f1']:.2f}%) | "
        f"Both0dB={metrics['Both_0dB']['acc']:.2f}% | "
        f"VibDead={metrics['Vib_Dead']['acc']:.2f}% | CurDead={metrics['Cur_Dead']['acc']:.2f}% | "
        f"耗时={train_sec:.1f}s"
    )
    return record


def fmt_vals(vals: List[float]) -> str:
    if not vals:
        return "-"
    if len(vals) == 1:
        return f"{vals[0]:.2f}%"
    return f"{np.mean(vals):.2f} ± {np.std(vals, ddof=0):.2f}%"


def build_summary_tables(
    records: Dict[str, Dict],
    tasks: List[str],
    models: List[str],
    seeds: List[int],
    csv_out: Path,
):
    # 1. 模型复杂度与跨工况 Clean 主表
    clean_rows = []
    stress_rows = []
    csv_rows = []

    for m in models:
        params_list, macs_list = [], []
        per_task_clean_acc = []
        per_task_clean_f1 = []
        row_clean = [m]

        # 按任务收集 Clean Acc / F1
        for t in tasks:
            accs, f1s = [], []
            for s in seeds:
                rec = records.get(f"{t}__{m}__seed{s}")
                if rec:
                    params_list.append(rec["params_k"])
                    macs_list.append(rec["macs_m"])
                    accs.append(rec["metrics"]["Clean"]["acc"])
                    f1s.append(rec["metrics"]["Clean"]["f1"])
            if accs:
                per_task_clean_acc.append(float(np.mean(accs)))
                per_task_clean_f1.append(float(np.mean(f1s)))
            row_clean.append(fmt_vals(accs))

        p_str = f"{np.mean(params_list):.1f}K" if params_list else "-"
        mac_str = f"{np.mean(macs_list):.1f}M" if (macs_list and np.mean(macs_list) > 0) else "-"
        avg_acc = f"{np.mean(per_task_clean_acc):.2f}%" if per_task_clean_acc else "-"
        avg_f1 = f"{np.mean(per_task_clean_f1):.2f}%" if per_task_clean_f1 else "-"
        clean_rows.append([m, p_str, mac_str] + row_clean[1:] + [avg_acc, avg_f1])

        # 2. 7 种压力场景在所有任务上的宏平均表现
        row_stress = [m]
        csv_dict = {"model": m, "params_k": p_str, "macs_m": mac_str, "avg_clean_f1": avg_f1}
        for sc_name, _ in STRESS_SCENARIOS:
            task_means = []
            for t in tasks:
                vals = [
                    records[f"{t}__{m}__seed{s}"]["metrics"][sc_name]["acc"]
                    for s in seeds
                    if f"{t}__{m}__seed{s}" in records
                ]
                if vals:
                    task_means.append(float(np.mean(vals)))
            sc_str = f"{np.mean(task_means):.2f}%" if task_means else "-"
            row_stress.append(sc_str)
            csv_dict[sc_name] = sc_str
        stress_rows.append(row_stress)
        csv_rows.append(csv_dict)

    # 写出汇总 CSV 便于画图/制表
    csv_out.parent.mkdir(parents=True, exist_ok=True)
    if csv_rows:
        with open(csv_out, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
            writer.writeheader()
            writer.writerows(csv_rows)

    return clean_rows, stress_rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", nargs="+", default=ALL_TASKS)
    parser.add_argument("--models", nargs="+", default=ALL_MODELS)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--overwrite", action="store_true", help="忽略已有 JSON 记录强制重跑")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_dir = ROOT / "outputs" / "checkpoints"
    table_dir = ROOT / "outputs" / "tables"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    table_dir.mkdir(parents=True, exist_ok=True)

    ledger_path = table_dir / "stage4_mcc5_records.json"
    csv_path = table_dir / "stage4_mcc5_summary.csv"

    if ledger_path.exists():
        records = json.loads(ledger_path.read_text(encoding="utf-8"))
    else:
        records = {}

    cfg = {
        "dataset": "MCC5-THU-Motor (All 5 Cross-Condition Tasks)",
        "model": f"{len(args.models)} Models ({', '.join(args.models)})",
        "task": ", ".join(args.tasks),
        "seeds": args.seeds,
        "batch_size": args.batch_size,
        "overwrite": args.overwrite,
        "device": str(device),
    }

    with ExperimentMDLogger(
        exp_name=f"stage4_mcc5_sota_benchmark_s{'_'.join(map(str, args.seeds))}",
        config=cfg,
        tags=["stage4", "benchmark", "sota", "mcc5"],
    ) as logger:
        total_runs = len(args.tasks) * len(args.models) * len(args.seeds)
        done_count = 0
        skipped_count = 0

        for task_name in args.tasks:
            logger.log_section(f"任务 {task_name} 全模型对比")
            task_data = load_mcc5_task_arrays(task_name)
            print(
                f"加载完成: {task_data['spec']['desc']} | "
                f"Train={len(task_data['train'][2])}, Val={len(task_data['val'][2])}, Test={len(task_data['test'][2])}"
            )

            for model_name in args.models:
                for seed in args.seeds:
                    key = f"{task_name}__{model_name}__seed{seed}"
                    if key in records and not args.overwrite:
                        rec = records[key]
                        skipped_count += 1
                        done_count += 1
                        print(
                            f"  [Skip-Cached {done_count}/{total_runs}] {key} | "
                            f"Clean={rec['metrics']['Clean']['acc']:.2f}% | "
                            f"VibDead={rec['metrics']['Vib_Dead']['acc']:.2f}% | "
                            f"CurDead={rec['metrics']['Cur_Dead']['acc']:.2f}%"
                        )
                        continue

                    rec = train_and_eval_one(
                        task_data=task_data,
                        task_name=task_name,
                        model_name=model_name,
                        seed=seed,
                        batch_size=args.batch_size,
                        device=device,
                        ckpt_dir=ckpt_dir,
                    )
                    records[key] = rec
                    done_count += 1
                    # 每次完成立刻落盘，随时中断不丢进度
                    ledger_path.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")

        clean_rows, stress_rows = build_summary_tables(
            records=records,
            tasks=args.tasks,
            models=args.models,
            seeds=args.seeds,
            csv_out=csv_path,
        )

        logger.log_table(
            "论文主表 1：MCC5-THU-Motor 5 项跨工况任务 Clean 准确率与复杂度对比",
            ["模型", "参数量", "MACs"] + args.tasks + ["5任务均Acc", "5任务均F1"],
            clean_rows,
        )
        logger.log_table(
            "论文主表 2：强噪声与单传感器失效鲁棒性对比（5 任务宏平均 Accuracy）",
            ["模型"] + [sc[0] for sc in STRESS_SCENARIOS],
            stress_rows,
        )

        ours_row_clean = next((r for r in clean_rows if r[0] == "RepRGNet"), None)
        ours_row_stress = next((r for r in stress_rows if r[0] == "RepRGNet"), None)
        summary = {
            "total_slots": total_runs,
            "skipped_cached": skipped_count,
            "csv_saved": str(csv_path),
        }
        if ours_row_clean:
            summary["RepRGNet_AvgCleanAcc"] = ours_row_clean[-2]
            summary["RepRGNet_AvgCleanF1"] = ours_row_clean[-1]
        if ours_row_stress:
            summary["RepRGNet_Both0dB"] = ours_row_stress[2]
            summary["RepRGNet_VibDead"] = ours_row_stress[5]
            summary["RepRGNet_CurDead"] = ours_row_stress[7]
        logger.register_summary(metrics=summary)


if __name__ == "__main__":
    main()
