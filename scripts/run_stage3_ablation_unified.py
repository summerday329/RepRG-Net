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
from utils.md_logger import ExperimentMDLogger

STRESS_SCENARIOS = [
    ("Clean", dict(vib_snr_db=None, cur_snr_db=None, drop_vib=False, drop_cur=False)),
    ("Both_0dB", dict(vib_snr_db=0.0, cur_snr_db=0.0, drop_vib=False, drop_cur=False)),
    ("Both_-4dB", dict(vib_snr_db=-4.0, cur_snr_db=-4.0, drop_vib=False, drop_cur=False)),
    ("Vib_-6dB", dict(vib_snr_db=-6.0, cur_snr_db=None, drop_vib=False, drop_cur=False)),
    ("Vib_Dead", dict(vib_snr_db=None, cur_snr_db=None, drop_vib=True, drop_cur=False)),
    ("Cur_-6dB", dict(vib_snr_db=None, cur_snr_db=-6.0, drop_vib=False, drop_cur=False)),
    ("Cur_Dead", dict(vib_snr_db=None, cur_snr_db=None, drop_vib=False, drop_cur=True)),
]


class PerChannelINPrep(nn.Module):
    """逐通道独立实例归一化（用于 A0 对照，不改动 models/reprg_net.py）。"""

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        mean = x.mean(dim=-1, keepdim=True)
        centered = x - mean
        ch_var = (centered * centered).mean(dim=-1, keepdim=True)
        ch_std = torch.sqrt(ch_var + 1e-8)
        x_ch_unit = centered / (ch_std + 1e-4)

        log_std = torch.log(ch_std.squeeze(-1) + 1e-4)
        diff_ratio = torch.abs(x_ch_unit[:, :, 1:] - x_ch_unit[:, :, :-1]).mean(dim=-1)
        peak_ratio = torch.amax(torch.abs(x_ch_unit), dim=-1) * 0.1
        quality = torch.cat([log_std, diff_ratio, peak_ratio], dim=-1)
        return x_ch_unit, quality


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
    """与 run_stage4_benchmark.py 完全一致的分阶段退化课程。"""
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
def evaluate_detailed(model: RepRGNet, loader: DataLoader, device: torch.device) -> Dict[str, float]:
    model.eval()
    preds, preds_v, preds_c, targets = [], [], [], []
    wv_list, sv_list, sc_list = [], [], []
    for vib, cur, y, _ in loader:
        vib = vib.to(device, non_blocking=True)
        cur = cur.to(device, non_blocking=True)
        out = model.forward_with_details(vib, cur, clean_mask=None)
        preds.append(out["logits"].argmax(dim=1).cpu().numpy())
        preds_v.append(out["logits_v"].argmax(dim=1).cpu().numpy())
        preds_c.append(out["logits_c"].argmax(dim=1).cpu().numpy())
        targets.append(y.numpy())
        wv_list.append(out["weights"][:, 0].cpu().numpy())
        sv_list.append(out["sim_v"].squeeze(-1).cpu().numpy())
        sc_list.append(out["sim_c"].squeeze(-1).cpu().numpy())

    y_true = np.concatenate(targets)
    y_pred = np.concatenate(preds)
    return {
        "acc": round(float(accuracy_score(y_true, y_pred) * 100.0), 4),
        "f1": round(float(f1_score(y_true, y_pred, average="macro") * 100.0), 4),
        "acc_v": round(float(accuracy_score(y_true, np.concatenate(preds_v)) * 100.0), 4),
        "acc_c": round(float(accuracy_score(y_true, np.concatenate(preds_c)) * 100.0), 4),
        "wv": round(float(np.mean(np.concatenate(wv_list))), 4),
        "sv": round(float(np.mean(np.concatenate(sv_list))), 4),
        "sc": round(float(np.mean(np.concatenate(sc_list))), 4),
    }


@torch.no_grad()
def verify_reparam_equivalence(model: RepRGNet, device: torch.device) -> Tuple[float, float, float]:
    model.eval()
    train_k = sum(p.numel() for p in model.parameters()) / 1e3
    old_mm = torch.backends.cuda.matmul.allow_tf32
    old_cn = torch.backends.cudnn.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        dv = torch.randn(4, 3, 2048, device=device)
        dc = torch.randn(4, 3, 2048, device=device)
        out_b = model(dv, dc)
        dep = copy.deepcopy(model).to(device)
        dep.switch_to_deploy()
        out_a = dep(dv, dc)
        deploy_k = sum(p.numel() for p in dep.parameters()) / 1e3
        max_diff = float((out_b - out_a).abs().max().item())
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old_mm
        torch.backends.cudnn.allow_tf32 = old_cn
    return train_k, deploy_k, max_diff


# 严格单变量递增消融配置（全部统一 50 epochs，warmup 12 epochs）
ABLATION_SPECS = {
    "A0_RepAsym_IN": dict(
        norm="per_ch_in",
        use_rel_gate=False,
        use_proto_gate=False,
        use_corruption_aug=False,
        use_aux_mask=False,
        use_proto_align=False,
    ),
    "A1_JointRMS": dict(
        norm="joint_rms",
        use_rel_gate=False,
        use_proto_gate=False,
        use_corruption_aug=False,
        use_aux_mask=False,
        use_proto_align=False,
    ),
    "A2_RelGate_Unmasked": dict(
        norm="joint_rms",
        use_rel_gate=True,
        use_proto_gate=False,
        use_corruption_aug=True,
        use_aux_mask=False,
        use_proto_align=False,
    ),
    "A3_RelGate_Masked": dict(
        norm="joint_rms",
        use_rel_gate=True,
        use_proto_gate=False,
        use_corruption_aug=True,
        use_aux_mask=True,
        use_proto_align=False,
    ),
    "A4_Plus_ProtoAlign": dict(
        norm="joint_rms",
        use_rel_gate=True,
        use_proto_gate=False,
        use_corruption_aug=True,
        use_aux_mask=True,
        use_proto_align=True,
    ),
    "A5_Full_RepRGNet": dict(
        norm="joint_rms",
        use_rel_gate=True,
        use_proto_gate=True,
        use_corruption_aug=True,
        use_aux_mask=True,
        use_proto_align=True,
    ),
}


def build_ablation_model(spec: Dict, num_classes: int, gamma_ood: float, device: torch.device) -> RepRGNet:
    model = RepRGNet(
        num_classes=num_classes,
        base_ch=24,
        feat_dim=128,
        vib_in_ch=3,
        cur_in_ch=3,
        use_instance_norm=True,
        use_rel_gate=spec["use_rel_gate"],
        use_proto_gate=spec["use_proto_gate"],
        gamma_ood=gamma_ood,
        beta_ent=0.0,
        dropout=0.2,
    )
    if spec["norm"] == "per_ch_in":
        model.vib_prep = PerChannelINPrep()
        model.cur_prep = PerChannelINPrep()
    return model.to(device)


def run_one_variant(
    task_data: Dict,
    task_name: str,
    variant_name: str,
    spec: Dict,
    epochs: int,
    warmup_epochs: int,
    batch_size: int,
    lr: float,
    gamma_ood: float,
    seed: int,
    device: torch.device,
    ckpt_dir: Path,
    reuse_stage4_a5: bool = True,
) -> Dict:
    set_seed(seed)
    stats = task_data["stats"]
    num_classes = task_data["num_classes"]
    model = build_ablation_model(spec, num_classes, gamma_ood, device)

    stage4_ckpt = ckpt_dir / f"stage4_{task_name}_RepRGNet_seed{seed}.pt"
    best_ckpt = ckpt_dir / f"stage3_unified_{task_name}_{variant_name}_seed{seed}.pt"

    # 若 A5 且已有 Stage 4 对应权重，直接加载评测，确保 Table 4 与 Table 2 100% 一致
    if variant_name == "A5_Full_RepRGNet" and reuse_stage4_a5 and stage4_ckpt.exists():
        print(f"  [Reuse Stage4 Ckpt] {stage4_ckpt.name} -> 严格对齐 Table 2")
        model.load_state_dict(torch.load(stage4_ckpt, map_location=device, weights_only=True))
        train_sec = 0.0
    else:
        tr_ds = MCC5Dataset(*task_data["train"], stats=stats)
        va_ds = MCC5Dataset(*task_data["val"], stats=stats)
        tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=True)
        va_loader = DataLoader(va_ds, batch_size=batch_size * 2, shuffle=False, num_workers=0, pin_memory=True)

        use_proto = spec["use_proto_align"]
        use_pg = spec["use_proto_gate"]
        proto_v_loss = CrossDomainProtoAlignLoss(num_classes, 128, max_domains=8, external_proto=use_pg).to(device) if use_proto else None
        proto_c_loss = CrossDomainProtoAlignLoss(num_classes, 128, max_domains=8, external_proto=use_pg).to(device) if use_proto else None
        proto_f_loss = CrossDomainProtoAlignLoss(num_classes, 128, max_domains=8, external_proto=False).to(device) if use_proto else None

        opt_params = list(model.parameters())
        if use_proto:
            opt_params += list(proto_f_loss.parameters())
            if not use_pg:
                opt_params += list(proto_v_loss.parameters()) + list(proto_c_loss.parameters())

        criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
        optimizer = torch.optim.AdamW(opt_params, lr=lr, weight_decay=2e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

        best_val_score = -1.0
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

                if spec["use_corruption_aug"]:
                    vib_in, cur_in, vib_aux_ok, cur_aux_ok, clean_mask = apply_training_corruption(
                        vib, cur, warmup_phase=is_warmup
                    )
                else:
                    vib_in, cur_in = vib, cur
                    vib_aux_ok = torch.ones_like(y, dtype=torch.bool)
                    cur_aux_ok = torch.ones_like(y, dtype=torch.bool)
                    clean_mask = torch.ones_like(y, dtype=torch.bool)

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type="cuda", enabled=(device.type == "cuda")):
                    out = model.forward_with_details(vib_in, cur_in, clean_mask=clean_mask)
                    loss = criterion(out["logits"], y)

                    if spec["use_rel_gate"]:
                        if spec["use_aux_mask"]:
                            if vib_aux_ok.any():
                                loss = loss + 0.8 * criterion(out["logits_v"][vib_aux_ok], y[vib_aux_ok])
                            if cur_aux_ok.any():
                                loss = loss + 0.8 * criterion(out["logits_c"][cur_aux_ok], y[cur_aux_ok])
                        else:
                            # A2: 无有效性掩码，直接对全部样本（含损坏样本）监督单模态头
                            loss = loss + 0.8 * criterion(out["logits_v"], y) + 0.8 * criterion(out["logits_c"], y)

                        if clean_mask.any():
                            if use_pg:
                                g_reg = (out["g_phys_v"][clean_mask] ** 2).mean() + (out["g_phys_c"][clean_mask] ** 2).mean()
                                loss = loss + 0.10 * g_reg
                            else:
                                wv_clean = out["weights"][clean_mask, 0]
                                loss = loss + 0.15 * ((wv_clean - 0.5) ** 2).mean()

                    if use_proto:
                        both_ok = vib_aux_ok & cur_aux_ok
                        if both_ok.any():
                            pv_param = model.fusion.proto_v if use_pg else None
                            pc_param = model.fusion.proto_c if use_pg else None
                            loss_p = (
                                proto_v_loss(out["f_v"][both_ok], y[both_ok], dom[both_ok], prototypes=pv_param)
                                + proto_c_loss(out["f_c"][both_ok], y[both_ok], dom[both_ok], prototypes=pc_param)
                                + proto_f_loss(out["f_fused"][both_ok], y[both_ok], dom[both_ok])
                            ) / 3.0
                            loss = loss + 0.15 * loss_p

                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                total_loss += loss.item() * len(y)

            scheduler.step()
            if ep > warmup_epochs or not spec["use_corruption_aug"]:
                val_res = evaluate_detailed(model, va_loader, device)
                val_score = val_res["f1"] + (
                    0.05 * (val_res["acc_v"] + val_res["acc_c"]) if spec["use_rel_gate"] else 0.0
                )
                if val_score > best_val_score:
                    best_val_score = val_score
                    torch.save(model.state_dict(), best_ckpt)

            if ep == 1 or ep == epochs:
                print(
                    f"  [{task_name} | {variant_name:20s} | s{seed}] "
                    f"Ep {ep:02d}/{epochs} | Loss={total_loss / len(tr_ds):.4f}"
                )

        train_sec = time.time() - t0
        model.load_state_dict(torch.load(best_ckpt, map_location=device, weights_only=True))

    ref_sv = float(model.fusion.ref_sim_v.item()) if spec["use_proto_gate"] else 0.0
    ref_sc = float(model.fusion.ref_sim_c.item()) if spec["use_proto_gate"] else 0.0

    train_k, deploy_k, max_diff = verify_reparam_equivalence(model, device)
    model.switch_to_deploy()

    metrics = {}
    for sc_name, sc_kwargs in STRESS_SCENARIOS:
        te_ds = MCC5Dataset(*task_data["test"], stats=stats, eval_seed=2026, **sc_kwargs)
        te_loader = DataLoader(te_ds, batch_size=batch_size * 2, shuffle=False, num_workers=0, pin_memory=True)
        metrics[sc_name] = evaluate_detailed(model, te_loader, device)

    avg7 = float(np.mean([metrics[sc]["acc"] for sc, _ in STRESS_SCENARIOS]))
    rec = {
        "task": task_name,
        "variant": variant_name,
        "seed": seed,
        "epochs": epochs,
        "train_k": round(train_k, 2),
        "deploy_k": round(deploy_k, 2),
        "rep_err": max_diff,
        "ref_sv": round(ref_sv, 4),
        "ref_sc": round(ref_sc, 4),
        "train_sec": round(train_sec, 1),
        "avg7": round(avg7, 4),
        "metrics": metrics,
    }
    print(
        f"  >>> [完成] {task_name} | {variant_name:20s} | s{seed} | Params={deploy_k:.1f}K (RepErr={max_diff:.1e}) | "
        f"Clean={metrics['Clean']['acc']:.2f}% | Both0dB={metrics['Both_0dB']['acc']:.2f}% | "
        f"VibDead={metrics['Vib_Dead']['acc']:.2f}% | CurDead={metrics['Cur_Dead']['acc']:.2f}% | 7-Avg={avg7:.2f}%"
    )
    return rec


def fmt_mean_std(vals: List[float]) -> str:
    if not vals:
        return "-"
    if len(vals) == 1:
        return f"{vals[0]:.2f}%"
    return f"{np.mean(vals):.2f} ± {np.std(vals, ddof=0):.2f}%"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", nargs="+", default=["T1_20to40", "T3_1k2k_to_3k"])
    parser.add_argument("--variants", nargs="+", default=list(ABLATION_SPECS.keys()))
    parser.add_argument("--seeds", nargs="+", type=int, default=[42], help="可传入 42 1024 2026 跑多种子消融")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--warmup_epochs", type=int, default=12)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--gamma_ood", type=float, default=10.0)
    parser.add_argument("--no_reuse_stage4", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_dir = ROOT / "outputs" / "checkpoints"
    table_dir = ROOT / "outputs" / "tables"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    table_dir.mkdir(parents=True, exist_ok=True)

    ledger_path = table_dir / "stage3_unified_ablation_records.json"
    csv_path = table_dir / "stage3_unified_ablation_summary.csv"
    records = json.loads(ledger_path.read_text(encoding="utf-8")) if ledger_path.exists() else {}

    cfg = {
        "dataset": "MCC5-THU-Motor",
        "tasks": ", ".join(args.tasks),
        "variants": ", ".join(args.variants),
        "seeds": args.seeds,
        "epochs": args.epochs,
        "warmup_epochs": args.warmup_epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "gamma_ood": args.gamma_ood,
        "device": str(device),
    }

    with ExperimentMDLogger(
        exp_name=f"stage3_unified_ablation_ep{args.epochs}_s{'_'.join(map(str, args.seeds))}",
        config=cfg,
        tags=["stage3", "ablation", "unified-50ep"],
    ) as logger:
        for task_name in args.tasks:
            logger.log_section(f"任务 {task_name} 统一 {args.epochs}-Epoch 递增消融")
            task_data = load_mcc5_task_arrays(task_name)
            print(
                f"加载完成: {task_data['spec']['desc']} | "
                f"Train={len(task_data['train'][2])}, Val={len(task_data['val'][2])}, Test={len(task_data['test'][2])}"
            )
            for v_name in args.variants:
                for seed in args.seeds:
                    key = f"{task_name}__{v_name}__seed{seed}"
                    if key in records and not args.overwrite:
                        rec = records[key]
                        print(
                            f"  [Skip-Cached] {key} | Clean={rec['metrics']['Clean']['acc']:.2f}% | "
                            f"VibDead={rec['metrics']['Vib_Dead']['acc']:.2f}% | 7-Avg={rec['avg7']:.2f}%"
                        )
                        continue
                    rec = run_one_variant(
                        task_data=task_data,
                        task_name=task_name,
                        variant_name=v_name,
                        spec=ABLATION_SPECS[v_name],
                        epochs=args.epochs,
                        warmup_epochs=args.warmup_epochs,
                        batch_size=args.batch_size,
                        lr=args.lr,
                        gamma_ood=args.gamma_ood,
                        seed=seed,
                        device=device,
                        ckpt_dir=ckpt_dir,
                        reuse_stage4_a5=(not args.no_reuse_stage4),
                    )
                    records[key] = rec
                    ledger_path.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")

        # 汇总表与 CSV
        rows, csv_rows = [], []
        for task_name in args.tasks:
            for v_name in args.variants:
                matched = [
                    records[f"{task_name}__{v_name}__seed{s}"]
                    for s in args.seeds
                    if f"{task_name}__{v_name}__seed{s}" in records
                ]
                if not matched:
                    continue
                dep_k = f"{np.mean([r['deploy_k'] for r in matched]):.1f}K"
                sc_strs = {}
                for sc, _ in STRESS_SCENARIOS:
                    sc_strs[sc] = fmt_mean_std([r["metrics"][sc]["acc"] for r in matched])
                avg7_str = fmt_mean_std([r["avg7"] for r in matched])
                row = [task_name, v_name, dep_k] + [sc_strs[sc] for sc, _ in STRESS_SCENARIOS] + [avg7_str]
                rows.append(row)
                csv_rows.append({
                    "task": task_name,
                    "variant": v_name,
                    "deploy_params": dep_k,
                    **sc_strs,
                    "7-Scen_Avg": avg7_str,
                })

        if csv_rows:
            with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
                writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
                writer.writeheader()
                writer.writerows(csv_rows)

        logger.log_table(
            f"统一 {args.epochs}-Epoch 递增消融汇总表 (Seeds={args.seeds})",
            ["Task", "Variant", "Params"] + [sc for sc, _ in STRESS_SCENARIOS] + ["7-Scen Avg"],
            rows,
        )
        logger.register_summary(metrics={"csv_saved": str(csv_path), "total_records": len(records)})


if __name__ == "__main__":
    main()
