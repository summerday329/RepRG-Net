import argparse
import copy
import csv
import json
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from datasets.kaist_dataset import DEFAULT_KAIST_CACHE, KAISTDataset
from models.reprg_net import CrossDomainProtoAlignLoss, RepRGNet
from scripts.run_stage4_kaist_mixed import (
    STRESS_SCENARIOS,
    apply_training_corruption,
    load_kaist_mixed_chronological,
)
from utils.md_logger import ExperimentMDLogger


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class FlexibleNormAndQuality(nn.Module):
    """支持三种归一化策略（no_norm / per_ch_rms / joint_rms），同时输出 3*C 物理质量描述子。"""

    def __init__(self, norm_mode: str = "joint_rms"):
        super().__init__()
        assert norm_mode in ("no_norm", "per_ch_rms", "joint_rms")
        self.norm_mode = norm_mode

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        mean = x.mean(dim=-1, keepdim=True)
        centered = x - mean
        ch_var = (centered * centered).mean(dim=-1, keepdim=True)
        ch_std = torch.sqrt(ch_var + 1e-8)

        joint_rms = torch.sqrt((centered * centered).mean(dim=(1, 2), keepdim=True) + 1e-8)
        x_joint = centered / (joint_rms + 1e-4)
        x_ch_unit = centered / (ch_std + 1e-4)

        log_std = torch.log(ch_std.squeeze(-1) + 1e-4)
        diff_ratio = torch.abs(x_ch_unit[:, :, 1:] - x_ch_unit[:, :, :-1]).mean(dim=-1)
        peak_ratio = torch.amax(torch.abs(x_ch_unit), dim=-1) * 0.1
        quality = torch.cat([log_std, diff_ratio, peak_ratio], dim=-1)

        if self.norm_mode == "no_norm":
            x_out = x
        elif self.norm_mode == "per_ch_rms":
            x_out = x_ch_unit
        else:
            x_out = x_joint
        return x_out, quality


class RepRGNetNormVariant(RepRGNet):
    """在 RepRGNet 基础上支持归一化消融及 Joint RMS + Log-RMS 幅值嵌入补偿（不修改原文件）。"""

    def __init__(
        self,
        num_classes: int,
        vib_in_ch: int = 4,
        cur_in_ch: int = 1,
        norm_mode: str = "joint_rms",
        use_log_scale_emb: bool = False,
        scale_emb_dim: int = 16,
        gamma_ood: float = 10.0,
        beta_ent: float = 4.0,
        dropout: float = 0.2,
    ):
        super().__init__(
            num_classes=num_classes,
            base_ch=24,
            feat_dim=128,
            vib_in_ch=vib_in_ch,
            cur_in_ch=cur_in_ch,
            use_instance_norm=True,
            use_rel_gate=True,
            use_proto_gate=True,
            gamma_ood=gamma_ood,
            beta_ent=beta_ent,
            dropout=dropout,
        )
        self.norm_mode = norm_mode
        self.use_log_scale_emb = use_log_scale_emb

        self.vib_prep = FlexibleNormAndQuality(norm_mode=norm_mode)
        self.cur_prep = FlexibleNormAndQuality(norm_mode=norm_mode)

        if use_log_scale_emb:
            # 将每通道 log-RMS 幅值编码后注入单模态分类头，补偿单通道归一化损失的绝对幅值线索
            self.scale_proj_v = nn.Sequential(nn.Linear(vib_in_ch, scale_emb_dim), nn.SiLU(inplace=True))
            self.scale_proj_c = nn.Sequential(nn.Linear(cur_in_ch, scale_emb_dim), nn.SiLU(inplace=True))
            self.head_v = nn.Sequential(nn.Dropout(dropout), nn.Linear(128 + scale_emb_dim, num_classes))
            self.head_c = nn.Sequential(nn.Dropout(dropout), nn.Linear(128 + scale_emb_dim, num_classes))

    def forward_with_details(
        self,
        vib: torch.Tensor,
        cur: torch.Tensor,
        clean_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        v_in, q_v = self.vib_prep(vib)
        c_in, q_c = self.cur_prep(cur)

        f_v = self.vib_enc(v_in)
        f_c = self.cur_enc(c_in)

        if self.use_log_scale_emb:
            # q_m 的前 C_m 维即为 log(ch_std + 1e-4)
            sv_emb = self.scale_proj_v(q_v[:, : self.vib_in_ch])
            sc_emb = self.scale_proj_c(q_c[:, : self.cur_in_ch])
            logits_v = self.head_v(torch.cat([f_v, sv_emb], dim=-1))
            logits_c = self.head_c(torch.cat([f_c, sc_emb], dim=-1))
        else:
            logits_v = self.head_v(f_v)
            logits_c = self.head_c(f_c)

        f_out = self.fusion(f_v, f_c, logits_v, logits_c, q_v, q_c, clean_mask=clean_mask)
        return {
            "logits": f_out["logits"],
            "logits_v": logits_v,
            "logits_c": logits_c,
            "f_v": f_v,
            "f_c": f_c,
            "f_fused": f_out["f_fused"],
            "weights": f_out["weights"],
            "g_phys_v": f_out["g_phys_v"],
            "g_phys_c": f_out["g_phys_c"],
            "sim_v": f_out["sim_v"],
            "sim_c": f_out["sim_c"],
        }


NORM_VARIANTS = {
    "N0_No_Norm": dict(norm_mode="no_norm", use_log_scale_emb=False),
    "N1_PerCh_RMS": dict(norm_mode="per_ch_rms", use_log_scale_emb=False),
    "N2_Joint_RMS": dict(norm_mode="joint_rms", use_log_scale_emb=False),
    "N3_Joint_RMS_LogScale": dict(norm_mode="joint_rms", use_log_scale_emb=True),
}


@torch.no_grad()
def eval_details(model: RepRGNet, loader: DataLoader, device: torch.device) -> Dict[str, float]:
    model.eval()
    pf, pv, pc, yt, wv = [], [], [], [], []
    for vib, cur, y, _ in loader:
        out = model.forward_with_details(vib.to(device, non_blocking=True), cur.to(device, non_blocking=True))
        pf.append(out["logits"].argmax(1).cpu().numpy())
        pv.append(out["logits_v"].argmax(1).cpu().numpy())
        pc.append(out["logits_c"].argmax(1).cpu().numpy())
        yt.append(y.numpy())
        wv.append(out["weights"][:, 0].cpu().numpy())
    yt_all = np.concatenate(yt)
    pf_all = np.concatenate(pf)
    return {
        "acc": round(float(accuracy_score(yt_all, pf_all) * 100.0), 4),
        "f1": round(float(f1_score(yt_all, pf_all, average="macro") * 100.0), 4),
        "acc_v": round(float(accuracy_score(yt_all, np.concatenate(pv)) * 100.0), 4),
        "acc_c": round(float(accuracy_score(yt_all, np.concatenate(pc)) * 100.0), 4),
        "wv": round(float(np.concatenate(wv).mean()), 4),
    }


def train_and_eval_norm(
    data: Dict,
    variant_name: str,
    spec: Dict,
    seed: int,
    epochs: int,
    warmup_epochs: int,
    batch_size: int,
    beta_ent: float,
    device: torch.device,
    ckpt_dir: Path,
) -> Dict:
    set_seed(seed)
    stats = data["stats"]
    num_classes = data["num_classes"]
    vib_in_ch = data["vib_in_ch"]
    cur_in_ch = data["cur_in_ch"]

    tr_ds = KAISTDataset(*data["train"], stats=stats)
    va_ds = KAISTDataset(*data["val"], stats=stats)
    tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=True)
    va_loader = DataLoader(va_ds, batch_size=batch_size * 2, shuffle=False, num_workers=0, pin_memory=True)

    model = RepRGNetNormVariant(
        num_classes=num_classes,
        vib_in_ch=vib_in_ch,
        cur_in_ch=cur_in_ch,
        norm_mode=spec["norm_mode"],
        use_log_scale_emb=spec["use_log_scale_emb"],
        gamma_ood=10.0,
        beta_ent=beta_ent,
        dropout=0.2,
    ).to(device)

    proto_v_loss = CrossDomainProtoAlignLoss(num_classes, 128, max_domains=4, external_proto=True).to(device)
    proto_c_loss = CrossDomainProtoAlignLoss(num_classes, 128, max_domains=4, external_proto=True).to(device)
    proto_f_loss = CrossDomainProtoAlignLoss(num_classes, 128, max_domains=4, external_proto=False).to(device)

    opt_params = list(model.parameters()) + list(proto_f_loss.parameters())
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.AdamW(opt_params, lr=1.5e-3, weight_decay=2e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_val_f1 = -1.0
    best_ckpt = ckpt_dir / f"kaist_norm_{variant_name}_seed{seed}.pt"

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

            vib_in, cur_in, vib_aux_ok, cur_aux_ok, clean_mask = apply_training_corruption(
                vib, cur, warmup_phase=is_warmup
            )

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type="cuda", enabled=(device.type == "cuda")):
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

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total_loss += loss.item() * len(y)

        scheduler.step()
        if ep > warmup_epochs:
            val_res = eval_details(model, va_loader, device)
            if val_res["f1"] > best_val_f1:
                best_val_f1 = val_res["f1"]
                torch.save(model.state_dict(), best_ckpt)

        if ep == 1 or ep == epochs:
            print(f"  [KAIST-Norm | {variant_name:22s} | s{seed}] Ep {ep:02d}/{epochs} | Loss={total_loss / len(tr_ds):.4f}")

    train_sec = time.time() - t0
    model.load_state_dict(torch.load(best_ckpt, map_location=device, weights_only=True))
    model.switch_to_deploy()
    params_k = round(sum(p.numel() for p in model.parameters()) / 1e3, 2)

    metrics = {}
    for sc_name, sc_kwargs in STRESS_SCENARIOS:
        te_ds = KAISTDataset(*data["test"], stats=stats, eval_seed=2026, **sc_kwargs)
        te_loader = DataLoader(te_ds, batch_size=batch_size * 2, shuffle=False, num_workers=0, pin_memory=True)
        metrics[sc_name] = eval_details(model, te_loader, device)

    avg7 = round(float(np.mean([metrics[sc]["acc"] for sc, _ in STRESS_SCENARIOS])), 4)
    rec = {
        "variant": variant_name,
        "seed": seed,
        "params_k": params_k,
        "train_sec": round(train_sec, 1),
        "avg7": avg7,
        "metrics": metrics,
    }
    c = metrics["Clean"]
    print(
        f"  >>> [完成] {variant_name:22s} | Params={params_k:.1f}K | "
        f"Clean={c['acc']:.2f}% (VibHead={c['acc_v']:.2f}%, CurHead={c['acc_c']:.2f}%) | "
        f"VibDead={metrics['Vib_Dead']['acc']:.2f}% | CurDead={metrics['Cur_Dead']['acc']:.2f}% | "
        f"7-Avg={avg7:.2f}% | 耗时={train_sec:.1f}s"
    )
    return rec


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variants", nargs="+", default=list(NORM_VARIANTS.keys()))
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--warmup_epochs", type=int, default=12)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--beta_ent", type=float, default=4.0)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_dir = ROOT / "outputs" / "checkpoints"
    table_dir = ROOT / "outputs" / "tables"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    table_dir.mkdir(parents=True, exist_ok=True)

    ledger_path = table_dir / "kaist_norm_ablation_records.json"
    csv_path = table_dir / "kaist_norm_ablation_summary.csv"
    records = json.loads(ledger_path.read_text(encoding="utf-8")) if ledger_path.exists() else {}

    cfg = {
        "dataset": "KAIST-2023 (4ch Vib + 1ch Cur, Chronological Split)",
        "variants": ", ".join(args.variants),
        "seeds": args.seeds,
        "epochs": args.epochs,
        "beta_ent": args.beta_ent,
        "device": str(device),
    }

    with ExperimentMDLogger(
        exp_name=f"kaist_norm_ablation_s{'_'.join(map(str, args.seeds))}",
        config=cfg,
        tags=["kaist", "normalization-ablation", "log-rms-embedding"],
    ) as logger:
        data = load_kaist_mixed_chronological(DEFAULT_KAIST_CACHE)
        logger.log_section("KAIST-2023 四种归一化策略对比实验")

        for v_name in args.variants:
            for seed in args.seeds:
                key = f"{v_name}__seed{seed}"
                if key in records and not args.overwrite:
                    rec = records[key]
                    c = rec["metrics"]["Clean"]
                    print(
                        f"  [Skip-Cached] {key} | Clean={c['acc']:.2f}% (CurHead={c['acc_c']:.2f}%) | 7-Avg={rec['avg7']:.2f}%"
                    )
                    continue
                rec = train_and_eval_norm(
                    data=data,
                    variant_name=v_name,
                    spec=NORM_VARIANTS[v_name],
                    seed=seed,
                    epochs=args.epochs,
                    warmup_epochs=args.warmup_epochs,
                    batch_size=args.batch_size,
                    beta_ent=args.beta_ent,
                    device=device,
                    ckpt_dir=ckpt_dir,
                )
                records[key] = rec
                ledger_path.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")

        rows, csv_rows = [], []
        for v_name in args.variants:
            matched = [records[f"{v_name}__seed{s}"] for s in args.seeds if f"{v_name}__seed{s}" in records]
            if not matched:
                continue
            p_str = f"{np.mean([r['params_k'] for r in matched]):.1f}K"
            clean_acc = np.mean([r["metrics"]["Clean"]["acc"] for r in matched])
            vib_h = np.mean([r["metrics"]["Clean"]["acc_v"] for r in matched])
            cur_h = np.mean([r["metrics"]["Clean"]["acc_c"] for r in matched])
            b0 = np.mean([r["metrics"]["Both_0dB"]["acc"] for r in matched])
            bm4 = np.mean([r["metrics"]["Both_-4dB"]["acc"] for r in matched])
            vm6 = np.mean([r["metrics"]["Vib_-6dB"]["acc"] for r in matched])
            vd = np.mean([r["metrics"]["Vib_Dead"]["acc"] for r in matched])
            cm6 = np.mean([r["metrics"]["Cur_-6dB"]["acc"] for r in matched])
            cd = np.mean([r["metrics"]["Cur_Dead"]["acc"] for r in matched])
            avg7 = np.mean([r["avg7"] for r in matched])

            rows.append([
                v_name, p_str, f"{clean_acc:.2f}%", f"{vib_h:.2f}%", f"{cur_h:.2f}%",
                f"{b0:.2f}%", f"{bm4:.2f}%", f"{vm6:.2f}%", f"{vd:.2f}%", f"{cm6:.2f}%", f"{cd:.2f}%", f"{avg7:.2f}%",
            ])
            csv_rows.append({
                "variant": v_name, "params": p_str, "Clean": f"{clean_acc:.2f}%",
                "Clean_VibHead": f"{vib_h:.2f}%", "Clean_CurHead": f"{cur_h:.2f}%",
                "Both_0dB": f"{b0:.2f}%", "Both_-4dB": f"{bm4:.2f}%",
                "Vib_-6dB": f"{vm6:.2f}%", "Vib_Dead": f"{vd:.2f}%",
                "Cur_-6dB": f"{cm6:.2f}%", "Cur_Dead": f"{cd:.2f}%", "7-Scen_Avg": f"{avg7:.2f}%",
            })

        if csv_rows:
            with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
                writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
                writer.writeheader()
                writer.writerows(csv_rows)

        logger.log_table(
            "KAIST-2023 归一化策略消融总表（重点观察 CurHead 与 7-Scen Avg）",
            [
                "Strategy", "Params", "Clean", "VibHead", "CurHead",
                "Both 0dB", "Both -4dB", "Vib -6dB", "Vib Dead", "Cur -6dB", "Cur Dead", "7-Scen Avg",
            ],
            rows,
        )
        logger.register_summary(metrics={"csv_saved": str(csv_path)})


if __name__ == "__main__":
    main()
