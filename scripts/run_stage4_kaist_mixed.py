import argparse
import copy
import csv
import json
import random
import sys
import time
from pathlib import Path
from typing import Dict, Tuple
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from datasets.kaist_dataset import DEFAULT_KAIST_CACHE, KAISTDataset
from models.baselines import MultimodalBaselineNet
from models.reprg_net import CrossDomainProtoAlignLoss, RepRGNet
from models.sota_baselines import LateFusion_MM, build_sota_baseline
from utils.md_logger import ExperimentMDLogger

ALL_MODELS = [
    "VibOnly_ResNet1D",
    "CurOnly_ResNet1D",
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


def load_kaist_mixed_chronological(cache_dir: Path = DEFAULT_KAIST_CACHE) -> Dict:
    """
    0/2/4 Nm 全负载混合，严格按时间先后零重叠切分：
      - Train: time_pos < 160       (64%, 7200 样本，含 3 个负载域标签 0/1/2)
      - Val:   160 <= time_pos < 200 (16%, 1800 样本)
      - Test:  time_pos >= 200      (20%, 2250 样本)
    """
    splits = {k: [[], [], [], []] for k in ("train", "val", "test")}
    files = ["load_0Nm.npz", "load_2Nm.npz", "load_4Nm.npz"]

    for dom_id, fn in enumerate(files):
        d = np.load(cache_dir / fn)
        v, c, y, t = d["vib"], d["cur"], d["labels"], d["time_pos"]
        dom = np.full(len(y), dom_id, dtype=np.int64)
        for name, mask in [
            ("train", t < 160),
            ("val", (t >= 160) & (t < 200)),
            ("test", t >= 200),
        ]:
            splits[name][0].append(v[mask])
            splits[name][1].append(c[mask])
            splits[name][2].append(y[mask])
            splits[name][3].append(dom[mask])

    packed = {}
    for k, (vs, cs, ys, ds) in splits.items():
        packed[k] = (
            np.concatenate(vs, axis=0),
            np.concatenate(cs, axis=0),
            np.concatenate(ys, axis=0),
            np.concatenate(ds, axis=0),
        )

    tr_vib, tr_cur = packed["train"][0], packed["train"][1]
    stats = {
        "vib_mean": tr_vib.mean(axis=(0, 2), keepdims=True).astype(np.float32),
        "vib_std": (tr_vib.std(axis=(0, 2), keepdims=True) + 1e-6).astype(np.float32),
        "cur_mean": tr_cur.mean(axis=(0, 2), keepdims=True).astype(np.float32),
        "cur_std": (tr_cur.std(axis=(0, 2), keepdims=True) + 1e-6).astype(np.float32),
    }

    return {
        "num_classes": 15,
        "vib_in_ch": int(tr_vib.shape[1]),
        "cur_in_ch": int(tr_cur.shape[1]),
        "stats": stats,
        **packed,
    }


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
def measure_complexity(model: nn.Module, device: torch.device, vib_in_ch: int, cur_in_ch: int) -> Tuple[float, float]:
    m = copy.deepcopy(model).to(device).eval()
    params_k = sum(p.numel() for p in m.parameters()) / 1e3
    macs_m = -1.0
    try:
        from thop import profile
        dv = torch.randn(1, vib_in_ch, 2048, device=device)
        dc = torch.randn(1, cur_in_ch, 2048, device=device)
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
        logits = model(vib.to(device, non_blocking=True), cur.to(device, non_blocking=True))
        preds.append(logits.argmax(dim=1).cpu().numpy())
        targets.append(y.numpy())
    y_true = np.concatenate(targets)
    y_pred = np.concatenate(preds)
    return accuracy_score(y_true, y_pred) * 100.0, f1_score(y_true, y_pred, average="macro") * 100.0


@torch.no_grad()
def evaluate_reprg_details(model: RepRGNet, loader: DataLoader, device: torch.device) -> Dict[str, float]:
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
        "acc": accuracy_score(yt_all, pf_all) * 100.0,
        "f1": f1_score(yt_all, pf_all, average="macro") * 100.0,
        "acc_v": accuracy_score(yt_all, np.concatenate(pv)) * 100.0,
        "acc_c": accuracy_score(yt_all, np.concatenate(pc)) * 100.0,
        "wv": float(np.concatenate(wv).mean()),
    }


def train_and_eval_one(
    data: Dict,
    model_name: str,
    seed: int,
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
            vib_in_ch=vib_in_ch,
            cur_in_ch=cur_in_ch,
            use_instance_norm=True,
            use_rel_gate=True,
            use_proto_gate=True,
            gamma_ood=10.0,
            beta_ent=beta_ent,
            dropout=0.2,
        ).to(device)
        proto_v_loss = CrossDomainProtoAlignLoss(num_classes, 128, max_domains=4, external_proto=True).to(device)
        proto_c_loss = CrossDomainProtoAlignLoss(num_classes, 128, max_domains=4, external_proto=True).to(device)
        proto_f_loss = CrossDomainProtoAlignLoss(num_classes, 128, max_domains=4, external_proto=False).to(device)
        opt_params = list(model.parameters()) + list(proto_f_loss.parameters())
    elif model_name == "VibOnly_ResNet1D":
        epochs, warmup_epochs, lr, weight_decay = 40, 0, 1e-3, 1e-4
        model = MultimodalBaselineNet(num_classes=num_classes, mode="vib", base_ch=32, vib_in_ch=vib_in_ch, cur_in_ch=cur_in_ch).to(device)
        proto_v_loss = proto_c_loss = proto_f_loss = None
        opt_params = list(model.parameters())
    elif model_name == "CurOnly_ResNet1D":
        epochs, warmup_epochs, lr, weight_decay = 40, 0, 1e-3, 1e-4
        model = MultimodalBaselineNet(num_classes=num_classes, mode="cur", base_ch=32, vib_in_ch=vib_in_ch, cur_in_ch=cur_in_ch).to(device)
        proto_v_loss = proto_c_loss = proto_f_loss = None
        opt_params = list(model.parameters())
    else:
        epochs = 50 if is_aug_baseline else 40
        warmup_epochs = 12 if is_aug_baseline else 0
        lr = 1.5e-3 if model_name == "MobileNet1D_MM" else 1e-3
        weight_decay = 1e-4
        model = build_sota_baseline(model_name, num_classes=num_classes, vib_in_ch=vib_in_ch, cur_in_ch=cur_in_ch).to(device)
        proto_v_loss = proto_c_loss = proto_f_loss = None
        opt_params = list(model.parameters())

    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.AdamW(opt_params, lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_val_f1 = -1.0
    best_ckpt = ckpt_dir / f"stage4_kaist_mixed_{model_name}_seed{seed}.pt"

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

        if ep > warmup_epochs or not (is_ours or is_aug_baseline):
            _, val_f1 = evaluate_model(model, va_loader, device)
            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
                torch.save(model.state_dict(), best_ckpt)

        if ep == 1 or ep == epochs:
            print(f"  [KAIST-Mixed | {model_name:16s} | s{seed}] Ep {ep:02d}/{epochs} | Loss={total_loss / len(tr_ds):.4f}")

    train_sec = time.time() - t0
    model.load_state_dict(torch.load(best_ckpt, map_location=device, weights_only=True))
    if is_ours:
        model.switch_to_deploy()

    params_k, macs_m = measure_complexity(model, device, vib_in_ch=vib_in_ch, cur_in_ch=cur_in_ch)

    metrics = {}
    gate_details = {}
    for sc_name, sc_kwargs in STRESS_SCENARIOS:
        te_ds = KAISTDataset(*data["test"], stats=stats, eval_seed=2026, **sc_kwargs)
        te_loader = DataLoader(te_ds, batch_size=batch_size * 2, shuffle=False, num_workers=0, pin_memory=True)
        if is_ours:
            det = evaluate_reprg_details(model, te_loader, device)
            metrics[sc_name] = {"acc": round(det["acc"], 4), "f1": round(det["f1"], 4)}
            gate_details[sc_name] = {
                "acc_v": round(det["acc_v"], 2),
                "acc_c": round(det["acc_c"], 2),
                "wv": round(det["wv"], 3),
            }
        else:
            acc, f1 = evaluate_model(model, te_loader, device)
            metrics[sc_name] = {"acc": round(acc, 4), "f1": round(f1, 4)}

    record = {
        "model": model_name,
        "seed": seed,
        "params_k": round(params_k, 2),
        "macs_m": round(macs_m, 2),
        "val_f1": round(best_val_f1, 2),
        "train_sec": round(train_sec, 1),
        "metrics": metrics,
        "gate_details": gate_details,
    }
    print(
        f"  >>> [完成] {model_name:16s} | Params={params_k:.1f}K, MACs={macs_m:.1f}M | "
        f"Clean={metrics['Clean']['acc']:.2f}% (F1={metrics['Clean']['f1']:.2f}%) | "
        f"Both0dB={metrics['Both_0dB']['acc']:.2f}% | Both-4dB={metrics['Both_-4dB']['acc']:.2f}% | "
        f"Vib-6dB={metrics['Vib_-6dB']['acc']:.2f}% | Cur-6dB={metrics['Cur_-6dB']['acc']:.2f}% | "
        f"CurDead={metrics['Cur_Dead']['acc']:.2f}% | 耗时={train_sec:.1f}s"
    )
    return record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=ALL_MODELS)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--beta_ent", type=float, default=4.0)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_dir = ROOT / "outputs" / "checkpoints"
    table_dir = ROOT / "outputs" / "tables"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    table_dir.mkdir(parents=True, exist_ok=True)

    ledger_path = table_dir / "stage4_kaist_mixed_records.json"
    csv_path = table_dir / "stage4_kaist_mixed_summary.csv"
    records = json.loads(ledger_path.read_text(encoding="utf-8")) if ledger_path.exists() else {}

    cfg = {
        "dataset": "KAIST-2023-VaryingLoad (0/2/4Nm Combined, Chronological Zero-Overlap Split, 15-class)",
        "channels": "4ch Vib + 1ch Stator Current (Asymmetric Modality Stress Test)",
        "models": ", ".join(args.models),
        "seed": args.seed,
        "beta_ent": args.beta_ent,
        "batch_size": args.batch_size,
        "device": str(device),
    }

    with ExperimentMDLogger(
        exp_name=f"stage4_kaist_mixed_s{args.seed}",
        config=cfg,
        tags=["stage4", "kaist", "asymmetric-modality", "anti-negative-fusion"],
    ) as logger:
        logger.log_section("1. 加载 KAIST 全负载严格时间切分数据")
        data = load_kaist_mixed_chronological()
        print(
            f"Train={len(data['train'][2])} (t<160) | Val={len(data['val'][2])} (160<=t<200) | "
            f"Test={len(data['test'][2])} (t>=200) | Channels=({data['vib_in_ch']}ch Vib, {data['cur_in_ch']}ch Cur)"
        )

        logger.log_section("2. 逐模型训练与 7 场景压测")
        for m_name in args.models:
            key = f"{m_name}__seed{args.seed}"
            if key in records and not args.overwrite:
                rec = records[key]
                print(f"  [Skip-Cached] {key} | Clean={rec['metrics']['Clean']['acc']:.2f}%")
                continue
            rec = train_and_eval_one(
                data=data,
                model_name=m_name,
                seed=args.seed,
                batch_size=args.batch_size,
                beta_ent=args.beta_ent,
                device=device,
                ckpt_dir=ckpt_dir,
            )
            records[key] = rec
            ledger_path.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")

        # 汇总表与 CSV
        main_rows = []
        csv_rows = []
        for m_name in args.models:
            rec = records.get(f"{m_name}__seed{args.seed}")
            if not rec:
                continue
            met = rec["metrics"]
            p_str = f"{rec['params_k']:.1f}K"
            mac_str = f"{rec['macs_m']:.1f}M" if rec["macs_m"] > 0 else "-"
            clean_str = f"{met['Clean']['acc']:.2f}% / {met['Clean']['f1']:.2f}%"
            row = [
                m_name, p_str, mac_str, clean_str,
                f"{met['Both_0dB']['acc']:.2f}%",
                f"{met['Both_-4dB']['acc']:.2f}%",
                f"{met['Vib_-6dB']['acc']:.2f}%",
                f"{met['Vib_Dead']['acc']:.2f}%",
                f"{met['Cur_-6dB']['acc']:.2f}%",
                f"{met['Cur_Dead']['acc']:.2f}%",
            ]
            main_rows.append(row)
            csv_rows.append({
                "model": m_name,
                "params_k": p_str,
                "macs_m": mac_str,
                "Clean_Acc": f"{met['Clean']['acc']:.2f}%",
                "Clean_F1": f"{met['Clean']['f1']:.2f}%",
                "Both_0dB": f"{met['Both_0dB']['acc']:.2f}%",
                "Both_-4dB": f"{met['Both_-4dB']['acc']:.2f}%",
                "Vib_-6dB": f"{met['Vib_-6dB']['acc']:.2f}%",
                "Vib_Dead": f"{met['Vib_Dead']['acc']:.2f}%",
                "Cur_-6dB": f"{met['Cur_-6dB']['acc']:.2f}%",
                "Cur_Dead": f"{met['Cur_Dead']['acc']:.2f}%",
            })

        with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
            writer.writeheader()
            writer.writerows(csv_rows)

        logger.log_table(
            "KAIST 变负载混合工况（极端不对称模态 4ch Vib + 1ch Cur）对比总表",
            [
                "模型", "参数量", "MACs", "Clean (Acc / F1)",
                "Both_0dB", "Both_-4dB", "Vib_-6dB", "Vib_Dead", "Cur_-6dB", "Cur_Dead",
            ],
            main_rows,
        )

        # 打印 RepRGNet 内部单头与门控权重表
        ours_rec = records.get(f"RepRGNet__seed{args.seed}")
        if ours_rec and ours_rec.get("gate_details"):
            gate_rows = []
            for sc_name, _ in STRESS_SCENARIOS:
                gd = ours_rec["gate_details"][sc_name]
                met = ours_rec["metrics"][sc_name]
                gate_rows.append([
                    sc_name,
                    f"{met['acc']:.2f}%",
                    f"{gd['acc_v']:.2f}%",
                    f"{gd['acc_c']:.2f}%",
                    f"{gd['wv']:.3f}",
                    f"{1.0 - gd['wv']:.3f}",
                ])
            logger.log_table(
                "RepRGNet 熵校准门控在极端不对称模态下的权重自调节观测",
                ["场景", "融合 Acc", "VibHead Acc", "CurHead Acc", "振动权重 α_v", "电流权重 α_c"],
                gate_rows,
            )

            logger.register_summary(metrics={
                "RepRGNet_Clean": f"{ours_rec['metrics']['Clean']['acc']:.2f}%",
                "RepRGNet_Both0dB": f"{ours_rec['metrics']['Both_0dB']['acc']:.2f}%",
                "RepRGNet_Both_m4dB": f"{ours_rec['metrics']['Both_-4dB']['acc']:.2f}%",
                "RepRGNet_CurDead": f"{ours_rec['metrics']['Cur_Dead']['acc']:.2f}%",
                "csv_saved": str(csv_path),
            })


if __name__ == "__main__":
    main()
