import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, roc_auc_score
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from datasets.mcc5_dataset import MCC5Dataset, load_mcc5_task_arrays
from models.reprg_net import RepRGNet
from utils.md_logger import ExperimentMDLogger

CKPT_DIR = ROOT / "outputs" / "checkpoints"
TABLE_DIR = ROOT / "outputs" / "tables"
FIG_DIR = ROOT / "outputs" / "figures"
TABLE_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

LEVELS = ["Clean", 4.0, 0.0, -4.0, -8.0, -12.0, "Dead"]
LEVEL_LABELS = ["Clean", "4 dB", "0 dB", "-4 dB", "-8 dB", "-12 dB", "Dead"]


def stratified_subset(
    vib: np.ndarray, cur: np.ndarray, y: np.ndarray, dom: np.ndarray,
    per_class: int, seed: int = 2026,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    idx_list = []
    for c in np.unique(y):
        c_idx = np.where(y == c)[0]
        take = min(per_class, len(c_idx))
        idx_list.append(rng.choice(c_idx, size=take, replace=False))
    sel = np.concatenate(idx_list)
    rng.shuffle(sel)
    return vib[sel], cur[sel], y[sel], dom[sel]


def load_reprg_stage4(task_name: str, num_classes: int, seed: int, device: torch.device) -> RepRGNet:
    ckpt_path = CKPT_DIR / f"stage4_{task_name}_RepRGNet_seed{seed}.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"未找到权重文件: {ckpt_path}")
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
    model.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True))
    model.eval()
    model.switch_to_deploy()
    return model.to(device)


@torch.no_grad()
def eval_cell(model: RepRGNet, loader: DataLoader, num_classes: int, device: torch.device) -> Dict[str, np.ndarray]:
    log_c = math.log(num_classes)
    preds, targets = [], []
    wv_l, sv_l, sc_l, conf_l, ent_l = [], [], [], [], []
    for vib, cur, y, _ in loader:
        out = model.forward_with_details(vib.to(device, non_blocking=True), cur.to(device, non_blocking=True))
        logits = out["logits"]
        probs = F.softmax(logits, dim=-1)
        conf = probs.amax(dim=-1)
        ent = -(probs * torch.log(probs + 1e-7)).sum(dim=-1) / log_c

        preds.append(logits.argmax(dim=1).cpu().numpy())
        targets.append(y.numpy())
        wv_l.append(out["weights"][:, 0].cpu().numpy())
        sv_l.append(out["sim_v"].squeeze(-1).cpu().numpy())
        sc_l.append(out["sim_c"].squeeze(-1).cpu().numpy())
        conf_l.append(conf.cpu().numpy())
        ent_l.append(ent.cpu().numpy())

    yt = np.concatenate(targets)
    yp = np.concatenate(preds)
    wv = np.concatenate(wv_l)
    sv = np.concatenate(sv_l)
    sc = np.concatenate(sc_l)
    max_sim = np.maximum(sv, sc)
    conf = np.concatenate(conf_l)
    ent = np.concatenate(ent_l)

    return {
        "acc": float(accuracy_score(yt, yp) * 100.0),
        "wv_mean": float(wv.mean()),
        "wv_std": float(wv.std()),
        "sv_mean": float(sv.mean()),
        "sc_mean": float(sc.mean()),
        "max_sim_mean": float(max_sim.mean()),
        "conf_mean": float(conf.mean()),
        "ent_mean": float(ent.mean()),
        "max_sim_arr": max_sim,
        "ent_arr": ent,
    }


def plot_dual_heatmaps(
    acc_grid: np.ndarray,
    wv_grid: np.ndarray,
    maxsim_grid: np.ndarray,
    task_name: str,
    seed: int,
) -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.7))
    panels = [
        (acc_grid, "(a) Target-Domain Accuracy (%)", "YlGnBu", 0.0, 100.0, ".1f"),
        (wv_grid, r"(b) Vibration Gate Weight $\alpha_v$", "RdBu_r", 0.0, 1.0, ".2f"),
        (maxsim_grid, r"(c) Max Prototype Sim. $\max(s_v, s_c)$", "viridis", 0.25, 0.90, ".2f"),
    ]

    for ax, (grid, title, cmap, vmin, vmax, fmt) in zip(axes, panels):
        im = ax.imshow(grid, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
        ax.set_xticks(np.arange(len(LEVEL_LABELS)))
        ax.set_yticks(np.arange(len(LEVEL_LABELS)))
        ax.set_xticklabels(LEVEL_LABELS, rotation=30, ha="right", fontsize=8.5)
        ax.set_yticklabels(LEVEL_LABELS, fontsize=8.5)
        ax.set_xlabel("Stator Current Condition")
        ax.set_ylabel("Vibration Condition")
        ax.set_title(title, pad=8)

        mid = (vmin + vmax) * 0.5
        for i in range(grid.shape[0]):
            for j in range(grid.shape[1]):
                val = grid[i, j]
                if cmap == "RdBu_r":
                    txt_color = "white" if (val < 0.22 or val > 0.78) else "#1A202C"
                elif cmap == "YlGnBu":
                    txt_color = "white" if val > 62.0 else "#1A202C"
                else:
                    txt_color = "white" if val < mid else "#1A202C"
                ax.text(j, i, format(val, fmt), ha="center", va="center", fontsize=7.6, color=txt_color)

        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.ax.tick_params(labelsize=8.0)

    fig.tight_layout()
    stem = f"fig_dual_degradation_{task_name}_s{seed}"
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"  [Saved Figure] {FIG_DIR / (stem + '.pdf')}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=str, default="T1_20to40")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--per_class", type=int, default=100, help="默认每类100样本(2400条)加速；传0则使用全量测试集")
    parser.add_argument("--batch_size", type=int, default=256)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    td = load_mcc5_task_arrays(args.task)
    stats = td["stats"]
    num_classes = td["num_classes"]

    if args.per_class > 0:
        eval_arrs = stratified_subset(*td["test"], per_class=args.per_class, seed=2026)
        eval_scope = f"stratified {len(eval_arrs[2])} samples ({args.per_class}/class)"
    else:
        eval_arrs = td["test"]
        eval_scope = f"full test set ({len(eval_arrs[2])} samples)"

    model = load_reprg_stage4(args.task, num_classes=num_classes, seed=args.seed, device=device)

    cfg = {
        "task": args.task,
        "seed": args.seed,
        "eval_scope": eval_scope,
        "grid_size": f"{len(LEVELS)}x{len(LEVELS)} = {len(LEVELS)**2} cells",
        "device": str(device),
    }

    with ExperimentMDLogger(
        exp_name=f"eval_dual_degradation_{args.task}_s{args.seed}",
        config=cfg,
        tags=["dual-degradation", "ood-detection", "pg-relgate"],
    ) as logger:
        logger.log_section(f"双模态二维退化网格扫描 ({args.task}, seed={args.seed}, {eval_scope})")
        n = len(LEVELS)
        acc_grid = np.zeros((n, n), dtype=np.float64)
        wv_grid = np.zeros((n, n), dtype=np.float64)
        maxsim_grid = np.zeros((n, n), dtype=np.float64)

        csv_rows = []
        json_cells = {}
        clean_maxsim = None
        clean_ent = None
        extreme_scores = {}

        t0 = time.time()
        for i, v_lv in enumerate(LEVELS):
            for j, c_lv in enumerate(LEVELS):
                kw = dict(
                    drop_vib=(v_lv == "Dead"),
                    vib_snr_db=(v_lv if isinstance(v_lv, float) else None),
                    drop_cur=(c_lv == "Dead"),
                    cur_snr_db=(c_lv if isinstance(c_lv, float) else None),
                )
                ds = MCC5Dataset(*eval_arrs, stats=stats, eval_seed=2026, **kw)
                loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
                res = eval_cell(model, loader, num_classes=num_classes, device=device)

                acc_grid[i, j] = res["acc"]
                wv_grid[i, j] = res["wv_mean"]
                maxsim_grid[i, j] = res["max_sim_mean"]

                cell_key = f"Vib_{LEVEL_LABELS[i]}__Cur_{LEVEL_LABELS[j]}"
                json_cells[cell_key] = {
                    k: round(v, 4) for k, v in res.items() if not isinstance(v, np.ndarray)
                }
                csv_rows.append({
                    "Vib_Cond": LEVEL_LABELS[i],
                    "Cur_Cond": LEVEL_LABELS[j],
                    "Acc": round(res["acc"], 2),
                    "Alpha_v": round(res["wv_mean"], 4),
                    "Sim_v": round(res["sv_mean"], 4),
                    "Sim_c": round(res["sc_mean"], 4),
                    "Max_Sim": round(res["max_sim_mean"], 4),
                    "Conf": round(res["conf_mean"], 4),
                    "Entropy": round(res["ent_mean"], 4),
                })

                if i == 0 and j == 0:
                    clean_maxsim = res["max_sim_arr"]
                    clean_ent = res["ent_arr"]
                if (LEVEL_LABELS[i], LEVEL_LABELS[j]) in [
                    ("-8 dB", "-8 dB"),
                    ("-12 dB", "-12 dB"),
                    ("Dead", "Dead"),
                ]:
                    extreme_scores[f"Both_{LEVEL_LABELS[i]}"] = (res["max_sim_arr"], res["ent_arr"])

        # 计算“双模态同时严重退化/失效”的免参数告警 AUROC（基于 max(s_v, s_c) 与输出熵）
        alarm_rows = []
        for label, (ex_sim, ex_ent) in extreme_scores.items():
            y_bin = np.concatenate([np.zeros_like(clean_maxsim), np.ones_like(ex_sim)])
            # 越低表示越可能双模态失效 -> 取负号计算 AUROC
            auroc_sim = float(roc_auc_score(y_bin, np.concatenate([-clean_maxsim, -ex_sim])))
            auroc_ent = float(roc_auc_score(y_bin, np.concatenate([clean_ent, ex_ent])))
            alarm_rows.append([
                f"Clean vs {label}",
                f"{clean_maxsim.mean():.3f} -> {ex_sim.mean():.3f}",
                f"{auroc_sim:.4f}",
                f"{clean_ent.mean():.3f} -> {ex_ent.mean():.3f}",
                f"{auroc_ent:.4f}",
            ])

        # 打印对角线（双模态同步退化）关键结果
        diag_rows = []
        for k in range(n):
            c_rec = json_cells[f"Vib_{LEVEL_LABELS[k]}__Cur_{LEVEL_LABELS[k]}"]
            diag_rows.append([
                f"Both {LEVEL_LABELS[k]}",
                f"{c_rec['acc']:.2f}%",
                f"{c_rec['wv_mean']:.3f}",
                f"{c_rec['sv_mean']:.3f}",
                f"{c_rec['sc_mean']:.3f}",
                f"{c_rec['max_sim_mean']:.3f}",
                f"{c_rec['conf_mean']:.3f}",
                f"{c_rec['ent_mean']:.3f}",
            ])

        logger.log_table(
            f"双模态同步退化对角线观测 ({args.task}, seed={args.seed})",
            ["Condition", "Acc", "Alpha_v", "Sim_v", "Sim_c", "Max(s_v,s_c)", "MaxConf", "NormEnt"],
            diag_rows,
        )
        logger.log_table(
            "双模态同时重度退化/全断线的免参数告警判别力 (AUROC)",
            ["Detection Pair", "Max(s_v, s_c) Shift", "AUROC (ProtoSim)", "NormEnt Shift", "AUROC (Entropy)"],
            alarm_rows,
        )

        # 保存 JSON / CSV 与三联热力图
        json_path = TABLE_DIR / f"dual_degradation_{args.task}_s{args.seed}.json"
        csv_path = TABLE_DIR / f"dual_degradation_{args.task}_s{args.seed}.csv"
        json_path.write_text(json.dumps(json_cells, indent=2, ensure_ascii=False), encoding="utf-8")
        with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
            writer.writeheader()
            writer.writerows(csv_rows)

        plot_dual_heatmaps(acc_grid, wv_grid, maxsim_grid, args.task, args.seed)
        print(f"扫描完成，总耗时 {time.time() - t0:.1f}s | CSV: {csv_path}")
        logger.register_summary(metrics={"csv_saved": str(csv_path), "json_saved": str(json_path)})


if __name__ == "__main__":
    main()
