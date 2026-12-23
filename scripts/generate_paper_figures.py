import json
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
from sklearn.manifold import TSNE
from sklearn.metrics import accuracy_score, confusion_matrix, silhouette_score
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from datasets.mcc5_dataset import MCC5Dataset, load_mcc5_task_arrays
from models.reprg_net import RepRGNet
from models.sota_baselines import build_sota_baseline

CKPT_DIR = ROOT / "outputs" / "checkpoints"
TABLE_DIR = ROOT / "outputs" / "tables"
FIG_DIR = ROOT / "outputs" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# 浅色期刊风格全局排版设置（IEEE TIM / Measurement / Sensors Journal）
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 8.6,
    "axes.edgecolor": "#4A5568",
    "axes.linewidth": 0.9,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# 低饱和度学术配色
PALETTE = {
    "RepRGNet": "#1F5A96",          # 深钢蓝（本文主方法）
    "CrossAttn_MM_Aug": "#C85A32",  # 暖砖红
    "LateFusion_MM": "#2E7D5B",     # 墨松绿
    "ResNet1D_MM": "#7A5195",       # 柔和紫
    "SE_MMNet": "#B08D32",          # 暖赭黄
    "CrossAttn_MM": "#D47A92",      # 灰玫红
    "MobileNet1D_MM": "#5698B8",    # 浅青蓝
    "WDCNN_MM": "#7F8C8D",          # 冷静灰
}


def save_fig(fig: plt.Figure, stem: str) -> None:
    png_path = FIG_DIR / f"{stem}.png"
    pdf_path = FIG_DIR / f"{stem}.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    print(f"  [Saved] {png_path.name} & {pdf_path.name}")


def stratified_subset(
    vib: np.ndarray, cur: np.ndarray, y: np.ndarray, dom: np.ndarray,
    per_class: int, seed: int = 2026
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


def load_stage4_model(
    task_name: str, model_name: str, num_classes: int, device: torch.device, seed: int = 42
) -> torch.nn.Module:
    ckpt_path = CKPT_DIR / f"stage4_{task_name}_{model_name}_seed{seed}.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"未找到权重: {ckpt_path}")

    if model_name == "RepRGNet":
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
    else:
        model = build_sota_baseline(model_name, num_classes=num_classes, vib_in_ch=3, cur_in_ch=3)
        model.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True))
        model.eval()
    return model.to(device)


@torch.no_grad()
def eval_acc(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> float:
    preds, targets = [], []
    for vib, cur, y, _ in loader:
        logits = model(vib.to(device, non_blocking=True), cur.to(device, non_blocking=True))
        preds.append(logits.argmax(1).cpu().numpy())
        targets.append(y.numpy())
    return float(accuracy_score(np.concatenate(targets), np.concatenate(preds)) * 100.0)


@torch.no_grad()
def eval_reprg_acc_and_wv(model: RepRGNet, loader: DataLoader, device: torch.device) -> Tuple[float, float]:
    preds, targets, wvs = [], [], []
    for vib, cur, y, _ in loader:
        out = model.forward_with_details(vib.to(device, non_blocking=True), cur.to(device, non_blocking=True))
        preds.append(out["logits"].argmax(1).cpu().numpy())
        targets.append(y.numpy())
        wvs.append(out["weights"][:, 0].cpu().numpy())
    acc = float(accuracy_score(np.concatenate(targets), np.concatenate(preds)) * 100.0)
    wv = float(np.concatenate(wvs).mean())
    return acc, wv


# =============================================================================
# 图 1：连续 SNR 扫描退化对比 + PG-RelGate 门控权重平滑演变
# =============================================================================
def plot_fig1_snr_and_gate(device: torch.device) -> None:
    print("\n[1/4] 生成 Fig.1: 连续 SNR 退化曲线与可靠度门控演变...")
    td = load_mcc5_task_arrays("T1_20to40")
    stats = td["stats"]
    sub_test = stratified_subset(*td["test"], per_class=100, seed=2026)

    # Panel (a): 双模态同步 AWGN 扫描
    snr_both = [-8.0, -6.0, -4.0, -2.0, 0.0, 2.0, 4.0, 8.0, 12.0, None]
    x_both_labels = ["-8", "-6", "-4", "-2", "0", "2", "4", "8", "12", "Clean"]
    x_both = np.arange(len(snr_both))

    models_a = ["RepRGNet", "CrossAttn_MM_Aug", "ResNet1D_MM", "LateFusion_MM", "MobileNet1D_MM", "WDCNN_MM"]
    markers_a = {
        "RepRGNet": "o", "CrossAttn_MM_Aug": "s", "ResNet1D_MM": "^",
        "LateFusion_MM": "D", "MobileNet1D_MM": "v", "WDCNN_MM": "x",
    }
    curve_a: Dict[str, List[float]] = {m: [] for m in models_a}

    loaded_models = {m: load_stage4_model("T1_20to40", m, td["num_classes"], device) for m in models_a}
    for snr in snr_both:
        ds = MCC5Dataset(*sub_test, stats=stats, vib_snr_db=snr, cur_snr_db=snr, eval_seed=2026)
        loader = DataLoader(ds, batch_size=256, shuffle=False, num_workers=0)
        for m in models_a:
            curve_a[m].append(eval_acc(loaded_models[m], loader, device))

    # Panel (b): 非对称单模态退化扫描 (RepRGNet)
    asym_levels = ["Dead", -8.0, -6.0, -4.0, -2.0, 0.0, 4.0, 8.0, "Clean"]
    x_asym = np.arange(len(asym_levels))
    x_asym_labels = ["Dead", "-8", "-6", "-4", "-2", "0", "4", "8", "Clean"]

    wv_vib_deg, acc_vib_deg = [], []
    wv_cur_deg, acc_cur_deg = [], []
    ours = loaded_models["RepRGNet"]

    for lv in asym_levels:
        kw_v = dict(drop_vib=(lv == "Dead"), vib_snr_db=(lv if isinstance(lv, float) else None))
        ds_v = MCC5Dataset(*sub_test, stats=stats, eval_seed=2026, **kw_v)
        a_v, w_v = eval_reprg_acc_and_wv(ours, DataLoader(ds_v, batch_size=256, shuffle=False), device)
        acc_vib_deg.append(a_v)
        wv_vib_deg.append(w_v)

        kw_c = dict(drop_cur=(lv == "Dead"), cur_snr_db=(lv if isinstance(lv, float) else None))
        ds_c = MCC5Dataset(*sub_test, stats=stats, eval_seed=2026, **kw_c)
        a_c, w_c = eval_reprg_acc_and_wv(ours, DataLoader(ds_c, batch_size=256, shuffle=False), device)
        acc_cur_deg.append(a_c)
        wv_cur_deg.append(w_c)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.0))

    # 两幅子图统一把 2 行图例放在图框正上方，左右水平齐平且 0 压线
    for m in models_a:
        is_ours = (m == "RepRGNet")
        label = "RepRG-Net (Ours)" if is_ours else m
        ax1.plot(
            x_both, curve_a[m],
            label=label,
            color=PALETTE[m],
            marker=markers_a[m],
            linewidth=2.4 if is_ours else 1.6,
            markersize=6.0 if is_ours else 4.8,
            alpha=1.0 if is_ours else 0.85,
            zorder=5 if is_ours else 3,
        )
    ax1.set_xticks(x_both)
    ax1.set_xticklabels(x_both_labels)
    ax1.set_xlabel("Dual-Modality AWGN Level (SNR, dB)")
    ax1.set_ylabel("Target-Domain Accuracy (%)")
    ax1.set_ylim(0, 102)
    ax1.set_title("(a) Dual-Modality Noise Robustness (MCC5 T1: 20→40 Nm)", pad=38)
    ax1.grid(True, linestyle="--", alpha=0.28)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(
        loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3,
        frameon=True, facecolor="white", framealpha=0.95, edgecolor="#CBD5E0",
        fontsize=8.0, columnspacing=0.9, handlelength=1.7,
    )

    l1 = ax2.plot(
        x_asym, wv_vib_deg, color="#1F5A96", marker="o", linewidth=2.2, markersize=5.5,
        label=r"$\alpha_v$ (Vib Degraded, Cur Clean)"
    )
    l2 = ax2.plot(
        x_asym, wv_cur_deg, color="#C85A32", marker="s", linewidth=2.2, markersize=5.5,
        label=r"$\alpha_v$ (Cur Degraded, Vib Clean)"
    )
    ax2.axhline(0.5, color="#A0AEC0", linestyle=":", linewidth=1.1)
    ax2.set_xticks(x_asym)
    ax2.set_xticklabels(x_asym_labels)
    ax2.set_xlabel("Degraded Sensor Severity (Dropout / SNR, dB)")
    ax2.set_ylabel(r"Vibration Gate Weight $\alpha_v$  ($\alpha_c = 1 - \alpha_v$)")
    ax2.set_ylim(-0.05, 1.08)
    ax2.grid(True, linestyle="--", alpha=0.28)
    ax2.spines["top"].set_visible(False)

    ax2_r = ax2.twinx()
    l3 = ax2_r.plot(
        x_asym, acc_vib_deg, color="#1F5A96", linestyle="--", marker="^", linewidth=1.4, markersize=4.5, alpha=0.75,
        label="Acc. (Vib Degraded)"
    )
    l4 = ax2_r.plot(
        x_asym, acc_cur_deg, color="#C85A32", linestyle="--", marker="v", linewidth=1.4, markersize=4.5, alpha=0.75,
        label="Acc. (Cur Degraded)"
    )
    ax2_r.set_ylabel("RepRG-Net Accuracy (%)", color="#2D3748")
    ax2_r.set_ylim(75, 100)
    ax2_r.spines["top"].set_visible(False)
    ax2.set_title("(b) Adaptive PG-RelGate Switching Under Asymmetric Corruption", pad=38)

    lines = l1 + l2 + l3 + l4
    labels = [ln.get_label() for ln in lines]
    ax2.legend(
        lines, labels, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2,
        frameon=True, facecolor="white", framealpha=0.95, edgecolor="#CBD5E0",
        fontsize=8.0, columnspacing=1.0, handlelength=2.0,
    )

    fig.tight_layout()
    save_fig(fig, "fig1_snr_and_gate")


# =============================================================================
# 图 2：跨转速 T3 目标域特征 t-SNE 聚类对比
# =============================================================================
@torch.no_grad()
def extract_penultimate_features(
    model: torch.nn.Module, model_name: str, loader: DataLoader, device: torch.device
) -> Tuple[np.ndarray, np.ndarray]:
    feats, labels = [], []
    if model_name == "RepRGNet":
        for vib, cur, y, _ in loader:
            out = model.forward_with_details(vib.to(device), cur.to(device))
            feats.append(F.normalize(out["f_fused"], dim=-1).cpu().numpy())
            labels.append(y.numpy())
    else:
        buf = []
        hook = model.head[-1].register_forward_pre_hook(lambda mod, inp: buf.append(inp[0].detach()))
        try:
            for vib, cur, y, _ in loader:
                buf.clear()
                _ = model(vib.to(device), cur.to(device))
                feats.append(F.normalize(buf[0], dim=-1).cpu().numpy())
                labels.append(y.numpy())
        finally:
            hook.remove()
    return np.concatenate(feats, axis=0), np.concatenate(labels, axis=0)


def plot_fig2_tsne_t3(device: torch.device) -> None:
    print("\n[2/4] 生成 Fig.2: 跨转速 T3 (1k+2k -> 3k rpm) 特征 t-SNE 聚类对比...")
    td = load_mcc5_task_arrays("T3_1k2k_to_3k")
    sub_test = stratified_subset(*td["test"], per_class=55, seed=2026)  # 24 * 55 = 1320 样本
    ds = MCC5Dataset(*sub_test, stats=td["stats"], eval_seed=2026)
    loader = DataLoader(ds, batch_size=256, shuffle=False, num_workers=0)

    compare_specs = [
        ("CrossAttn_MM", "(a) CrossAttn_MM"),
        ("ResNet1D_MM", "(b) ResNet1D_MM"),
        ("RepRGNet", "(c) RepRG-Net (Ours)"),
    ]

    cmap20 = plt.get_cmap("tab20")(np.linspace(0, 1, 20))
    cmap_extra = plt.get_cmap("Set2")(np.linspace(0, 1, 4))
    colors24 = np.vstack([cmap20, cmap_extra])

    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.4))
    for ax, (m_key, m_title) in zip(axes, compare_specs):
        model = load_stage4_model("T3_1k2k_to_3k", m_key, td["num_classes"], device)
        acc = eval_acc(model, loader, device)
        feats, y = extract_penultimate_features(model, m_key, loader, device)
        sil = float(silhouette_score(feats, y, metric="cosine"))

        emb = TSNE(
            n_components=2, perplexity=30, init="pca", learning_rate="auto", random_state=42
        ).fit_transform(feats)

        for c in range(24):
            mask = (y == c)
            ax.scatter(emb[mask, 0], emb[mask, 1], color=colors24[c], s=14, alpha=0.82, edgecolors="none")

        ax.set_title(f"{m_title}\nAcc = {acc:.2f}%  |  Cos-Silhouette = {sil:.3f}", pad=6)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color("#CBD5E0")
            sp.set_linewidth(0.9)

    fig.suptitle(
        "Target-Domain Feature Clustering under Cross-Speed Extrapolation (MCC5 T3: 1000+2000 → 3000 rpm, 24 Classes)",
        y=1.01, fontsize=11.5, fontweight="bold",
    )
    fig.tight_layout()
    save_fig(fig, "fig2_tsne_t3_cross_speed")


# =============================================================================
# 图 3：传感器断线 (Vib_Dead) 混淆矩阵对比 (LateFusion_MM vs RepRGNet)
# =============================================================================
@torch.no_grad()
def get_predictions(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> Tuple[np.ndarray, np.ndarray]:
    preds, targets = [], []
    for vib, cur, y, _ in loader:
        logits = model(vib.to(device, non_blocking=True), cur.to(device, non_blocking=True))
        preds.append(logits.argmax(1).cpu().numpy())
        targets.append(y.numpy())
    return np.concatenate(targets), np.concatenate(preds)


def plot_fig3_confusion_vib_dead(device: torch.device) -> None:
    print("\n[3/4] 生成 Fig.3: Vib_Dead 振动传感器失效场景 24 类混淆矩阵对比...")
    td = load_mcc5_task_arrays("T1_20to40")
    ds_dead = MCC5Dataset(*td["test"], stats=td["stats"], drop_vib=True, eval_seed=2026)
    loader = DataLoader(ds_dead, batch_size=256, shuffle=False, num_workers=0)

    specs = [
        ("LateFusion_MM", "(a) LateFusion_MM under Vibration Dropout"),
        ("RepRGNet", "(b) RepRG-Net (Ours) under Vibration Dropout"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.1))
    im = None
    for ax, (m_key, title_prefix) in zip(axes, specs):
        model = load_stage4_model("T1_20to40", m_key, td["num_classes"], device)
        y_true, y_pred = get_predictions(model, loader, device)
        acc = accuracy_score(y_true, y_pred) * 100.0
        cm = confusion_matrix(y_true, y_pred, labels=np.arange(24)).astype(np.float64)
        cm_pct = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1.0) * 100.0

        im = ax.imshow(cm_pct, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=100.0)
        ax.set_title(f"{title_prefix}\nAccuracy = {acc:.2f}%")
        ax.set_xlabel("Predicted Class Index")
        ax.set_ylabel("True Class Index")
        ticks = np.arange(0, 24, 2)
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.set_xticklabels([f"{t}" for t in ticks], fontsize=8.5)
        ax.set_yticklabels([f"{t}" for t in ticks], fontsize=8.5)

    fig.subplots_adjust(right=0.90, wspace=0.22)
    cbar_ax = fig.add_axes([0.92, 0.14, 0.018, 0.72])
    cbar = fig.colorbar(im, cax=cbar_ax)
    cbar.set_label("Class Recall (%)", fontsize=10)
    save_fig(fig, "fig3_confusion_vib_dead")


# =============================================================================
# 图 4：Orin Nano Super 帕累托散点图 + 多精度/多功耗档能效分析
# =============================================================================
def plot_fig4_orin_pareto_energy() -> None:
    print("\n[4/4] 生成 Fig.4: Orin Nano Super 精度-延迟帕累托图与多精度能效对比...")
    mcc5_rec = json.loads((TABLE_DIR / "stage4_mcc5_records.json").read_text(encoding="utf-8"))
    orin_25 = json.loads((TABLE_DIR / "orin_trt10_results_25W_MAXN.json").read_text(encoding="utf-8"))
    orin_15 = json.loads((TABLE_DIR / "orin_trt10_results_15W_Mode.json").read_text(encoding="utf-8"))

    tasks = ["T1_20to40", "T2_40to20", "T3_1k2k_to_3k", "T4_2k3k_to_1k", "T5_torque_to_speed"]
    scenarios = ["Clean", "Both_0dB", "Both_-4dB", "Vib_-6dB", "Vib_Dead", "Cur_-6dB", "Cur_Dead"]
    arch_models = ["WDCNN_MM", "ResNet1D_MM", "MobileNet1D_MM", "SE_MMNet", "LateFusion_MM", "CrossAttn_MM", "RepRGNet"]

    mcc5_clean_avg, mcc5_rob_avg = {}, {}
    for m in arch_models:
        c_list, r_list = [], []
        for t in tasks:
            matched = [v for k, v in mcc5_rec.items() if k.startswith(f"{t}__{m}__seed")]
            if matched:
                c_list.append(np.mean([x["metrics"]["Clean"]["acc"] for x in matched]))
                r_list.append(np.mean([
                    np.mean([x["metrics"][sc]["acc"] for sc in scenarios]) for x in matched
                ]))
        mcc5_clean_avg[m] = float(np.mean(c_list))
        mcc5_rob_avg[m] = float(np.mean(r_list))

    rec25_map = {(r["model"], r["precision"]): r for r in orin_25["records"]}
    rec15_map = {(r["model"], r["precision"]): r for r in orin_15["records"]}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.2))

    # 重新规划全部 7 个模型的绝对标签锚点，确保任意文字框与气泡零重叠
    label_pos = {
        "LateFusion_MM": (0.295, 86.2),
        "ResNet1D_MM": (0.295, 77.5),
        "SE_MMNet": (0.318, 70.6),
        "WDCNN_MM": (0.176, 58.0),
        "CrossAttn_MM": (0.316, 58.0),
        "MobileNet1D_MM": (0.442, 65.0),
        "RepRGNet": (0.448, 78.8),
    }

    for m in arch_models:
        r_fp32 = rec25_map[(m, "FP32")]
        r_fp16 = rec25_map[(m, "FP16")]
        best_r = r_fp32 if r_fp32["b1_mean_ms"] <= r_fp16["b1_mean_ms"] else r_fp16

        lat = best_r["b1_mean_ms"]
        eng_mb = best_r["engine_mb"]
        acc_c = mcc5_clean_avg[m]
        acc_r = mcc5_rob_avg[m]
        is_ours = (m == "RepRGNet")

        ax1.scatter(
            lat, acc_c,
            s=eng_mb * 150 + 55,
            color=PALETTE[m],
            alpha=0.92 if is_ours else 0.80,
            edgecolors="#1A202C" if is_ours else "white",
            linewidths=1.8 if is_ours else 1.0,
            zorder=6 if is_ours else 4,
        )
        tx, ty = label_pos[m]
        disp_name = "RepRG-Net (Ours)" if is_ours else m
        ax1.annotate(
            f"{disp_name}\nClean: {acc_c:.1f}% | Rob: {acc_r:.1f}%\n({eng_mb:.2f} MB)",
            xy=(lat, acc_c),
            xytext=(tx, ty),
            fontsize=8.0,
            fontweight="bold" if is_ours else "normal",
            color="#1A202C" if is_ours else "#2D3748",
            bbox=dict(boxstyle="round,pad=0.24", facecolor="#F0F5FA", edgecolor="#1F5A96", lw=0.9) if is_ours else None,
            arrowprops=dict(
                arrowstyle="-", color="#718096" if is_ours else "#A0AEC0",
                lw=1.0 if is_ours else 0.75, shrinkA=2, shrinkB=6
            ),
            zorder=7 if is_ours else 5,
        )

    ax1.set_xlim(0.17, 0.63)
    ax1.set_ylim(56.5, 95.0)
    ax1.set_xlabel("Orin Nano Super Single-Window Latency, Batch=1 (ms)")
    ax1.set_ylabel("MCC5 5-Task Avg. Clean Accuracy (%)")
    ax1.set_title("(a) Accuracy–Latency–Size Trade-off (25W MAXN_SUPER)\n(Bubble Size ∝ TRT Engine Size; Rob = 7-Scenario Mean Acc)")
    ax1.grid(True, linestyle="--", alpha=0.28)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel (b): RepRGNet 结构重参数化 + INT8 混合精度能效与功耗对比
    stages = [
        ("Unfused\nFP32", ("RepRGNet_Unfused", "FP32")),
        ("Fused\nFP32", ("RepRGNet", "FP32")),
        ("Fused\nFP16", ("RepRGNet", "FP16")),
        ("Fused\nINT8-Mix", ("RepRGNet", "INT8_Mixed")),
    ]
    x = np.arange(len(stages))
    width = 0.34

    eff_15 = [rec15_map[k]["b16_eff_spj"] for _, k in stages]
    eff_25 = [rec25_map[k]["b16_eff_spj"] for _, k in stages]
    pwr_15 = [rec15_map[k]["b16_vdd_in_w"] for _, k in stages]
    pwr_25 = [rec25_map[k]["b16_vdd_in_w"] for _, k in stages]

    b1 = ax2.bar(
        x - width / 2, eff_15, width, color="#7FA8CC", edgecolor="#2B547E",
        linewidth=0.8, label="Energy Eff. (15W Mode)"
    )
    b2 = ax2.bar(
        x + width / 2, eff_25, width, color="#1F5A96", edgecolor="#123659",
        linewidth=0.8, label="Energy Eff. (25W MAXN)"
    )

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width() / 2, h + 16, f"{h:.0f}",
                ha="center", va="bottom", fontsize=8.3, color="#2D3748"
            )

    ax2.set_xticks(x)
    ax2.set_xticklabels([s[0] for s in stages])
    ax2.set_ylabel("Energy Efficiency, Batch=16 (samples / J)")
    ax2.set_ylim(0, 1130)
    ax2.grid(True, axis="y", linestyle="--", alpha=0.28)
    ax2.spines["top"].set_visible(False)

    ax2_r = ax2.twinx()
    p1 = ax2_r.plot(
        x - width / 2, pwr_15, color="#D68910", marker="^", linestyle="--",
        linewidth=1.9, markersize=6.5, label="Module Power VDD_IN (15W)"
    )
    p2 = ax2_r.plot(
        x + width / 2, pwr_25, color="#C85A32", marker="o", linestyle="--",
        linewidth=1.9, markersize=6.5, label="Module Power VDD_IN (25W)"
    )
    ax2_r.set_ylabel("Orin Module Power VDD_IN (W)")
    ax2_r.set_ylim(6.0, 19.0)
    ax2_r.spines["top"].set_visible(False)

    # 给功耗标签加白底圆角框，确保在蓝柱上清晰可读
    ax2_r.annotate(
        f"{pwr_15[-1]:.2f} W",
        (x[-1] - width / 2, pwr_15[-1]),
        xytext=(-20, -24), textcoords="offset points",
        fontsize=8.2, fontweight="bold", color="#9C640C",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#D68910", alpha=0.96, lw=0.85),
        zorder=8,
    )
    ax2_r.annotate(
        f"{pwr_25[-1]:.2f} W",
        (x[-1] + width / 2, pwr_25[-1]),
        xytext=(-24, 12), textcoords="offset points",
        fontsize=8.2, fontweight="bold", color="#A93226",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#C85A32", alpha=0.96, lw=0.85),
        zorder=8,
    )

    ax2.set_title("(b) Reparameterization & INT8-Mixed Deployment Gains\n(Jetson Orin Nano Super, TensorRT 10.7)")

    handles = [b1, b2] + p1 + p2
    labels = [h.get_label() for h in handles]
    ax2.legend(
        handles, labels, loc="upper left", frameon=True,
        facecolor="white", framealpha=0.94, edgecolor="#CBD5E0", fontsize=8.2
    )

    fig.tight_layout()
    save_fig(fig, "fig4_orin_pareto_energy")


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== 开始生成论文 4 张核心科研配图 (Device={device}) ===")
    plot_fig1_snr_and_gate(device)
    plot_fig2_tsne_t3(device)
    plot_fig3_confusion_vib_dead(device)
    plot_fig4_orin_pareto_energy()
    print(f"\n全部 4 张图生成完成！耗时 {time.time() - t0:.1f}s，输出目录: {FIG_DIR}")


if __name__ == "__main__":
    main()
