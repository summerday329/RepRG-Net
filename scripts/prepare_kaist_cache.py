import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, Tuple
import numpy as np
from nptdms import TdmsFile
from scipy.io import loadmat
from scipy.signal import butter, resample_poly, sosfiltfilt
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.md_logger import ExperimentMDLogger

RAW_DIR = ROOT / "data_raw" / "KAIST_Load"
CACHE_DIR = ROOT / "data_cache" / "KAIST_Load"

TARGET_FS = 12800
WIN_LEN = 2048
MAX_WINDOWS_PER_FILE = 250
MARGIN_SEC = 2.0

KAIST_15_CLASSES = [
    "Normal",
    "BPFI_03",
    "BPFI_10",
    "BPFI_30",
    "BPFO_03",
    "BPFO_10",
    "BPFO_30",
    "Misalign_01",
    "Misalign_03",
    "Misalign_05",
    "Unbalance_0583mg",
    "Unbalance_1169mg",
    "Unbalance_1751mg",
    "Unbalance_2239mg",
    "Unbalance_3318mg",
]
CLASS_TO_IDX = {name: i for i, name in enumerate(KAIST_15_CLASSES)}


def canonical_key(stem: str) -> Tuple[str, str]:
    """修复原作者 2Nm_Unbalalnce_* 拼写错误，返回 (load, fault)。"""
    fixed = stem.replace("Unbalalnce", "Unbalance")
    load, fault = fixed.split("_", 1)
    return load, fault


def get_primary_current_channel(tdms: TdmsFile):
    """统一提取全数据集 45 个文件均完整的单相定子电流通道 (Mod2/ai0)，杜绝 BPFO 缺通道捷径泄漏。"""
    all_chs = [ch for g in tdms.groups() for ch in g.channels()]
    non_empty_mod2 = [ch for ch in all_chs if "Mod2" in ch.name and len(ch) > 0]
    ai0 = [ch for ch in non_empty_mod2 if ch.name.endswith("Mod2/ai0")]
    if len(ai0) == 1:
        return ai0[0], len(non_empty_mod2)
    if non_empty_mod2:
        return non_empty_mod2[0], len(non_empty_mod2)
    raise ValueError(f"未找到有效电流通道: {[(c.name, len(c)) for c in all_chs]}")


def audit_pair_duration(mat_path: Path, tdms_path: Path) -> Dict:
    """只读头文件/元数据校验公共时长，避免全量读盘。"""
    with TdmsFile.open(tdms_path) as tdms:
        cur_ch, valid_cur_cnt = get_primary_current_channel(tdms)
        n_cur = len(cur_ch)
        wf_inc = cur_ch.properties.get("wf_increment", None)
        fs_cur = (1.0 / float(wf_inc)) if (wf_inc and float(wf_inc) > 0) else 25600.0
        dur_cur = n_cur / fs_cur
        # 抽检前 20000 点确认是真实有效交流电流信号
        preview = np.asarray(cur_ch[: min(20000, n_cur)], dtype=np.float64)
        cur_std = float(np.nanstd(preview))

    # 读取 MAT 长度信息
    d = loadmat(mat_path, squeeze_me=True, struct_as_record=False)
    sig = d["Signal"]
    fs_vib = 1.0 / float(sig.x_values.increment)
    n_vib = int(sig.x_values.number_of_values)
    dur_vib = n_vib / fs_vib

    return {
        "valid_cur_cnt": valid_cur_cnt,
        "fs_cur": fs_cur,
        "dur_cur": dur_cur,
        "cur_std": cur_std,
        "fs_vib": fs_vib,
        "dur_vib": dur_vib,
        "common_dur": min(dur_cur, dur_vib),
    }


def load_and_slice_pair(
    mat_path: Path,
    tdms_path: Path,
    start_sec: float,
    end_sec: float,
    win_len: int,
    stride: int,
    n_windows: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    active_rows = int(round((end_sec - start_sec) * TARGET_FS))

    # 1. 振动 (.mat, 25600Hz, 4通道) -> 2倍零相位抗混叠降采样至 12800Hz
    d = loadmat(mat_path, squeeze_me=True, struct_as_record=False)
    sig = d["Signal"]
    fs_vib = 1.0 / float(sig.x_values.increment)
    vib_raw = np.asarray(sig.y_values.values, dtype=np.float64)
    if vib_raw.ndim != 2 or vib_raw.shape[1] != 4:
        raise ValueError(f"{mat_path.name} 振动维度异常: {vib_raw.shape}")

    pad_sec = 1.0
    i0 = int(round((start_sec - pad_sec) * fs_vib))
    i1 = int(round((end_sec + pad_sec) * fs_vib))
    if i0 < 0 or i1 > vib_raw.shape[0]:
        raise ValueError(f"{mat_path.name} 振动时长不足: {vib_raw.shape[0] / fs_vib:.2f}s")

    vib_ds = resample_poly(vib_raw[i0:i1], up=1, down=2, axis=0)
    trim = int(round(pad_sec * TARGET_FS))
    vib_active = vib_ds[trim : trim + active_rows].astype(np.float32)  # (active_rows, 4)

    # 2. 单相定子电流 (Mod2/ai0, ~25608.2Hz, 1通道) -> 抗混叠低通滤波后同步重采样至 12800Hz
    with TdmsFile.open(tdms_path) as tdms:
        cur_ch, _ = get_primary_current_channel(tdms)
        wf_inc = cur_ch.properties.get("wf_increment", None)
        fs_cur = (1.0 / float(wf_inc)) if (wf_inc and float(wf_inc) > 0) else 25600.0
        n_cur = len(cur_ch)

        j0 = max(0, int(math.floor((start_sec - pad_sec) * fs_cur)))
        j1 = min(n_cur, int(math.ceil((end_sec + pad_sec) * fs_cur)))
        cur_pad = np.asarray(cur_ch[j0:j1], dtype=np.float64)

    sos = butter(4, 5800.0, btype="low", fs=fs_cur, output="sos")
    cur_filt = sosfiltfilt(sos, cur_pad)

    t_cur = np.arange(j0, j1, dtype=np.float64) / fs_cur
    t_target = start_sec + np.arange(active_rows, dtype=np.float64) / float(TARGET_FS)
    cur_active = np.interp(t_target, t_cur, cur_filt).astype(np.float32)[:, None]  # (active_rows, 1)

    if np.isnan(vib_active).any() or np.isnan(cur_active).any():
        raise ValueError(f"{mat_path.name} / {tdms_path.name} 存在 NaN")
    if float(np.std(cur_active)) < 1e-3:
        raise ValueError(f"{tdms_path.name} Mod2/ai0 信号异常，几乎无波动 (std={np.std(cur_active):.6f})")

    # 3. 严格零重叠滑窗切片
    starts = np.arange(0, active_rows - win_len + 1, stride, dtype=np.int64)[:n_windows]
    idx = starts[:, None] + np.arange(win_len, dtype=np.int64)[None, :]

    vib_win = np.ascontiguousarray(vib_active[idx].transpose(0, 2, 1), dtype=np.float32)  # (N, 4, 2048)
    cur_win = np.ascontiguousarray(cur_active[idx].transpose(0, 2, 1), dtype=np.float32)  # (N, 1, 2048)
    t_pos = np.arange(len(starts), dtype=np.int32)
    return vib_win, cur_win, t_pos


def main():
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cfg = {
        "dataset": "KAIST-2023-VaryingLoad",
        "model": "Cache-Builder",
        "task": "4-Ch Vib + 1-Ch Stator Current (Mod2/ai0) Sync Resample (12.8kHz) & Zero-Overlap Slicing",
        "target_fs": TARGET_FS,
        "win_len": WIN_LEN,
    }

    with ExperimentMDLogger(exp_name="prepare_kaist_cache", config=cfg, tags=["data", "cache", "kaist"]) as logger:
        logger.log_section("1. 配对 45 组文件并审计有效通道与公共时长")
        mat_map: Dict[Tuple[str, str], Path] = {}
        tdms_map: Dict[Tuple[str, str], Path] = {}

        for p in sorted(RAW_DIR.rglob("*.mat")):
            if not p.name.startswith("._"):
                mat_map[canonical_key(p.stem)] = p
        for p in sorted(RAW_DIR.rglob("*.tdms")):
            if not p.name.startswith("._"):
                tdms_map[canonical_key(p.stem)] = p

        common_keys = sorted(set(mat_map.keys()) & set(tdms_map.keys()))
        if len(common_keys) != 45:
            raise RuntimeError(f"配对数量异常: {len(common_keys)} (期望 45)")
        print(f"成功配对数: {len(common_keys)} (已自动校正 2Nm_Unbalalnce 拼写错误)")

        sig_groups = defaultdict(list)
        min_dur_sec = 1e9
        min_cur_std = 1e9
        bpfo_stds = []

        for key in tqdm(common_keys, desc="Auditing 45 pairs", ncols=90):
            info = audit_pair_duration(mat_map[key], tdms_map[key])
            min_dur_sec = min(min_dur_sec, info["common_dur"])
            min_cur_std = min(min_cur_std, info["cur_std"])
            if "BPFO" in key[1]:
                bpfo_stds.append(info["cur_std"])
            sig_key = (info["valid_cur_cnt"], round(info["fs_cur"], 1), int(round(info["common_dur"])))
            sig_groups[sig_key].append(f"{key[0]}_{key[1]}")

        audit_rows = []
        for (n_valid_cur, fs_v, dur_v), names in sorted(sig_groups.items()):
            audit_rows.append([n_valid_cur, f"{fs_v} Hz", f"{dur_v} s", len(names), ", ".join(names[:3])])
        logger.log_table(
            "KAIST 电流有效通道数与公共时长审计（统一采用 Mod2/ai0 消除缺通道捷径）",
            ["有效电流通道数", "电流采样率", "公共时长", "文件数", "示例文件"],
            audit_rows,
        )
        print(
            f"全部 45 文件 Mod2/ai0 最小 Std={min_cur_std:.4f} | "
            f"9 个 BPFO 文件 Mod2/ai0 Std 范围=[{min(bpfo_stds):.4f}, {max(bpfo_stds):.4f}]"
        )

        # 动态锁定严格零重叠参数
        start_sec = MARGIN_SEC
        end_sec = float(math.floor(min_dur_sec)) - MARGIN_SEC
        active_sec = end_sec - start_sec
        active_rows = int(round(active_sec * TARGET_FS))
        max_non_overlap = active_rows // WIN_LEN
        n_windows = min(MAX_WINDOWS_PER_FILE, max_non_overlap)
        stride = (active_rows - WIN_LEN) // (n_windows - 1)
        assert stride >= WIN_LEN, f"步长小于窗长，存在重叠: stride={stride}"

        print(
            f"最短公共时长={min_dur_sec:.2f}s -> 有效截取 [{start_sec:.0f}s, {end_sec:.0f}s] ({active_sec:.0f}s, {active_rows}点)\n"
            f"每文件零重叠窗数={n_windows} | 窗长={WIN_LEN} | 步长={stride} (相邻间隔 {stride - WIN_LEN} 点)"
        )

        meta_json = {
            "target_fs": TARGET_FS,
            "active_sec": [start_sec, end_sec],
            "win_len": WIN_LEN,
            "stride": stride,
            "windows_per_file": n_windows,
            "vib_in_ch": 4,
            "cur_in_ch": 1,
            "current_channel_used": "Mod2/ai0",
            "note": "All 9 BPFO TDMS files lack Mod2/ai2 and Mod2/ai3; Mod2/ai0 is uniformly used across all 15 classes to prevent missing-channel shortcut leakage.",
            "classes": KAIST_15_CLASSES,
            "class_to_idx": CLASS_TO_IDX,
        }
        (CACHE_DIR / "meta.json").write_text(json.dumps(meta_json, indent=2), encoding="utf-8")

        logger.log_section("2. 按负载工况打包同步缓存 (.npz)")
        by_load = defaultdict(list)
        for load, fault in common_keys:
            by_load[load].append(fault)

        summary_rows = []
        total_samples = 0
        total_mb = 0.0

        for load in sorted(by_load.keys()):
            faults = sorted(by_load[load], key=lambda x: CLASS_TO_IDX[x])
            vib_list, cur_list, y_list, t_list = [], [], [], []

            for fault in tqdm(faults, desc=f"Caching KAIST_{load}", ncols=90):
                vb, cb, tp = load_and_slice_pair(
                    mat_map[(load, fault)],
                    tdms_map[(load, fault)],
                    start_sec=start_sec,
                    end_sec=end_sec,
                    win_len=WIN_LEN,
                    stride=stride,
                    n_windows=n_windows,
                )
                vib_list.append(vb)
                cur_list.append(cb)
                y_list.append(np.full(len(tp), CLASS_TO_IDX[fault], dtype=np.int64))
                t_list.append(tp)

            vib_all = np.concatenate(vib_list, axis=0)
            cur_all = np.concatenate(cur_list, axis=0)
            y_all = np.concatenate(y_list, axis=0)
            t_all = np.concatenate(t_list, axis=0)

            out_path = CACHE_DIR / f"load_{load}.npz"
            np.savez(out_path, vib=vib_all, cur=cur_all, labels=y_all, time_pos=t_all)
            size_mb = out_path.stat().st_size / (1024 * 1024)
            total_samples += len(y_all)
            total_mb += size_mb

            print(
                f"[完成] {out_path.name} | 类别数={len(faults)} | 样本数={len(y_all)} | "
                f"vib={vib_all.shape}, cur={cur_all.shape} | 体积={size_mb:.1f} MB"
            )
            summary_rows.append([
                out_path.name, load, len(faults), len(y_all),
                f"{vib_all.shape[1]}ch / {cur_all.shape[1]}ch", f"{size_mb:.1f} MB",
            ])

        logger.log_table(
            "KAIST 变负载同步缓存清单",
            ["缓存文件名", "负载", "类别数", "样本数", "通道 (Vib/Cur)", "体积"],
            summary_rows,
        )
        logger.register_summary(
            metrics={
                "npz_files": len(summary_rows),
                "total_samples": total_samples,
                "windows_per_file": n_windows,
                "stride": stride,
                "min_cur_std": round(min_cur_std, 4),
                "total_size_mb": round(total_mb, 1),
            }
        )


if __name__ == "__main__":
    main()
