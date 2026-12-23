import json
import re
import sys
from collections import defaultdict
from pathlib import Path
import numpy as np
import pandas as pd
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.md_logger import ExperimentMDLogger

RAW_DIR = ROOT / "data_raw" / "MCC5_THU_Motor"
CACHE_DIR = ROOT / "data_cache" / "MCC5_THU_Motor"

# 固定预处理参数
FS = 12800
START_SEC = 5
END_SEC = 85
START_ROW = START_SEC * FS            # 64,000
ACTIVE_ROWS = (END_SEC - START_SEC) * FS  # 1,024,000 (80s)
WIN_LEN = 2048                        # 0.16s
STRIDE = 4096                         # 零重叠 + 2048点间隔
WINDOWS_PER_FILE = (ACTIVE_ROWS - WIN_LEN) // STRIDE + 1  # 250

# 23个共有类别(0~22) + 1个torque专属类别(23)
COMMON_23_CLASSES = [
    "bearing_ball_H",
    "bearing_ball_L",
    "bearing_inner_H",
    "bearing_inner_L",
    "bearing_outer_H",
    "bearing_outer_H_and_inner_H",
    "bearing_outer_L",
    "bend",
    "broken_bar",
    "broken_bar_and_bearing_inner_H",
    "broken_bar_and_bearing_outer_H",
    "dynamic_eccentricity",
    "dynamic_eccentricity_and_bearing_inner_H",
    "dynamic_eccentricity_and_bearing_outer_H",
    "health",
    "static_eccentricity_H",
    "static_eccentricity_H_and_bearing_inner_H",
    "static_eccentricity_H_and_bearing_outer_H",
    "static_eccentricity_L",
    "winding_H",
    "winding_H_and_bearing_inner_H",
    "winding_H_and_bearing_outer_H",
    "winding_L",
]
ALL_24_CLASSES = COMMON_23_CLASSES + ["voltage_unbalance_L"]
CLASS_TO_IDX = {name: i for i, name in enumerate(ALL_24_CLASSES)}


def parse_meta(stem: str):
    m = re.match(
        r"^(.*?)_(speed_circulation|torque_circulation)_(\d+Nm_\d+rpm)(?:_.*)?$",
        stem,
    )
    if not m:
        raise ValueError(f"无法解析文件名: {stem}")
    return m.group(1), m.group(2), m.group(3)


def slice_single_csv(csv_path: Path):
    """只读有效 80s 的 6 个传感器列 (3路振动 + 3路电流)，切出 250 个非重叠窗。"""
    df = pd.read_csv(
        csv_path,
        header=None,
        usecols=[3, 4, 5, 6, 7, 8],
        skiprows=START_ROW,
        nrows=ACTIVE_ROWS,
        dtype=np.float32,
        engine="c",
    )
    arr = df.to_numpy(dtype=np.float32)
    if arr.shape[0] < ACTIVE_ROWS:
        raise ValueError(f"{csv_path.name} 有效行数不足: {arr.shape[0]} < {ACTIVE_ROWS}")
    if np.isnan(arr).any() or np.isinf(arr).any():
        raise ValueError(f"{csv_path.name} 存在 NaN 或 Inf")

    starts = np.arange(0, ACTIVE_ROWS - WIN_LEN + 1, STRIDE, dtype=np.int64)[:WINDOWS_PER_FILE]
    idx = starts[:, None] + np.arange(WIN_LEN, dtype=np.int64)[None, :]
    windows = arr[idx]  # (250, 2048, 6)

    vib = np.ascontiguousarray(windows[:, :, 0:3].transpose(0, 2, 1), dtype=np.float32)  # (250, 3, 2048)
    cur = np.ascontiguousarray(windows[:, :, 3:6].transpose(0, 2, 1), dtype=np.float32)  # (250, 3, 2048)
    time_pos = np.arange(len(starts), dtype=np.int32)  # 0..249，便于按时间顺序零泄漏切分 train/val
    return vib, cur, time_pos


def main():
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cfg = {
        "dataset": "MCC5-THU-Motor",
        "model": "Cache-Builder",
        "task": "Anti-Leakage Raw Window Slicing (5s-85s, L=2048, S=4096)",
        "fs": FS,
        "active_sec": f"{START_SEC}s-{END_SEC}s",
        "win_len": WIN_LEN,
        "stride": STRIDE,
        "windows_per_file": WINDOWS_PER_FILE,
    }

    with ExperimentMDLogger(exp_name="prepare_mcc5_cache", config=cfg, tags=["data", "cache"]) as logger:
        logger.log_section("1. 扫描并按 (循环模式, 工况) 分组")
        valid_csvs = sorted(
            p for p in RAW_DIR.rglob("*.csv")
            if not p.name.startswith("._") and "__MACOSX" not in p.parts
        )

        # 分组并去重（处理 bearing_outer_H speed 20Nm_3000rpm 的重复重采文件，保留时间最早的同批次文件）
        groups = defaultdict(dict)  # (mode, cond) -> {fault: Path}
        skipped_dups = []

        for p in valid_csvs:
            fault, mode, cond = parse_meta(p.stem)
            if fault not in CLASS_TO_IDX:
                raise KeyError(f"未知故障类别: {fault}")
            if fault in groups[(mode, cond)]:
                skipped_dups.append((mode, cond, fault, p.name))
                continue
            groups[(mode, cond)][fault] = p

        print(f"扫描有效 CSV: {len(valid_csvs)} | 去重跳过: {len(skipped_dups)}")
        for item in skipped_dups:
            print(f"  [去重跳过] {item[0]} / {item[1]} / {item[2]} -> {item[3]}")

        # 保存全局类别与元信息映射
        meta_json = {
            "fs": FS,
            "active_sec": [START_SEC, END_SEC],
            "win_len": WIN_LEN,
            "stride": STRIDE,
            "windows_per_file": WINDOWS_PER_FILE,
            "vib_channels": ["vib_x", "vib_y", "vib_z"],
            "cur_channels": ["cur_u", "cur_v", "cur_w"],
            "all_24_classes": ALL_24_CLASSES,
            "common_23_classes": COMMON_23_CLASSES,
            "class_to_idx": CLASS_TO_IDX,
        }
        (CACHE_DIR / "meta.json").write_text(json.dumps(meta_json, indent=2), encoding="utf-8")

        logger.log_section("2. 逐工况切片并写入 .npz 缓存")
        summary_rows = []
        total_samples = 0
        total_size_mb = 0.0

        for (mode, cond) in sorted(groups.keys()):
            fault_dict = groups[(mode, cond)]
            short_mode = "torque" if "torque" in mode else "speed"
            out_name = f"{short_mode}_{cond}.npz"
            out_path = CACHE_DIR / out_name

            vib_list, cur_list, y_list, t_list = [], [], [], []
            sorted_faults = sorted(fault_dict.keys(), key=lambda x: CLASS_TO_IDX[x])

            for fault in tqdm(sorted_faults, desc=f"Caching {short_mode}_{cond}", ncols=90):
                vib, cur, t_pos = slice_single_csv(fault_dict[fault])
                label = CLASS_TO_IDX[fault]
                vib_list.append(vib)
                cur_list.append(cur)
                y_list.append(np.full(len(t_pos), label, dtype=np.int64))
                t_list.append(t_pos)

            vib_all = np.concatenate(vib_list, axis=0)
            cur_all = np.concatenate(cur_list, axis=0)
            y_all = np.concatenate(y_list, axis=0)
            t_all = np.concatenate(t_list, axis=0)

            np.savez(
                out_path,
                vib=vib_all,
                cur=cur_all,
                labels=y_all,
                time_pos=t_all,
            )
            size_mb = out_path.stat().st_size / (1024 * 1024)
            total_samples += len(y_all)
            total_size_mb += size_mb

            print(f"[完成] {out_name} | 类别数={len(sorted_faults)} | 样本数={len(y_all)} | 体积={size_mb:.1f} MB")
            summary_rows.append([
                out_name,
                short_mode,
                cond,
                len(sorted_faults),
                len(y_all),
                f"{size_mb:.1f} MB",
            ])

        logger.log_table(
            "MCC5-THU-Motor 缓存清单",
            ["缓存文件名", "循环模式", "工况", "类别数", "样本数", "体积"],
            summary_rows,
        )

        logger.register_summary(
            metrics={
                "npz_files": len(summary_rows),
                "total_samples": total_samples,
                "total_size_gb": round(total_size_mb / 1024, 2),
                "skipped_dups": len(skipped_dups),
            }
        )


if __name__ == "__main__":
    main()
