from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch
from torch.utils.data import Dataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CACHE_DIR = PROJECT_ROOT / "data_cache" / "MCC5_THU_Motor"

MCC5_TASKS: Dict[str, Dict] = {
    "T1_20to40": {
        "desc": "Cross-Torque 20Nm -> 40Nm (24-class)",
        "train_files": [
            "torque_20Nm_1000rpm.npz",
            "torque_20Nm_2000rpm.npz",
            "torque_20Nm_3000rpm.npz",
        ],
        "test_files": [
            "torque_40Nm_1000rpm.npz",
            "torque_40Nm_2000rpm.npz",
            "torque_40Nm_3000rpm.npz",
        ],
        "num_classes": 24,
    },
    "T2_40to20": {
        "desc": "Cross-Torque 40Nm -> 20Nm (24-class)",
        "train_files": [
            "torque_40Nm_1000rpm.npz",
            "torque_40Nm_2000rpm.npz",
            "torque_40Nm_3000rpm.npz",
        ],
        "test_files": [
            "torque_20Nm_1000rpm.npz",
            "torque_20Nm_2000rpm.npz",
            "torque_20Nm_3000rpm.npz",
        ],
        "num_classes": 24,
    },
    "T3_1k2k_to_3k": {
        "desc": "Cross-Speed 1000+2000rpm -> 3000rpm (24-class)",
        "train_files": [
            "torque_20Nm_1000rpm.npz",
            "torque_20Nm_2000rpm.npz",
            "torque_40Nm_1000rpm.npz",
            "torque_40Nm_2000rpm.npz",
        ],
        "test_files": [
            "torque_20Nm_3000rpm.npz",
            "torque_40Nm_3000rpm.npz",
        ],
        "num_classes": 24,
    },
    "T4_2k3k_to_1k": {
        "desc": "Cross-Speed 2000+3000rpm -> 1000rpm (24-class)",
        "train_files": [
            "torque_20Nm_2000rpm.npz",
            "torque_20Nm_3000rpm.npz",
            "torque_40Nm_2000rpm.npz",
            "torque_40Nm_3000rpm.npz",
        ],
        "test_files": [
            "torque_20Nm_1000rpm.npz",
            "torque_40Nm_1000rpm.npz",
        ],
        "num_classes": 24,
    },
    "T5_torque_to_speed": {
        "desc": "Cross-Regime Torque -> Speed Circulation (23-class)",
        "train_files": [
            "torque_20Nm_1000rpm.npz",
            "torque_20Nm_2000rpm.npz",
            "torque_20Nm_3000rpm.npz",
            "torque_40Nm_1000rpm.npz",
            "torque_40Nm_2000rpm.npz",
            "torque_40Nm_3000rpm.npz",
        ],
        "test_files": [
            "speed_20Nm_1000rpm.npz",
            "speed_20Nm_2000rpm.npz",
            "speed_40Nm_1000rpm.npz",
            "speed_40Nm_2000rpm.npz",
            "speed_40Nm_3000rpm.npz",
        ],
        "num_classes": 23,
    },
}


def add_awgn_snr(x: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    """在原始物理幅值域按逐样本、逐通道信噪比注入高斯白噪声。"""
    sig_power = np.mean(x ** 2, axis=-1, keepdims=True) + 1e-12
    noise_power = sig_power / (10.0 ** (snr_db / 10.0))
    noise = rng.normal(0.0, 1.0, size=x.shape).astype(np.float32) * np.sqrt(noise_power).astype(np.float32)
    return (x + noise).astype(np.float32)


def _load_npz_group(
    cache_dir: Path,
    filenames: List[str],
    num_classes: int,
    time_split: Optional[str] = None,
    val_start_pos: int = 200,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    time_split:
      - 'train': 取 time_pos < val_start_pos (前80%，严格按时间顺序不重叠)
      - 'val':   取 time_pos >= val_start_pos (后20%)
      - None:    全量加载（用于目标域测试集）
    """
    vibs, curs, ys, domains = [], [], [], []
    for dom_id, fname in enumerate(filenames):
        data = np.load(cache_dir / fname)
        vib = data["vib"]
        cur = data["cur"]
        labels = data["labels"]
        t_pos = data["time_pos"]

        mask = labels < num_classes
        if time_split == "train":
            mask = mask & (t_pos < val_start_pos)
        elif time_split == "val":
            mask = mask & (t_pos >= val_start_pos)

        vibs.append(vib[mask])
        curs.append(cur[mask])
        ys.append(labels[mask])
        domains.append(np.full(int(mask.sum()), dom_id, dtype=np.int64))

    return (
        np.concatenate(vibs, axis=0),
        np.concatenate(curs, axis=0),
        np.concatenate(ys, axis=0),
        np.concatenate(domains, axis=0),
    )


def load_mcc5_task_arrays(task_name: str, cache_dir: Path = DEFAULT_CACHE_DIR):
    if task_name not in MCC5_TASKS:
        raise KeyError(f"未知任务: {task_name}，可选: {list(MCC5_TASKS.keys())}")
    spec = MCC5_TASKS[task_name]
    num_classes = spec["num_classes"]

    tr_vib, tr_cur, tr_y, tr_dom = _load_npz_group(cache_dir, spec["train_files"], num_classes, "train")
    va_vib, va_cur, va_y, va_dom = _load_npz_group(cache_dir, spec["train_files"], num_classes, "val")
    te_vib, te_cur, te_y, te_dom = _load_npz_group(cache_dir, spec["test_files"], num_classes, None)

    # 严格仅使用训练集计算每通道均值和标准差
    stats = {
        "vib_mean": tr_vib.mean(axis=(0, 2), keepdims=True).astype(np.float32),
        "vib_std": (tr_vib.std(axis=(0, 2), keepdims=True) + 1e-6).astype(np.float32),
        "cur_mean": tr_cur.mean(axis=(0, 2), keepdims=True).astype(np.float32),
        "cur_std": (tr_cur.std(axis=(0, 2), keepdims=True) + 1e-6).astype(np.float32),
    }

    return {
        "spec": spec,
        "num_classes": num_classes,
        "stats": stats,
        "train": (tr_vib, tr_cur, tr_y, tr_dom),
        "val": (va_vib, va_cur, va_y, va_dom),
        "test": (te_vib, te_cur, te_y, te_dom),
    }


class MCC5Dataset(Dataset):
    """支持干净加载、固定种子噪声评估、以及传感器掉线模拟。"""

    def __init__(
        self,
        vib: np.ndarray,
        cur: np.ndarray,
        labels: np.ndarray,
        domains: np.ndarray,
        stats: Dict[str, np.ndarray],
        vib_snr_db: Optional[float] = None,
        cur_snr_db: Optional[float] = None,
        drop_vib: bool = False,
        drop_cur: bool = False,
        eval_seed: int = 2026,
    ):
        v = vib.copy()
        c = cur.copy()
        rng = np.random.default_rng(eval_seed)

        if drop_vib:
            v[:] = 0.0
        elif vib_snr_db is not None:
            v = add_awgn_snr(v, vib_snr_db, rng)

        if drop_cur:
            c[:] = 0.0
        elif cur_snr_db is not None:
            c = add_awgn_snr(c, cur_snr_db, rng)

        # 使用训练集统计量进行标准化
        self.vib = (v - stats["vib_mean"]) / stats["vib_std"]
        self.cur = (c - stats["cur_mean"]) / stats["cur_std"]
        self.labels = labels.astype(np.int64)
        self.domains = domains.astype(np.int64)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        return (
            torch.from_numpy(self.vib[idx]),
            torch.from_numpy(self.cur[idx]),
            int(self.labels[idx]),
            int(self.domains[idx]),
        )
