from pathlib import Path
from typing import Dict
import numpy as np
from datasets.mcc5_dataset import MCC5Dataset, _load_npz_group

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_KAIST_CACHE = PROJECT_ROOT / "data_cache" / "KAIST_Load"

KAIST_TASKS: Dict[str, Dict] = {
    "K1_0_2_to_4": {
        "desc": "KAIST Cross-Load 0Nm+2Nm -> 4Nm (15-class, 4ch Vib + 1ch Cur)",
        "train_files": ["load_0Nm.npz", "load_2Nm.npz"],
        "test_files": ["load_4Nm.npz"],
        "num_classes": 15,
    },
    "K2_2_4_to_0": {
        "desc": "KAIST Cross-Load 2Nm+4Nm -> 0Nm (15-class, 4ch Vib + 1ch Cur)",
        "train_files": ["load_2Nm.npz", "load_4Nm.npz"],
        "test_files": ["load_0Nm.npz"],
        "num_classes": 15,
    },
    "K3_0_4_to_2": {
        "desc": "KAIST Cross-Load 0Nm+4Nm -> 2Nm (15-class, 4ch Vib + 1ch Cur)",
        "train_files": ["load_0Nm.npz", "load_4Nm.npz"],
        "test_files": ["load_2Nm.npz"],
        "num_classes": 15,
    },
}


def load_kaist_task_arrays(task_name: str, cache_dir: Path = DEFAULT_KAIST_CACHE):
    if task_name not in KAIST_TASKS:
        raise KeyError(f"未知 KAIST 任务: {task_name}，可选: {list(KAIST_TASKS.keys())}")
    spec = KAIST_TASKS[task_name]
    num_classes = spec["num_classes"]

    tr_vib, tr_cur, tr_y, tr_dom = _load_npz_group(cache_dir, spec["train_files"], num_classes, "train", val_start_pos=200)
    va_vib, va_cur, va_y, va_dom = _load_npz_group(cache_dir, spec["train_files"], num_classes, "val", val_start_pos=200)
    te_vib, te_cur, te_y, te_dom = _load_npz_group(cache_dir, spec["test_files"], num_classes, None)

    stats = {
        "vib_mean": tr_vib.mean(axis=(0, 2), keepdims=True).astype(np.float32),
        "vib_std": (tr_vib.std(axis=(0, 2), keepdims=True) + 1e-6).astype(np.float32),
        "cur_mean": tr_cur.mean(axis=(0, 2), keepdims=True).astype(np.float32),
        "cur_std": (tr_cur.std(axis=(0, 2), keepdims=True) + 1e-6).astype(np.float32),
    }

    return {
        "spec": spec,
        "num_classes": num_classes,
        "vib_in_ch": int(tr_vib.shape[1]),
        "cur_in_ch": int(tr_cur.shape[1]),
        "stats": stats,
        "train": (tr_vib, tr_cur, tr_y, tr_dom),
        "val": (va_vib, va_cur, va_y, va_dom),
        "test": (te_vib, te_cur, te_y, te_dom),
    }


KAISTDataset = MCC5Dataset
