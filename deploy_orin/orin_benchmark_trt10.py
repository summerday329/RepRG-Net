import argparse
import json
import os
import re
import subprocess
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import tensorrt as trt
import torch

TRT_LOGGER = trt.Logger(trt.Logger.WARNING)

DEFAULT_MODELS = [
    "WDCNN_MM",
    "ResNet1D_MM",
    "MobileNet1D_MM",
    "SE_MMNet",
    "LateFusion_MM",
    "CrossAttn_MM",
    "RepRGNet_Unfused",
    "RepRGNet",
]


class TorchInt8Calibrator(trt.IInt8EntropyCalibrator2):


    def __init__(self, calib_vib: np.ndarray, calib_cur: np.ndarray, cache_file: Path, batch_size: int = 16):
        super().__init__()
        self.vib = np.ascontiguousarray(calib_vib, dtype=np.float32)
        self.cur = np.ascontiguousarray(calib_cur, dtype=np.float32)
        self.cache_file = cache_file
        self.batch_size = batch_size
        self.idx = 0
        self.n_total = len(self.vib)
        self.d_vib = torch.empty((batch_size,) + self.vib.shape[1:], dtype=torch.float32, device="cuda")
        self.d_cur = torch.empty((batch_size,) + self.cur.shape[1:], dtype=torch.float32, device="cuda")

    def get_batch_size(self) -> int:
        return self.batch_size

    def get_batch(self, names: List[str]):
        if self.idx + self.batch_size > self.n_total:
            return None
        v_batch = self.vib[self.idx : self.idx + self.batch_size]
        c_batch = self.cur[self.idx : self.idx + self.batch_size]
        self.idx += self.batch_size

        self.d_vib.copy_(torch.from_numpy(v_batch), non_blocking=False)
        self.d_cur.copy_(torch.from_numpy(c_batch), non_blocking=False)
        torch.cuda.synchronize()

        ptrs = []
        for n in names:
            if "vib" in n.lower():
                ptrs.append(int(self.d_vib.data_ptr()))
            else:
                ptrs.append(int(self.d_cur.data_ptr()))
        return ptrs

    def read_calibration_cache(self):
        if self.cache_file.exists():
            return self.cache_file.read_bytes()
        return None

    def write_calibration_cache(self, cache):
        self.cache_file.write_bytes(cache)


class TegrastatsPowerMonitor:


    def __init__(self, interval_ms: int = 150):
        self.interval_ms = interval_ms
        self.proc = None
        self.thread = None
        self.stop_flag = False
        self.vdd_in_mw: List[float] = []
        self.vdd_cg_mw: List[float] = []
        self.ram_used_mb: List[float] = []

    def _reader(self):
        assert self.proc is not None and self.proc.stdout is not None
        re_in = re.compile(r"VDD_IN\s+(\d+)mW")
        re_cg = re.compile(r"VDD_CPU_GPU_CV\s+(\d+)mW")
        re_ram = re.compile(r"RAM\s+(\d+)/(\d+)MB")
        for line in self.proc.stdout:
            if self.stop_flag:
                break
            m1 = re_in.search(line)
            if m1:
                self.vdd_in_mw.append(float(m1.group(1)))
            m2 = re_cg.search(line)
            if m2:
                self.vdd_cg_mw.append(float(m2.group(1)))
            m3 = re_ram.search(line)
            if m3:
                self.ram_used_mb.append(float(m3.group(1)))

    def start(self):
        self.stop_flag = False
        self.vdd_in_mw.clear()
        self.vdd_cg_mw.clear()
        self.ram_used_mb.clear()
        try:
            self.proc = subprocess.Popen(
                ["tegrastats", "--interval", str(self.interval_ms)],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                bufsize=1,
            )
            self.thread = threading.Thread(target=self._reader, daemon=True)
            self.thread.start()
        except FileNotFoundError:
            self.proc = None

    def stop(self) -> Dict[str, float]:
        self.stop_flag = True
        if self.proc is not None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        if self.thread is not None:
            self.thread.join(timeout=2.0)
        return {
            "vdd_in_w": float(np.mean(self.vdd_in_mw) / 1000.0) if self.vdd_in_mw else -1.0,
            "vdd_cg_w": float(np.mean(self.vdd_cg_mw) / 1000.0) if self.vdd_cg_mw else -1.0,
            "ram_mb": float(np.mean(self.ram_used_mb)) if self.ram_used_mb else -1.0,
            "n_samples": len(self.vdd_in_mw),
        }


def get_power_mode_str() -> str:
    try:
        out = subprocess.check_output(["nvpmodel", "-q"], text=True, stderr=subprocess.DEVNULL)
        lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
        return " | ".join(lines[:2])
    except Exception:
        return "Unknown (run nvpmodel -q to check)"


def build_trt10_engine(
    onnx_path: Path,
    engine_path: Path,
    precision: str,
    calib_vib: Optional[np.ndarray] = None,
    calib_cur: Optional[np.ndarray] = None,
    calib_cache: Optional[Path] = None,
    max_batch: int = 32,
) -> Path:
    """使用 TensorRT 10.7 原生 API 编译 FP32 / FP16 / INT8_Mixed 引擎。"""
    if engine_path.exists():
        return engine_path

    builder = trt.Builder(TRT_LOGGER)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, TRT_LOGGER)

    if not parser.parse_from_file(str(onnx_path)):
        errs = "\n".join(str(parser.get_error(i)) for i in range(parser.num_errors))
        raise RuntimeError(f"ONNX 解析失败 ({onnx_path.name}):\n{errs}")

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)  # 1 GB

    profile = builder.create_optimization_profile()
    profile.set_shape("vib", (1, 3, 2048), (1, 3, 2048), (max_batch, 3, 2048))
    profile.set_shape("cur", (1, 3, 2048), (1, 3, 2048), (max_batch, 3, 2048))
    config.add_optimization_profile(profile)

    calibrator = None
    if precision == "FP16":
        config.set_flag(trt.BuilderFlag.FP16)
    elif precision == "INT8_Mixed":
        config.set_flag(trt.BuilderFlag.INT8)
        config.set_flag(trt.BuilderFlag.FP16)
        config.set_flag(trt.BuilderFlag.PREFER_PRECISION_CONSTRAINTS)

        # 混合精度策略：Conv / MatrixMultiply 允许 INT8 加速，统计/归一化/门控非线性层强制保留 FP16 防失真
        sensitive_types = {
            trt.LayerType.SOFTMAX,
            trt.LayerType.NORMALIZATION,
            trt.LayerType.REDUCE,
            trt.LayerType.UNARY,
            trt.LayerType.ELEMENTWISE,
        }
        for i in range(network.num_layers):
            layer = network.get_layer(i)
            if layer.type in sensitive_types:
                if layer.num_outputs > 0 and layer.get_output(0).dtype in (trt.DataType.FLOAT, trt.DataType.HALF):
                    layer.precision = trt.DataType.HALF

        calib_profile = builder.create_optimization_profile()
        calib_profile.set_shape("vib", (16, 3, 2048), (16, 3, 2048), (16, 3, 2048))
        calib_profile.set_shape("cur", (16, 3, 2048), (16, 3, 2048), (16, 3, 2048))
        config.set_calibration_profile(calib_profile)

        assert calib_vib is not None and calib_cur is not None and calib_cache is not None
        calibrator = TorchInt8Calibrator(calib_vib, calib_cur, calib_cache, batch_size=16)
        config.int8_calibrator = calibrator

    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError(f"TensorRT 引擎构建失败: {onnx_path.name} ({precision})")

    engine_path.parent.mkdir(parents=True, exist_ok=True)
    engine_path.write_bytes(serialized)
    return engine_path


class TRT10Runner:
    """TensorRT 10.7 execute_async_v3 零拷贝推理封装。"""

    def __init__(self, engine_path: Path):
        self.runtime = trt.Runtime(TRT_LOGGER)
        self.engine = self.runtime.deserialize_cuda_engine(engine_path.read_bytes())
        self.context = self.engine.create_execution_context()
        self.stream = torch.cuda.Stream()
        self.out_name = None
        for i in range(self.engine.num_io_tensors):
            n = self.engine.get_tensor_name(i)
            if self.engine.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT:
                self.out_name = n
        assert self.out_name is not None

    def infer_batch(self, vib_gpu: torch.Tensor, cur_gpu: torch.Tensor) -> torch.Tensor:
        with torch.cuda.stream(self.stream):
            self.context.set_input_shape("vib", tuple(vib_gpu.shape))
            self.context.set_input_shape("cur", tuple(cur_gpu.shape))
            out_shape = tuple(self.context.get_tensor_shape(self.out_name))
            out_gpu = torch.empty(out_shape, dtype=torch.float32, device="cuda")

            self.context.set_tensor_address("vib", int(vib_gpu.data_ptr()))
            self.context.set_tensor_address("cur", int(cur_gpu.data_ptr()))
            self.context.set_tensor_address(self.out_name, int(out_gpu.data_ptr()))
            self.context.execute_async_v3(self.stream.cuda_stream)
        self.stream.synchronize()
        return out_gpu

    def eval_accuracy(self, vib: np.ndarray, cur: np.ndarray, y: np.ndarray, batch_size: int = 32) -> float:
        preds = []
        for i in range(0, len(y), batch_size):
            vb = torch.from_numpy(np.ascontiguousarray(vib[i : i + batch_size])).cuda()
            cb = torch.from_numpy(np.ascontiguousarray(cur[i : i + batch_size])).cuda()
            out = self.infer_batch(vb, cb)
            preds.append(out.argmax(dim=1).cpu().numpy())
        y_pred = np.concatenate(preds)
        return float((y_pred == y).mean() * 100.0)

    def benchmark_latency_and_power(
        self,
        batch_size: int = 1,
        warmup: int = 100,
        iters: int = 1000,
        power_sec: float = 5.0,
    ) -> Dict[str, float]:
        vb = torch.randn((batch_size, 3, 2048), dtype=torch.float32, device="cuda")
        cb = torch.randn((batch_size, 3, 2048), dtype=torch.float32, device="cuda")

        with torch.cuda.stream(self.stream):
            self.context.set_input_shape("vib", tuple(vb.shape))
            self.context.set_input_shape("cur", tuple(cb.shape))
            out_shape = tuple(self.context.get_tensor_shape(self.out_name))
            out_gpu = torch.empty(out_shape, dtype=torch.float32, device="cuda")
            self.context.set_tensor_address("vib", int(vb.data_ptr()))
            self.context.set_tensor_address("cur", int(cb.data_ptr()))
            self.context.set_tensor_address(self.out_name, int(out_gpu.data_ptr()))

            # 1. Warmup
            for _ in range(warmup):
                self.context.execute_async_v3(self.stream.cuda_stream)
        self.stream.synchronize()

        # 2. 精确逐次 CUDA Event 延迟统计
        times_ms = np.empty(iters, dtype=np.float64)
        ev_start = torch.cuda.Event(enable_timing=True)
        ev_end = torch.cuda.Event(enable_timing=True)
        with torch.cuda.stream(self.stream):
            for i in range(iters):
                ev_start.record(self.stream)
                self.context.execute_async_v3(self.stream.cuda_stream)
                ev_end.record(self.stream)
                ev_end.synchronize()
                times_ms[i] = ev_start.elapsed_time(ev_end)

        # 3. 持续满载推理 + tegrastats 功耗采集
        mon = TegrastatsPowerMonitor(interval_ms=150)
        mon.start()
        t0 = time.perf_counter()
        n_steps = 0
        with torch.cuda.stream(self.stream):
            while time.perf_counter() - t0 < power_sec:
                for _ in range(20):
                    self.context.execute_async_v3(self.stream.cuda_stream)
                    n_steps += 1
                self.stream.synchronize()
        elapsed = time.perf_counter() - t0
        pwr = mon.stop()

        mean_ms = float(np.mean(times_ms))
        p50_ms = float(np.percentile(times_ms, 50))
        p95_ms = float(np.percentile(times_ms, 95))
        p99_ms = float(np.percentile(times_ms, 99))
        throughput = (n_steps * batch_size) / elapsed
        vdd_in_w = pwr["vdd_in_w"]
        eff_spj = (throughput / vdd_in_w) if vdd_in_w > 0 else -1.0

        return {
            "mean_ms": mean_ms,
            "p50_ms": p50_ms,
            "p95_ms": p95_ms,
            "p99_ms": p99_ms,
            "throughput": throughput,
            "vdd_in_w": vdd_in_w,
            "vdd_cg_w": pwr["vdd_cg_w"],
            "eff_samples_per_j": eff_spj,
        }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle_dir", type=str, default=".")
    parser.add_argument("--tag", type=str, default="25W_MAXN")
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--iters_b1", type=int, default=1000)
    parser.add_argument("--iters_b16", type=int, default=400)
    parser.add_argument("--power_sec", type=float, default=5.0)
    parser.add_argument("--rebuild", action="store_true")
    args = parser.parse_args()

    bundle_dir = Path(args.bundle_dir).resolve()
    onnx_dir = bundle_dir / "onnx"
    engine_dir = bundle_dir / "engines"
    engine_dir.mkdir(parents=True, exist_ok=True)

    data = np.load(bundle_dir / "calib_eval_T1.npz")
    calib_vib, calib_cur = data["calib_vib"], data["calib_cur"]
    ev_clean_v, ev_clean_c, ev_y = data["eval_clean_vib"], data["eval_clean_cur"], data["eval_y"]
    ev_dead_v, ev_dead_c = data["eval_dead_vib"], data["eval_dead_cur"]

    pt_ref = json.loads((bundle_dir / "pt_ref_metrics.json").read_text(encoding="utf-8"))
    pwr_mode = get_power_mode_str()

    print(f"=== Orin Nano Super TensorRT {trt.__version__} 真机评测 ===")
    print(f"功耗模式: {pwr_mode} | 标签: {args.tag}")
    print(f"PyTorch: {torch.__version__} | CUDA GPU: {torch.cuda.get_device_name(0)}")

    # 采集 3 秒空载功耗作为对照
    idle_mon = TegrastatsPowerMonitor(interval_ms=200)
    idle_mon.start()
    time.sleep(3.0)
    idle_pwr = idle_mon.stop()
    print(f"系统空载基准功耗: VDD_IN={idle_pwr['vdd_in_w']:.2f}W, VDD_CPU_GPU_CV={idle_pwr['vdd_cg_w']:.2f}W\n")

    records = []
    for model_name in args.models:
        onnx_path = onnx_dir / f"{model_name}.onnx"
        if not onnx_path.exists():
            print(f"[跳过] 未找到 {onnx_path}")
            continue

        # 全部模型测 FP32 + FP16；RepRGNet 额外测 INT8_Mixed
        precisions = ["FP32", "FP16", "INT8_Mixed"] if model_name == "RepRGNet" else ["FP32", "FP16"]

        for prec in precisions:
            eng_path = engine_dir / f"{model_name}_{prec}.engine"
            cal_cache = engine_dir / f"{model_name}_int8.cache"
            if args.rebuild and eng_path.exists():
                eng_path.unlink()

            t_build = time.perf_counter()
            build_trt10_engine(
                onnx_path=onnx_path,
                engine_path=eng_path,
                precision=prec,
                calib_vib=calib_vib,
                calib_cur=calib_cur,
                calib_cache=cal_cache,
                max_batch=32,
            )
            build_sec = time.perf_counter() - t_build
            eng_mb = eng_path.stat().st_size / (1024 * 1024)

            runner = TRT10Runner(eng_path)
            acc_clean = runner.eval_accuracy(ev_clean_v, ev_clean_c, ev_y, batch_size=32)
            acc_dead = runner.eval_accuracy(ev_dead_v, ev_dead_c, ev_y, batch_size=32)

            b1 = runner.benchmark_latency_and_power(batch_size=1, warmup=100, iters=args.iters_b1, power_sec=args.power_sec)
            b16 = runner.benchmark_latency_and_power(batch_size=16, warmup=50, iters=args.iters_b16, power_sec=args.power_sec)

            ref = pt_ref.get(model_name, {})
            d_clean = acc_clean - ref.get("pt_clean_acc", acc_clean)
            d_dead = acc_dead - ref.get("pt_vibdead_acc", acc_dead)

            rec = {
                "model": model_name,
                "precision": prec,
                "params_k": ref.get("params_k", -1),
                "engine_mb": round(eng_mb, 2),
                "build_sec": round(build_sec, 1),
                "trt_clean_acc": round(acc_clean, 2),
                "delta_clean": round(d_clean, 2),
                "trt_vibdead_acc": round(acc_dead, 2),
                "delta_dead": round(d_dead, 2),
                "b1_mean_ms": round(b1["mean_ms"], 3),
                "b1_p99_ms": round(b1["p99_ms"], 3),
                "b1_sps": round(b1["throughput"], 1),
                "b1_vdd_in_w": round(b1["vdd_in_w"], 2),
                "b16_sps": round(b16["throughput"], 1),
                "b16_vdd_in_w": round(b16["vdd_in_w"], 2),
                "b16_eff_spj": round(b16["eff_samples_per_j"], 1),
            }
            records.append(rec)
            print(
                f"  [{model_name:16s} | {prec:10s}] Eng={eng_mb:5.2f}MB | "
                f"Clean={acc_clean:6.2f}% ({d_clean:+.2f}%) | Dead={acc_dead:6.2f}% ({d_dead:+.2f}%) | "
                f"B1={b1['mean_ms']:.3f}ms (P99={b1['p99_ms']:.3f}ms) | "
                f"B16={b16['throughput']:.1f} smp/s @ {b16['vdd_in_w']:.2f}W ({b16['eff_samples_per_j']:.1f} smp/J)"
            )

            del runner
            torch.cuda.empty_cache()

    # 保存 JSON 与 Markdown 汇总报告
    out_json = bundle_dir / f"orin_trt10_results_{args.tag}.json"
    out_md = bundle_dir / f"orin_trt10_report_{args.tag}.md"
    out_json.write_text(
        json.dumps({"power_mode": pwr_mode, "idle_power": idle_pwr, "trt_version": trt.__version__, "records": records}, indent=2),
        encoding="utf-8",
    )

    lines = [
        f"# Orin Nano Super TensorRT {trt.__version__} 真机部署评测报告 ({args.tag})",
        "",
        f"- **功耗模式**：`{pwr_mode}`",
        f"- **系统空载功耗**：`VDD_IN = {idle_pwr['vdd_in_w']:.2f} W`，`VDD_CPU_GPU_CV = {idle_pwr['vdd_cg_w']:.2f} W`",
        f"- **GPU**：`{torch.cuda.get_device_name(0)}` | **PyTorch**：`{torch.__version__}`",
        "",
        "## 全模型真机精度、延迟与能效对照表 (MCC5 T1_20to40, 24-class)",
        "",
        "| 模型 | 精度 | 参数量 | 引擎体积 | Clean Acc (ΔPT) | Vib_Dead Acc (ΔPT) | B1 延迟 Mean / P99 (ms) | B1 吞吐 (smp/s) | B16 吞吐 (smp/s) | B16 功耗 (W) | 能效比 (smp/J) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in records:
        lines.append(
            f"| {r['model']} | {r['precision']} | {r['params_k']:.1f}K | {r['engine_mb']:.2f} MB | "
            f"{r['trt_clean_acc']:.2f}% ({r['delta_clean']:+.2f}%) | "
            f"{r['trt_vibdead_acc']:.2f}% ({r['delta_dead']:+.2f}%) | "
            f"{r['b1_mean_ms']:.3f} / {r['b1_p99_ms']:.3f} | {r['b1_sps']:.1f} | "
            f"{r['b16_sps']:.1f} | {r['b16_vdd_in_w']:.2f} | {r['b16_eff_spj']:.1f} |"
        )
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n评测完成！报告已保存至:\n  - {out_md}\n  - {out_json}")


if __name__ == "__main__":
    main()
