# NVIDIA Jetson Orin Nano Super Deployment (TensorRT 10.7)

1. Export ONNX models (`opset=17`) and stratified calibration/evaluation arrays on the workstation:

```bash
python scripts/export_stage5_orin_bundle.py
```

2. Transfer `deploy_orin/` (containing `onnx/`, `calib_eval_T1.npz`, and your TensorRT 10.7 benchmark script) to the Jetson Orin Nano Super.
3. Lock hardware clocks and run FP32 / FP16 / sensitivity-aware INT8 mixed-precision compilation:

```bash
# 25W MAXN_SUPER mode
sudo nvpmodel -m 2 && sudo jetson_clocks
# 15W mode
sudo nvpmodel -m 0 && sudo jetson_clocks
```

### Sensitivity-Aware INT8 Mixed-Precision Policy

- **INT8 (Entropy Calibrated on 512 source windows)**: Fused `RepConv1d`, `RepDSBlock1D`, and `Linear` layers.
- **FP16 Precision-Locked**: Normalization, `Reduce`, `Unary`, `ElementWise`, and `Softmax` operators inside `SignalQualityAndNorm` and `PG-RelGate` to preserve gating reliability under sensor dropout.
