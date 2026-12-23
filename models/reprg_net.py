import math
from typing import Dict, Optional, Sequence, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


def _fuse_conv_bn_1d(conv: nn.Conv1d, bn: nn.BatchNorm1d) -> Tuple[torch.Tensor, torch.Tensor]:
    """将 Conv1d + BatchNorm1d 数学等价融合为单层权重与偏置。"""
    w = conv.weight
    mean = bn.running_mean
    var = bn.running_var
    gamma = bn.weight
    beta = bn.bias
    eps = bn.eps

    std = torch.sqrt(var + eps)
    scale = (gamma / std).reshape(-1, 1, 1)
    w_fused = w * scale
    b_fused = beta - mean * (gamma / std)
    return w_fused, b_fused


def _fuse_identity_bn_1d(bn: nn.BatchNorm1d, channels: int, groups: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """将 Identity + BatchNorm1d 等价转换为 k=1 卷积核与偏置。"""
    in_per_group = channels // groups
    w = torch.zeros((channels, in_per_group, 1), device=bn.weight.device, dtype=bn.weight.dtype)
    for i in range(channels):
        w[i, i % in_per_group, 0] = 1.0
    std = torch.sqrt(bn.running_var + bn.eps)
    scale = (bn.weight / std).reshape(-1, 1, 1)
    w_fused = w * scale
    b_fused = bn.bias - bn.running_mean * (bn.weight / std)
    return w_fused, b_fused


class RepConv1d(nn.Module):
    """训练期多尺度并行卷积 (+可选 Identity)，部署期无损重参数化为单路标准 Conv1d。"""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_sizes: Sequence[int] = (7, 3, 1),
        stride: int = 1,
        groups: int = 1,
        use_act: bool = True,
    ):
        super().__init__()
        assert all(k % 2 == 1 for k in kernel_sizes), "RepConv1d 仅支持奇数卷积核"
        self.in_ch = in_ch
        self.out_ch = out_ch
        self.kernel_sizes = tuple(sorted(kernel_sizes, reverse=True))
        self.max_k = self.kernel_sizes[0]
        self.stride = stride
        self.groups = groups
        self.deploy = False

        self.branches = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(in_ch, out_ch, kernel_size=k, stride=stride, padding=k // 2, groups=groups, bias=False),
                nn.BatchNorm1d(out_ch),
            )
            for k in self.kernel_sizes
        ])
        self.id_bn = nn.BatchNorm1d(out_ch) if (in_ch == out_ch and stride == 1) else None
        self.act = nn.SiLU(inplace=True) if use_act else nn.Identity()
        self.fused_conv: Optional[nn.Conv1d] = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.deploy:
            return self.act(self.fused_conv(x))
        out = 0.0
        for branch in self.branches:
            out = out + branch(x)
        if self.id_bn is not None:
            out = out + self.id_bn(x)
        return self.act(out)

    def switch_to_deploy(self) -> None:
        if self.deploy:
            return
        w_total = None
        b_total = None
        for k, branch in zip(self.kernel_sizes, self.branches):
            w_b, b_b = _fuse_conv_bn_1d(branch[0], branch[1])
            pad = (self.max_k - k) // 2
            if pad > 0:
                w_b = F.pad(w_b, (pad, pad))
            w_total = w_b if w_total is None else (w_total + w_b)
            b_total = b_b if b_total is None else (b_total + b_b)

        if self.id_bn is not None:
            w_id, b_id = _fuse_identity_bn_1d(self.id_bn, self.out_ch, self.groups)
            pad = (self.max_k - 1) // 2
            if pad > 0:
                w_id = F.pad(w_id, (pad, pad))
            w_total = w_total + w_id
            b_total = b_total + b_id

        self.fused_conv = nn.Conv1d(
            self.in_ch,
            self.out_ch,
            kernel_size=self.max_k,
            stride=self.stride,
            padding=self.max_k // 2,
            groups=self.groups,
            bias=True,
        ).to(w_total.device, dtype=w_total.dtype)
        self.fused_conv.weight.data.copy_(w_total)
        self.fused_conv.bias.data.copy_(b_total)

        self.branches = None
        self.id_bn = None
        self.deploy = True


class RepDSBlock1D(nn.Module):
    """重参数化深度可分离 1D 卷积块（TensorRT 10.7 高效融合算子）。"""

    def __init__(self, in_ch: int, out_ch: int, kernel_sizes: Sequence[int] = (7, 3, 1), stride: int = 2):
        super().__init__()
        self.dw = RepConv1d(in_ch, in_ch, kernel_sizes=kernel_sizes, stride=stride, groups=in_ch, use_act=True)
        self.pw = RepConv1d(in_ch, out_ch, kernel_sizes=(1,), stride=1, groups=1, use_act=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pw(self.dw(x))


class RepAsymEncoder1D(nn.Module):
    """面向异构物理信号的重参数化非对称轻量化编码器。"""

    def __init__(
        self,
        in_ch: int = 3,
        base_ch: int = 24,
        stem_kernels: Sequence[int] = (31, 15, 7, 1),
        feat_dim: int = 128,
    ):
        super().__init__()
        self.stem = RepConv1d(in_ch, base_ch, kernel_sizes=stem_kernels, stride=4, groups=1, use_act=True)
        self.stage1 = RepConv1d(base_ch, base_ch * 2, kernel_sizes=(7, 3, 1), stride=2, groups=1, use_act=True)
        self.stage2 = RepConv1d(base_ch * 2, base_ch * 4, kernel_sizes=(7, 3, 1), stride=2, groups=1, use_act=True)
        self.stage3 = RepDSBlock1D(base_ch * 4, feat_dim, kernel_sizes=(7, 3, 1), stride=2)
        self.stage4 = RepDSBlock1D(feat_dim, feat_dim, kernel_sizes=(5, 3, 1), stride=1)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.out_dim = feat_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        return self.pool(x).flatten(1)


class SignalQualityAndNorm(nn.Module):
    """支持任意通道数 C：输出联合 RMS 归一化信号与 3*C 维物理信号质量描述子。"""

    def __init__(self, use_instance_norm: bool = True):
        super().__init__()
        self.use_instance_norm = use_instance_norm

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        mean = x.mean(dim=-1, keepdim=True)
        centered = x - mean

        ch_var = (centered * centered).mean(dim=-1, keepdim=True)
        ch_std = torch.sqrt(ch_var + 1e-8)

        joint_rms = torch.sqrt((centered * centered).mean(dim=(1, 2), keepdim=True) + 1e-8)
        x_norm = centered / (joint_rms + 1e-4)

        log_std = torch.log(ch_std.squeeze(-1) + 1e-4)
        x_ch_unit = centered / (ch_std + 1e-4)
        diff_ratio = torch.abs(x_ch_unit[:, :, 1:] - x_ch_unit[:, :, :-1]).mean(dim=-1)
        peak_ratio = torch.amax(torch.abs(x_ch_unit), dim=-1) * 0.1
        quality = torch.cat([log_std, diff_ratio, peak_ratio], dim=-1)  # (B, 3*C)

        x_out = x_norm if self.use_instance_norm else x
        return x_out, quality


class ReliabilityGatedFusion(nn.Module):
    """原型引导的物理-语义双驱可靠度门控融合 (PG-RelGate，支持可选熵底线惩罚 beta_ent)。"""

    def __init__(
        self,
        feat_dim: int,
        num_classes: int,
        qual_dim: int = 9,
        qual_dim_v: Optional[int] = None,
        qual_dim_c: Optional[int] = None,
        dropout: float = 0.2,
        use_proto_gate: bool = True,
        gamma_ood: float = 10.0,
        beta_ent: float = 0.0,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.log_c = math.log(num_classes)
        self.use_proto_gate = use_proto_gate
        self.gamma_ood = gamma_ood
        self.beta_ent = beta_ent

        qv_dim = qual_dim_v if qual_dim_v is not None else qual_dim
        qc_dim = qual_dim_c if qual_dim_c is not None else qual_dim

        if use_proto_gate:
            self.gate_v = nn.Sequential(
                nn.Linear(qv_dim, 24),
                nn.SiLU(inplace=True),
                nn.Linear(24, 1),
            )
            self.gate_c = nn.Sequential(
                nn.Linear(qc_dim, 24),
                nn.SiLU(inplace=True),
                nn.Linear(24, 1),
            )
            self.proto_v = nn.Parameter(torch.randn(num_classes, feat_dim) * 0.02)
            self.proto_c = nn.Parameter(torch.randn(num_classes, feat_dim) * 0.02)
            self.register_buffer("ref_sim_v", torch.tensor(0.80))
            self.register_buffer("ref_sim_c", torch.tensor(0.80))
        else:
            self.gate_v = nn.Sequential(
                nn.Linear(qv_dim + 3, 24),
                nn.SiLU(inplace=True),
                nn.Linear(24, 1),
            )
            self.gate_c = nn.Sequential(
                nn.Linear(qc_dim + 3, 24),
                nn.SiLU(inplace=True),
                nn.Linear(24, 1),
            )
            self.proto_v = None
            self.proto_c = None

        self.ln_v = nn.LayerNorm(feat_dim)
        self.ln_c = nn.LayerNorm(feat_dim)

        self.fusion_proj = nn.Sequential(
            nn.Linear(feat_dim * 2, feat_dim),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout),
        )
        self.fusion_cls = nn.Linear(feat_dim, num_classes)
        self.alpha_mix = nn.Parameter(torch.tensor(0.5))

    def _uncertainty_cues(self, logits: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        probs = F.softmax(logits, dim=-1)
        conf = probs.amax(dim=-1, keepdim=True)
        probs_t = F.softmax(logits * 0.5, dim=-1)
        ent = -(probs_t * torch.log(probs_t + 1e-7)).sum(dim=-1, keepdim=True) / self.log_c
        top2 = torch.topk(logits, k=2, dim=-1).values
        margin = torch.tanh((top2[:, 0:1] - top2[:, 1:2]) * 0.2)
        return conf, ent, margin

    def forward(
        self,
        f_v: torch.Tensor,
        f_c: torch.Tensor,
        logits_v: torch.Tensor,
        logits_c: torch.Tensor,
        q_v: torch.Tensor,
        q_c: torch.Tensor,
        clean_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        if self.use_proto_gate:
            g_phys_v = self.gate_v(q_v)
            g_phys_c = self.gate_c(q_c)

            z_v = F.normalize(f_v.detach(), dim=-1)
            z_c = F.normalize(f_c.detach(), dim=-1)
            p_v = F.normalize(self.proto_v.detach(), dim=-1)
            p_c = F.normalize(self.proto_c.detach(), dim=-1)

            s_v = torch.matmul(z_v, p_v.t()).amax(dim=-1, keepdim=True)
            s_c = torch.matmul(z_c, p_c.t()).amax(dim=-1, keepdim=True)

            if self.training and clean_mask is not None and clean_mask.any():
                with torch.no_grad():
                    self.ref_sim_v.lerp_(s_v[clean_mask].mean().to(self.ref_sim_v.dtype), 0.05)
                    self.ref_sim_c.lerp_(s_c[clean_mask].mean().to(self.ref_sim_c.dtype), 0.05)

            ood_v = torch.clamp(s_v - self.ref_sim_v, max=0.05)
            ood_c = torch.clamp(s_c - self.ref_sim_c, max=0.05)

            r_v = g_phys_v + self.gamma_ood * ood_v
            r_c = g_phys_c + self.gamma_ood * ood_c

            if self.beta_ent > 0.0:
                pv_t = F.softmax(logits_v.detach() * 0.5, dim=-1)
                pc_t = F.softmax(logits_c.detach() * 0.5, dim=-1)
                ent_v = -(pv_t * torch.log(pv_t + 1e-7)).sum(dim=-1, keepdim=True) / self.log_c
                ent_c = -(pc_t * torch.log(pc_t + 1e-7)).sum(dim=-1, keepdim=True) / self.log_c
                r_v = r_v - self.beta_ent * ent_v
                r_c = r_c - self.beta_ent * ent_c
        else:
            conf_v, ent_v, mar_v = self._uncertainty_cues(logits_v.detach())
            conf_c, ent_c, mar_c = self._uncertainty_cues(logits_c.detach())
            g_phys_v = self.gate_v(torch.cat([q_v, conf_v, ent_v, mar_v], dim=-1))
            g_phys_c = self.gate_c(torch.cat([q_c, conf_c, ent_c, mar_c], dim=-1))
            r_v, r_c = g_phys_v, g_phys_c
            s_v = f_v.new_zeros((f_v.size(0), 1))
            s_c = f_c.new_zeros((f_c.size(0), 1))

        weights = F.softmax(torch.cat([r_v, r_c], dim=-1), dim=-1)
        alpha_v = weights[:, 0:1]
        alpha_c = weights[:, 1:2]

        f_gated = torch.cat(
            [(2.0 * alpha_v) * self.ln_v(f_v), (2.0 * alpha_c) * self.ln_c(f_c)],
            dim=-1,
        )
        f_fused = self.fusion_proj(f_gated)
        logits_feat = self.fusion_cls(f_fused)

        mix = torch.sigmoid(self.alpha_mix)
        logits_dec = alpha_v * logits_v + alpha_c * logits_c
        logits_out = mix * logits_feat + (1.0 - mix) * logits_dec

        return {
            "logits": logits_out,
            "f_fused": f_fused,
            "weights": weights,
            "g_phys_v": g_phys_v,
            "g_phys_c": g_phys_c,
            "sim_v": s_v,
            "sim_c": s_c,
        }


class RepRGNet(nn.Module):
    """Reparameterized Prototype-Guided Reliability-Gated Multimodal Network (RepRG-Net v3)."""

    def __init__(
        self,
        num_classes: int,
        base_ch: int = 24,
        feat_dim: int = 128,
        vib_in_ch: int = 3,
        cur_in_ch: int = 3,
        use_instance_norm: bool = True,
        use_rel_gate: bool = True,
        use_proto_gate: bool = True,
        gamma_ood: float = 10.0,
        beta_ent: float = 0.0,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.vib_in_ch = vib_in_ch
        self.cur_in_ch = cur_in_ch
        self.use_rel_gate = use_rel_gate
        self.use_proto_gate = use_proto_gate and use_rel_gate

        self.vib_prep = SignalQualityAndNorm(use_instance_norm=use_instance_norm)
        self.cur_prep = SignalQualityAndNorm(use_instance_norm=use_instance_norm)

        self.vib_enc = RepAsymEncoder1D(in_ch=vib_in_ch, base_ch=base_ch, stem_kernels=(31, 15, 7, 1), feat_dim=feat_dim)
        self.cur_enc = RepAsymEncoder1D(in_ch=cur_in_ch, base_ch=base_ch, stem_kernels=(63, 31, 15, 1), feat_dim=feat_dim)

        self.head_v = nn.Sequential(nn.Dropout(dropout), nn.Linear(feat_dim, num_classes))
        self.head_c = nn.Sequential(nn.Dropout(dropout), nn.Linear(feat_dim, num_classes))

        if use_rel_gate:
            self.fusion = ReliabilityGatedFusion(
                feat_dim=feat_dim,
                num_classes=num_classes,
                qual_dim_v=vib_in_ch * 3,
                qual_dim_c=cur_in_ch * 3,
                dropout=dropout,
                use_proto_gate=use_proto_gate,
                gamma_ood=gamma_ood,
                beta_ent=beta_ent,
            )
        else:
            self.fusion = None
            self.concat_head = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(feat_dim * 2, num_classes),
            )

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

        logits_v = self.head_v(f_v)
        logits_c = self.head_c(f_c)

        if self.use_rel_gate:
            f_out = self.fusion(f_v, f_c, logits_v, logits_c, q_v, q_c, clean_mask=clean_mask)
            logits = f_out["logits"]
            f_fused = f_out["f_fused"]
            weights = f_out["weights"]
            g_phys_v = f_out["g_phys_v"]
            g_phys_c = f_out["g_phys_c"]
            sim_v = f_out["sim_v"]
            sim_c = f_out["sim_c"]
        else:
            f_fused = torch.cat([f_v, f_c], dim=-1)
            logits = self.concat_head(f_fused)
            weights = torch.full((vib.size(0), 2), 0.5, device=vib.device, dtype=vib.dtype)
            g_phys_v = vib.new_zeros((vib.size(0), 1))
            g_phys_c = vib.new_zeros((vib.size(0), 1))
            sim_v = vib.new_zeros((vib.size(0), 1))
            sim_c = vib.new_zeros((vib.size(0), 1))

        return {
            "logits": logits,
            "logits_v": logits_v,
            "logits_c": logits_c,
            "f_v": f_v,
            "f_c": f_c,
            "f_fused": f_fused,
            "weights": weights,
            "g_phys_v": g_phys_v,
            "g_phys_c": g_phys_c,
            "sim_v": sim_v,
            "sim_c": sim_c,
        }

    def forward(self, vib: torch.Tensor, cur: torch.Tensor) -> torch.Tensor:
        return self.forward_with_details(vib, cur, clean_mask=None)["logits"]

    def switch_to_deploy(self) -> None:
        self.eval()
        for m in self.modules():
            if isinstance(m, RepConv1d):
                m.switch_to_deploy()


class CrossDomainProtoAlignLoss(nn.Module):
    """全向量化训练期跨工况类原型对齐损失，支持直接绑定模型内部共享原型参数。"""

    def __init__(self, num_classes: int, feat_dim: int, max_domains: int = 8, temperature: float = 0.1, external_proto: bool = False):
        super().__init__()
        self.num_classes = num_classes
        self.max_domains = max_domains
        self.temperature = temperature
        self.prototypes = None if external_proto else nn.Parameter(torch.randn(num_classes, feat_dim) * 0.02)

    def forward(
        self,
        feat: torch.Tensor,
        labels: torch.Tensor,
        domains: torch.Tensor,
        prototypes: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        proto = prototypes if prototypes is not None else self.prototypes
        z = F.normalize(feat.float(), dim=-1)
        p = F.normalize(proto.float(), dim=-1)

        sim = torch.matmul(z, p.t()) / self.temperature
        loss_proto = F.cross_entropy(sim, labels)

        c_num, d_num = self.num_classes, self.max_domains
        cd_idx = labels * d_num + domains.clamp(0, d_num - 1)
        sums = torch.zeros((c_num * d_num, z.size(-1)), device=z.device, dtype=z.dtype)
        counts = torch.zeros(c_num * d_num, device=z.device, dtype=z.dtype)
        sums.index_add_(0, cd_idx, z)
        counts.index_add_(0, cd_idx, torch.ones_like(cd_idx, dtype=z.dtype))

        sums = sums.view(c_num, d_num, -1)
        counts = counts.view(c_num, d_num)
        valid = counts > 0

        dom_centers = F.normalize(sums / counts.clamp(min=1.0).unsqueeze(-1), dim=-1) * valid.unsqueeze(-1)
        multi_dom_cls = valid.sum(dim=1) >= 2
        cls_mean = F.normalize(dom_centers.sum(dim=1, keepdim=True), dim=-1)
        cos_align = (dom_centers * cls_mean).sum(dim=-1)

        active_mask = valid & multi_dom_cls.unsqueeze(1)
        n_active = active_mask.sum().clamp(min=1)
        loss_dom = ((1.0 - cos_align) * active_mask).sum() / n_active
        return loss_proto + 0.5 * loss_dom
