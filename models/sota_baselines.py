import torch
import torch.nn as nn
from models.baselines import MultimodalBaselineNet, SimpleResEncoder1D


class WDCNNEncoder1D(nn.Module):
    def __init__(self, in_ch: int = 3, feat_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_ch, 16, kernel_size=64, stride=8, padding=28, bias=False),
            nn.BatchNorm1d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2),
            nn.Conv1d(16, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 64, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2),
            nn.Conv1d(64, 64, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2),
            nn.Conv1d(64, feat_dim, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm1d(feat_dim),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool1d(1),
        )
        self.out_dim = feat_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).flatten(1)


class WDCNN_MM(nn.Module):
    def __init__(self, num_classes: int, feat_dim: int = 128, dropout: float = 0.2, vib_in_ch: int = 3, cur_in_ch: int = 3):
        super().__init__()
        self.vib_enc = WDCNNEncoder1D(vib_in_ch, feat_dim)
        self.cur_enc = WDCNNEncoder1D(cur_in_ch, feat_dim)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(feat_dim * 2, num_classes))

    def forward(self, vib: torch.Tensor, cur: torch.Tensor) -> torch.Tensor:
        return self.head(torch.cat([self.vib_enc(vib), self.cur_enc(cur)], dim=1))


class InvertedResidual1D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int, expand_ratio: int = 2, kernel_size: int = 5):
        super().__init__()
        mid_ch = in_ch * expand_ratio
        self.use_res = (stride == 1 and in_ch == out_ch)
        self.block = nn.Sequential(
            nn.Conv1d(in_ch, mid_ch, kernel_size=1, bias=False),
            nn.BatchNorm1d(mid_ch),
            nn.SiLU(inplace=True),
            nn.Conv1d(mid_ch, mid_ch, kernel_size=kernel_size, stride=stride, padding=kernel_size // 2, groups=mid_ch, bias=False),
            nn.BatchNorm1d(mid_ch),
            nn.SiLU(inplace=True),
            nn.Conv1d(mid_ch, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm1d(out_ch),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.block(x)
        return x + out if self.use_res else out


class MobileEncoder1D(nn.Module):
    def __init__(self, in_ch: int = 3, feat_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_ch, 24, kernel_size=15, stride=4, padding=7, bias=False),
            nn.BatchNorm1d(24),
            nn.SiLU(inplace=True),
            InvertedResidual1D(24, 32, stride=2, expand_ratio=2, kernel_size=5),
            InvertedResidual1D(32, 64, stride=2, expand_ratio=2, kernel_size=5),
            InvertedResidual1D(64, 96, stride=2, expand_ratio=2, kernel_size=5),
            InvertedResidual1D(96, feat_dim, stride=2, expand_ratio=2, kernel_size=3),
            nn.AdaptiveAvgPool1d(1),
        )
        self.out_dim = feat_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).flatten(1)


class MobileNet1D_MM(nn.Module):
    def __init__(self, num_classes: int, feat_dim: int = 128, dropout: float = 0.2, vib_in_ch: int = 3, cur_in_ch: int = 3):
        super().__init__()
        self.vib_enc = MobileEncoder1D(vib_in_ch, feat_dim)
        self.cur_enc = MobileEncoder1D(cur_in_ch, feat_dim)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(feat_dim * 2, num_classes))

    def forward(self, vib: torch.Tensor, cur: torch.Tensor) -> torch.Tensor:
        return self.head(torch.cat([self.vib_enc(vib), self.cur_enc(cur)], dim=1))


class SE_MMNet(nn.Module):
    def __init__(self, num_classes: int, base_ch: int = 32, dropout: float = 0.2, vib_in_ch: int = 3, cur_in_ch: int = 3):
        super().__init__()
        self.vib_enc = SimpleResEncoder1D(vib_in_ch, base_ch=base_ch)
        self.cur_enc = SimpleResEncoder1D(cur_in_ch, base_ch=base_ch)
        dim = base_ch * 4 * 2
        self.se = nn.Sequential(
            nn.Linear(dim, dim // 4),
            nn.ReLU(inplace=True),
            nn.Linear(dim // 4, dim),
            nn.Sigmoid(),
        )
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(dim, num_classes),
        )

    def forward(self, vib: torch.Tensor, cur: torch.Tensor) -> torch.Tensor:
        f = torch.cat([self.vib_enc(vib), self.cur_enc(cur)], dim=1)
        f = f * self.se(f)
        return self.head(f)


class LateFusion_MM(nn.Module):
    def __init__(self, num_classes: int, base_ch: int = 32, dropout: float = 0.2, vib_in_ch: int = 3, cur_in_ch: int = 3):
        super().__init__()
        self.vib_enc = SimpleResEncoder1D(vib_in_ch, base_ch=base_ch)
        self.cur_enc = SimpleResEncoder1D(cur_in_ch, base_ch=base_ch)
        dim = base_ch * 4
        self.head_v = nn.Sequential(nn.Dropout(dropout), nn.Linear(dim, num_classes))
        self.head_c = nn.Sequential(nn.Dropout(dropout), nn.Linear(dim, num_classes))

    def forward_branches(self, vib: torch.Tensor, cur: torch.Tensor):
        lv = self.head_v(self.vib_enc(vib))
        lc = self.head_c(self.cur_enc(cur))
        return 0.5 * (lv + lc), lv, lc

    def forward(self, vib: torch.Tensor, cur: torch.Tensor) -> torch.Tensor:
        logits, _, _ = self.forward_branches(vib, cur)
        return logits


class TokenEncoder1D(nn.Module):
    def __init__(self, in_ch: int = 3, d_model: int = 128):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(in_ch, 32, kernel_size=15, stride=4, padding=7, bias=False),
            nn.BatchNorm1d(32),
            nn.GELU(),
            nn.Conv1d(32, 64, kernel_size=7, stride=4, padding=3, bias=False),
            nn.BatchNorm1d(64),
            nn.GELU(),
            nn.Conv1d(64, d_model, kernel_size=5, stride=4, padding=2, bias=False),
            nn.BatchNorm1d(d_model),
            nn.GELU(),
        )
        self.pos_emb = nn.Parameter(torch.zeros(1, 32, d_model))
        nn.init.trunc_normal_(self.pos_emb, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x).transpose(1, 2) + self.pos_emb


class CrossAttn_MM(nn.Module):
    def __init__(self, num_classes: int, d_model: int = 128, num_heads: int = 4, dropout: float = 0.2, vib_in_ch: int = 3, cur_in_ch: int = 3):
        super().__init__()
        self.vib_tok = TokenEncoder1D(vib_in_ch, d_model)
        self.cur_tok = TokenEncoder1D(cur_in_ch, d_model)

        self.attn_v2c = nn.MultiheadAttention(d_model, num_heads, dropout=0.1, batch_first=True)
        self.attn_c2v = nn.MultiheadAttention(d_model, num_heads, dropout=0.1, batch_first=True)

        self.norm_v1 = nn.LayerNorm(d_model)
        self.norm_c1 = nn.LayerNorm(d_model)
        self.ffn_v = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(d_model * 2, d_model),
        )
        self.ffn_c = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(d_model * 2, d_model),
        )
        self.norm_v2 = nn.LayerNorm(d_model)
        self.norm_c2 = nn.LayerNorm(d_model)

        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, num_classes),
        )

    def forward(self, vib: torch.Tensor, cur: torch.Tensor) -> torch.Tensor:
        tv = self.vib_tok(vib)
        tc = self.cur_tok(cur)

        v_att, _ = self.attn_v2c(tv, tc, tc, need_weights=False)
        c_att, _ = self.attn_c2v(tc, tv, tv, need_weights=False)

        tv = self.norm_v1(tv + v_att)
        tc = self.norm_c1(tc + c_att)

        tv = self.norm_v2(tv + self.ffn_v(tv))
        tc = self.norm_c2(tc + self.ffn_c(tc))

        feat = torch.cat([tv.mean(dim=1), tc.mean(dim=1)], dim=1)
        return self.head(feat)


def build_sota_baseline(model_name: str, num_classes: int, vib_in_ch: int = 3, cur_in_ch: int = 3) -> nn.Module:
    if model_name == "WDCNN_MM":
        return WDCNN_MM(num_classes=num_classes, vib_in_ch=vib_in_ch, cur_in_ch=cur_in_ch)
    if model_name == "ResNet1D_MM":
        return MultimodalBaselineNet(num_classes=num_classes, mode="concat", base_ch=32, dropout=0.2, vib_in_ch=vib_in_ch, cur_in_ch=cur_in_ch)
    if model_name == "MobileNet1D_MM":
        return MobileNet1D_MM(num_classes=num_classes, vib_in_ch=vib_in_ch, cur_in_ch=cur_in_ch)
    if model_name == "SE_MMNet":
        return SE_MMNet(num_classes=num_classes, vib_in_ch=vib_in_ch, cur_in_ch=cur_in_ch)
    if model_name == "LateFusion_MM":
        return LateFusion_MM(num_classes=num_classes, vib_in_ch=vib_in_ch, cur_in_ch=cur_in_ch)
    if model_name in ("CrossAttn_MM", "CrossAttn_MM_Aug"):
        return CrossAttn_MM(num_classes=num_classes, vib_in_ch=vib_in_ch, cur_in_ch=cur_in_ch)
    raise KeyError(f"未知对比模型: {model_name}")
