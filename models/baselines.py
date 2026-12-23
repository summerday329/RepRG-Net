import torch
import torch.nn as nn


class ResBlock1D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 2):
        super().__init__()
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size=5, stride=stride, padding=2, bias=False)
        self.bn1 = nn.BatchNorm1d(out_ch)
        self.act = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm1d(out_ch)

        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(out_ch),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.act(out + self.shortcut(x))


class SimpleResEncoder1D(nn.Module):
    """标准轻量 1D-ResNet 编码器（输入 C×2048 -> 输出 128 维特征）。"""

    def __init__(self, in_ch: int = 3, base_ch: int = 32):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(in_ch, base_ch, kernel_size=15, stride=4, padding=7, bias=False),
            nn.BatchNorm1d(base_ch),
            nn.ReLU(inplace=True),
        )
        self.stage1 = ResBlock1D(base_ch, base_ch * 2, stride=2)
        self.stage2 = ResBlock1D(base_ch * 2, base_ch * 4, stride=2)
        self.stage3 = ResBlock1D(base_ch * 4, base_ch * 4, stride=2)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.out_dim = base_ch * 4

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        return self.pool(x).flatten(1)


class MultimodalBaselineNet(nn.Module):
    def __init__(
        self,
        num_classes: int,
        mode: str = "concat",
        base_ch: int = 32,
        dropout: float = 0.2,
        vib_in_ch: int = 3,
        cur_in_ch: int = 3,
    ):
        super().__init__()
        assert mode in ("vib", "cur", "concat"), f"不支持的 mode: {mode}"
        self.mode = mode

        if mode in ("vib", "concat"):
            self.vib_enc = SimpleResEncoder1D(in_ch=vib_in_ch, base_ch=base_ch)
        if mode in ("cur", "concat"):
            self.cur_enc = SimpleResEncoder1D(in_ch=cur_in_ch, base_ch=base_ch)

        feat_dim = base_ch * 4 * (2 if mode == "concat" else 1)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(feat_dim, num_classes),
        )

    def forward(self, vib: torch.Tensor, cur: torch.Tensor) -> torch.Tensor:
        if self.mode == "vib":
            feat = self.vib_enc(vib)
        elif self.mode == "cur":
            feat = self.cur_enc(cur)
        else:
            feat = torch.cat([self.vib_enc(vib), self.cur_enc(cur)], dim=1)
        return self.head(feat)
