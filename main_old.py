import torch
import torch.nn as nn
import torch.nn.functional as F
import scipy.signal

# =========================================================
# CAB：Channel Attention Block（通道注意力模块）
# - 可选通道对齐(1x1卷积) + Avg/Max 池化的两支 MLP(共享) → Sigmoid
# - 输出为对齐后的特征与通道权重逐通道相乘
# 输入/输出形状：x ∈ (B, C, T) → (B, C, T)
# =========================================================
class CAB(nn.Module):
    def __init__(self, in_channels, out_channels=None, ratio=16, activation='relu'):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels if out_channels else in_channels

        # 若通道数不一致，先用 1x1 卷积做通道对齐
        if self.in_channels != self.out_channels:
            self.channel_align = nn.Sequential(
                nn.Conv1d(self.in_channels, self.out_channels, 1),
                nn.BatchNorm1d(self.out_channels),
                nn.ReLU()
            )
        else:
            self.channel_align = nn.Identity()

        # 通道压缩比（SE 思想）
        self.reduced_channels = max(1, self.out_channels // ratio)
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.max_pool = nn.AdaptiveMaxPool1d(1)

        # 共享的两层 1x1 “全连接”实现（Conv1d kernel=1）
        self.fc1 = nn.Conv1d(self.out_channels, self.reduced_channels, 1)
        self.fc2 = nn.Conv1d(self.reduced_channels, self.out_channels, 1)

        self.activation = nn.ReLU()
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # (B,C,T) → (B,C,T)
        aligned_x = self.channel_align(x)

        # 平均池化/最大池化两支通道注意力
        avg_out = self.fc2(self.activation(self.fc1(self.avg_pool(aligned_x))))
        max_out = self.fc2(self.activation(self.fc1(self.max_pool(aligned_x))))

        # 通道权重
        channel_weights = self.sigmoid(avg_out + max_out)
        return aligned_x * channel_weights


# =========================================================
# LDC：Learnable Difference Convolution（可学习差分卷积）
# - 在标准 1D 卷积核上叠加可学习“中心抑制”掩码，抑制核中心对输出的贡献
# - 旨在强调局部差分信息（弱化直流/缓慢变化成分）
# 输入/输出形状：x ∈ (B, Cin, T) → (B, Cout, T)
# 约束：kernel_size 必须为奇数
# =========================================================
class LDC(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1,
                 padding=1, dilation=1, groups=1, bias=False):
        super().__init__()
        assert kernel_size % 2 == 1, "Kernel size must be odd"

        # 中心位置掩码（1 在中心，0 在其他）
        self.register_buffer('center_mask', torch.zeros(kernel_size))
        self.center_mask[kernel_size // 2] = 1.0

        # 基础卷积
        self.conv = nn.Conv1d(
            in_channels, out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=((kernel_size - 1) // 2) * dilation,
            dilation=dilation,
            groups=groups,
            bias=bias
        )

        # 基础掩码（固定为1），通道级可学习系数、全局门控系数
        self.base_mask = nn.Parameter(torch.ones(self.conv.weight.shape), requires_grad=False)
        self.learnable_mask = nn.Parameter(torch.ones(out_channels), requires_grad=True)   # per-output-channel
        self.learnable_theta = nn.Parameter(torch.ones(1) * 0.5, requires_grad=True)      # global gate

    def forward(self, x):
        # 形状检查
        assert x.dim() == 3, f"输入维度应为(B,C,T)，实际为{x.shape}"

        # 约束参数范围到 [0,1]
        masked_theta = torch.clamp(self.learnable_theta, 0, 1)
        masked_weights = torch.clamp(self.learnable_mask, 0, 1)

        # 核权重在时间维上的和：用于生成中心抑制强度
        weight_sum = self.conv.weight.sum(dim=2)  # (Cout, Cin)

        # 构造掩码：对核中心位置按权重和进行“差分抑制”
        mask = (self.base_mask
                - masked_theta
                * masked_weights[:, None, None]
                * self.center_mask[None, None, :]
                * weight_sum[:, :, None])

        # 用“被掩码”的卷积核做卷积
        conv_out = F.conv1d(
            x,
            self.conv.weight * mask,
            self.conv.bias,
            stride=self.conv.stride,
            padding=self.conv.padding,
            dilation=self.conv.dilation,
            groups=self.conv.groups
        )
        return conv_out


# =========================================================
# TCNBlock：多分支多尺度 TCN（以 LDC 为特征提取器）
# - kernel_config：{分支名: (kernel_size, dilation, groups)}
# - 融合模式：'add' / 'concat' / 'attn'（通道注意力加权分支）
# - 残差连接 + 对齐卷积
# 输入/输出：x ∈ (B, Cin, T) → (B, Cout, T)
# =========================================================
class TCNBlock(nn.Module):
    def __init__(self,
                 in_channels: int,
                 out_channels: int,
                 kernel_config: dict = {
                     'small': (3, 1, 2),   # (k, d, g)
                     'medium': (5, 2, 2),
                     'large': (7, 4, 4)
                 },
                 fusion_mode: str = 'attn',
                 ratio: int = 4,
                 activation: str = 'relu'):
        super().__init__()
        self.fusion_mode = fusion_mode
        self.num_branches = len(kernel_config)
        self.kernel_config = kernel_config

        # ----- 多尺度 LDC 分支 -----
        self.ldc_branches = nn.ModuleDict()
        for name, (k, d, g) in kernel_config.items():
            assert out_channels % g == 0, f"输出通道必须能被 {name} 分支的分组数 g={g} 整除"
            self.ldc_branches[name] = nn.Sequential(
                LDC(in_channels, out_channels // g, kernel_size=k, dilation=d, groups=g),
                nn.GroupNorm(num_groups=g, num_channels=out_channels // g),
                self._get_activation(activation)
            )

        # ----- 分支融合 -----
        if fusion_mode == 'add':
            self.fusion_layer = None
        elif fusion_mode == 'concat':
            self.fusion_layer = nn.Sequential(
                nn.Conv1d(out_channels * self.num_branches, out_channels, 1),
                nn.BatchNorm1d(out_channels),
                self._get_activation(activation)
            )
        elif fusion_mode == 'attn':
            # 对“初步融合特征”做通道注意力，生成各分支的权重
            self.fusion_layer = nn.Sequential(
                nn.Conv1d(out_channels, out_channels // ratio, 1),
                self._get_activation(activation),
                nn.Conv1d(out_channels // ratio, self.num_branches, 1),
                nn.Softmax(dim=1)
            )
        else:
            raise ValueError(f"不支持的融合模式: {fusion_mode}")

        # 残差分支（通道不一致时做 1x1 对齐）
        self.residual_conv = nn.Conv1d(in_channels, out_channels, 1) \
            if in_channels != out_channels else nn.Identity()

        # 时序对齐微调（3x1）
        self.align_conv = nn.Conv1d(out_channels, out_channels, kernel_size=3, padding=1)

    def _get_activation(self, name: str) -> nn.Module:
        activations = {
            'relu': nn.ReLU(inplace=True),
            'leakyrelu': nn.LeakyReLU(0.1, inplace=True),
            'gelu': nn.GELU(),
            'silu': nn.SiLU()
        }
        return activations[name.lower()]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, T = x.shape
        # 形状约束：输入通道必须能被各分支分组数整除
        for name, branch in self.ldc_branches.items():
            _, _, g = self.kernel_config[name]
            assert C % g == 0, f"输入通道 {C} 必须能被分组数 g={g} 整除"

        # 1) 多尺度特征
        branch_outputs = []
        for name, branch in self.ldc_branches.items():
            out = branch(x)                     # (B, Cout/g, T)
            k, d, g = self.kernel_config[name]
            out = out.repeat_interleave(g, dim=1)  # 还原到 (B, Cout, T)
            branch_outputs.append(out)

        # 2) 分支融合
        if self.fusion_mode == 'add':
            fused = sum(branch_outputs)
        elif self.fusion_mode == 'concat':
            fused = self.fusion_layer(torch.cat(branch_outputs, dim=1))
        else:  # 'attn'
            init_fused = sum(branch_outputs)
            attn_weights = self.fusion_layer(init_fused).unsqueeze(2)  # (B, num_branches, 1, T)
            stacked = torch.stack(branch_outputs, dim=1)               # (B, num_branches, C, T)
            fused = (attn_weights * stacked).sum(dim=1)                # (B, C, T)

        # 3) 对齐 + 残差
        aligned = self.align_conv(fused)
        residual = self.residual_conv(x)
        return F.relu(aligned + residual)


# =========================================================
# temporal_conv：TCN 总模块（滤波分支 + 时序融合 + 残差门控）
# - filter_path：多尺度 LDC TCNBlock
# - temporal_fusion：3x1 Conv → ReLU → 3x1 Conv
# - 输出为门控后与残差对齐的特征
# 输入/输出：x ∈ (B, Cin, T) → (B, Cout, T)
# =========================================================
class temporal_conv(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.filter_path = TCNBlock(
            in_channels=cin,
            out_channels=cout,
            kernel_config={
                'fast': (3, 1, 1),
                'middle': (5, 1, 1),
                'slow': (9, 1, 1)
            },
            fusion_mode='concat'
        )

        self.res_adapt = nn.Conv1d(cin, cout, 1) if cin != cout else nn.Identity()

        self.temporal_fusion = nn.Sequential(
            nn.Conv1d(cout, cout * 2, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(cout * 2, cout, kernel_size=3, padding=1)
        )

    def forward(self, x):
        feat = self.filter_path(x)                 # (B, cout, T)
        feat = self.temporal_fusion(feat)          # (B, cout, T)
        g = torch.sigmoid(feat)                    # 门控
        res = self.res_adapt(x)                    # (B, cout, T)
        feat = F.relu(g * res)                     # 简单双输入门控（强调残差通道）
        return feat                                # (B, cout, T)


# =========================================================
# SCAB：Statistical Channel Attention Block（统计通道注意力）
# - 对每个通道做滑窗统计（mean/max/std/median/kurtosis）
# - 统计量在时域上拼接 → CAB 做跨统计量与通道注意力
# - 线性融合 5→1，插值回原长度，作为注意力图与原特征逐点相乘
# 输入/输出：x ∈ (B, C, T) → (B, C, T)
# 参数：
#   window_size：滑动窗口长度，需满足 T ≥ window_size
# =========================================================
class SCAB(nn.Module):
    def __init__(self,
                 in_channels: int = 1,
                 window_size: int = 20,
                 ratio: int = 8,
                 activation: str = 'relu'):
        super().__init__()
        self.in_channels = in_channels
        self.window_size = window_size
        self.stat_channels = 5  # mean, max, std, median, kurtosis

        # 跨统计量×通道的注意力
        self.cab = CAB(in_channels=self.in_channels * self.stat_channels,
                       ratio=ratio,
                       activation=activation)

        # 线性融合 5→1（逐通道逐时间）
        self.fuse_linear = nn.Linear(self.stat_channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, T)
        B, C, T = x.shape
        w = self.window_size
        K = T - w + 1
        assert K > 0, "T 必须 ≥ window_size"

        # 1) unfold 得到滑窗片段 (B, C, K, w)
        windows = x.unfold(dimension=2, size=w, step=1)

        # 2) 统计量
        mean_ = windows.mean(dim=3, keepdim=True)             # (B, C, K, 1)
        max_, _ = windows.max(dim=3, keepdim=True)            # (B, C, K, 1)
        std_ = windows.std(dim=3, keepdim=True)               # (B, C, K, 1)
        median_ = windows.median(dim=3, keepdim=True).values  # (B, C, K, 1)

        # 峰度（kurtosis），+eps 防止除零
        centered = windows - mean_
        kurt_ = ((centered ** 4).mean(dim=3, keepdim=True)) / (std_ ** 4 + 1e-6) - 3

        # 3) 拼接统计量 (B,C,K,5) → (B,C*5,K)
        stats = torch.cat([mean_, max_, std_, median_, kurt_], dim=3)  # (B,C,K,5)
        stats = stats.permute(0, 1, 3, 2).reshape(B, C * self.stat_channels, K)

        # 4) CAB 注意力
        attn_stats = self.cab(stats)                                # (B, C*5, K)

        # 5) 线性融合 5→1（逐通道逐时间）
        attn_stats = attn_stats.view(B, C, self.stat_channels, K)   # (B, C, 5, K)
        attn_perm = attn_stats.permute(0, 1, 3, 2)                  # (B, C, K, 5)
        weights = torch.softmax(self.fuse_linear(attn_perm), dim=-1)# (B, C, K, 1)
        fused = (weights * attn_perm).sum(dim=-1)                   # (B, C, K)

        # 6) 线性插值回原始长度 T
        fused_up = F.interpolate(fused, size=T, mode='linear', align_corners=False)  # (B, C, T)

        # 7) 与原特征逐点相乘
        return x * fused_up


# =========================================================
# UnetWithTemporalAttention：两级 U-Net 编解码 + TCN 时序建模 + SCAB 门控
# - 编码：Conv 下采样 → temporal_conv → 线性通道变换（沿时间维）
# - 解码：1x1 融合 + SCAB 生成门控（与 skip 连接融合）
# - 正则：全程可选 Dropout
# - 输出：自适应池化到长度 1 → 全连接得到标量
# 输入：x ∈ (B, C, T)，输出：ŷ ∈ (B, 1)
# =========================================================
class UnetWithTemporalAttention(nn.Module):
    def __init__(self, input_channels=16, output_channels=16, seq_len=16, dropout_p=0.):
        super().__init__()
        self.input_channels = input_channels
        self.output_channels = output_channels
        self.seq_len = seq_len

        # 全局 Dropout（用于编码器输出/融合后特征/FC 前）
        self.dropout = nn.Dropout(p=dropout_p)

        # ---------- 编码器：两级 ----------
        self.down1 = nn.Sequential(
            nn.Conv1d(input_channels, input_channels * 2, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True)
        )  # (B, 2C, T/2)
        self.lin1 = nn.Linear(input_channels * 2, input_channels * 2)
        self.enc_temporal1 = temporal_conv(cin=input_channels * 2, cout=input_channels * 2)

        self.down2 = nn.Sequential(
            nn.Conv1d(input_channels * 2, input_channels * 4, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True)
        )  # (B, 4C, T/4)
        self.lin2 = nn.Linear(input_channels * 4, input_channels * 4)
        self.enc_temporal2 = temporal_conv(cin=input_channels * 4, cout=input_channels * 4)

        # ---------- 解码器：两级 ----------
        # 第一级融合：(4C + 2C) → 2C
        self.fuse1 = nn.Conv1d(in_channels=(input_channels * 4 + input_channels * 2),
                               out_channels=input_channels * 2,
                               kernel_size=1)
        self.attn1 = SCAB(in_channels=input_channels * 2, window_size=seq_len // 2)

        # 第二级融合：(2C + C) → C
        self.fuse2 = nn.Conv1d(in_channels=(input_channels * 2 + input_channels),
                               out_channels=input_channels,
                               kernel_size=1)
        self.attn2 = SCAB(in_channels=input_channels, window_size=seq_len)

        # 输出头：池化到 1 → 全连接到标量
        self.pool = nn.AdaptiveMaxPool1d(1)
        self.fc = nn.Linear(output_channels, 1)

    def forward(self, x):
        # x: (B, C, T)
        B, C, T = x.shape

        # ===== 编码 =====
        d1 = self.down1(x)                       # (B, 2C, T/2)
        e1 = self.enc_temporal1(d1)              # (B, 2C, T/2)
        e1 = self.dropout(e1)
        e1 = self.lin1(e1.transpose(1, 2)).transpose(1, 2)

        d2 = self.down2(d1)                      # (B, 4C, T/4)
        e2 = self.enc_temporal2(d2)              # (B, 4C, T/4)
        e2 = self.dropout(e2)
        e2 = self.lin2(e2.transpose(1, 2)).transpose(1, 2)

        # 将 e2 对齐到 e1 的时间长度（T/2）
        e2 = F.interpolate(e2, size=e1.shape[-1], mode='linear', align_corners=False)

        # ===== 解码：第一级 =====
        cat1 = torch.cat([e2, e1], dim=1)        # (B, 6C, T/2)
        u1 = self.fuse1(cat1)                    # (B, 2C, T/2)
        u1 = self.dropout(u1)

        # 用 SCAB 生成门控，与 skip e1 融合
        attn1_feat = self.attn1(u1)              # (B, 2C, T/2)
        gate1 = torch.sigmoid(attn1_feat)
        u1 = gate1 * torch.tanh(u1) + (1 - gate1) * torch.tanh(e1)

        # 对齐到原始长度 T
        u1 = F.interpolate(u1, size=T, mode='linear', align_corners=False)  # (B, 2C, T)

        # ===== 解码：第二级 =====
        cat2 = torch.cat([u1, x], dim=1)         # (B, 3C, T)
        u2 = self.fuse2(cat2)                    # (B, C, T)
        u2 = self.dropout(u2)

        attn2_feat = self.attn2(u2)              # (B, C, T)
        gate2 = torch.sigmoid(attn2_feat)
        u2 = gate2 * torch.tanh(u2) + (1 - gate2) * torch.tanh(x)

        # ===== 输出 =====
        pooled = self.pool(u2).squeeze(-1)       # (B, C)
        pooled = self.dropout(pooled)
        return self.fc(pooled)                   # (B, 1)