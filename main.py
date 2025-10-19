#!/usr/bin/env python
# coding: utf-8

# In[7]:


# ======== imports ========
import os
import sys
import time
import random
from math import sqrt
from collections import deque

import numpy as np
import scipy.io
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import mean_absolute_error, mean_squared_error
import pandas as pd

import warnings
warnings.filterwarnings("ignore")


# In[8]:


# 可选：如果你环境里使用 CUDA
if torch.cuda.is_available():
    torch.cuda.set_per_process_memory_fraction(0.8)

# ======== 全局参数 ========
EXPORT_DIR = r"./target"  # Windows 路径
Rated_Capacity = 2.0                                # 与数据一致

# ======== 数据相关工具 ========
from datetime import datetime

def convert_to_time(hmm):
    year, month, day, hour, minute, second = int(hmm[0]), int(hmm[1]), int(hmm[2]), int(hmm[3]), int(hmm[4]), int(hmm[5])
    return datetime(year=year, month=month, day=day, hour=hour, minute=minute, second=second)

def loadMat(matfile):
    data = scipy.io.loadmat(matfile)
    filename = matfile.split("/")[-1].split(".")[0]
    col = data[filename]
    col = col[0][0][0][0]
    size = col.shape[0]

    data_list = []
    for i in range(size):
        k = list(col[i][3][0].dtype.fields.keys())
        d1, d2 = {}, {}
        if str(col[i][0][0]) != 'impedance':
            for j in range(len(k)):
                t = col[i][3][0][0][j][0]
                l = [t[m] for m in range(len(t))]
                d2[k[j]] = l
        d1['type'], d1['temp'], d1['time'], d1['data'] = str(col[i][0][0]), int(col[i][1][0]), str(convert_to_time(col[i][2][0])), d2
        data_list.append(d1)
    return data_list

def getBatteryCapacity(Battery):
    cycle, capacity = [], []
    i = 1
    for Bat in Battery:
        if Bat['type'].lower() == 'discharge':
            capacity.append(Bat['data']['Capacity'][0])
            cycle.append(i)
            i += 1
    return [cycle, capacity]

def getBatteryValues(Battery, Type='charge'):
    data = []
    for Bat in Battery:
        if Bat['type'] == Type:
            data.append(Bat['data'])
    return data

# ==== 读 NASA 数据 ====
Battery_list = ['B0005', 'B0006', 'B0007', 'B0018']
dir_path = './datasets/NASA/'

Battery = {}
for name in Battery_list:
    print('Load Dataset ' + name + '.mat ...')
    path = dir_path + name + '.mat'
    data = loadMat(path)
    Battery[name] = getBatteryCapacity(data)

# ======== 数据切片工具 ========
def build_instances(sequence, window_size, predict_steps=1):
    if len(sequence) < window_size + predict_steps:
        raise ValueError(f"序列长度({len(sequence)})不足以构建窗口(window_size={window_size}, predict_steps={predict_steps})")
    if any(np.isnan(seq) for seq in sequence):
        raise ValueError("输入序列包含NaN值")

    x, y = [], []
    max_i = len(sequence) - window_size - predict_steps
    for i in range(max_i + 1):
        features = sequence[i:i + window_size]
        target   = sequence[i + window_size : i + window_size + predict_steps]
        if len(target) != predict_steps:
            continue
        x.append(features)
        y.append(target)

    return np.array(x, dtype=np.float32), np.array(y, dtype=np.float32)

def split_dataset(data_sequence, train_ratio=0.0, capacity_threshold=0.0):
    if capacity_threshold > 0:
        max_capacity = max(data_sequence)
        capacity = max_capacity * capacity_threshold
        qualifying_points = [i for i, val in enumerate(data_sequence) if val < capacity]
        point = qualifying_points[0] if qualifying_points else len(data_sequence)
    else:
        if 0 < train_ratio <= 1:
            point = int(len(data_sequence) * train_ratio)
        else:
            point = int(train_ratio)
    train_data, test_data = data_sequence[:point], data_sequence[point:]
    return train_data, test_data

def get_train_test(data_dict, name, window_size=8, predict_steps=1):
    if name not in data_dict:
        raise KeyError(f"电池{name}不在数据字典中")
    if len(data_dict[name][1]) <= window_size * 2:
        raise ValueError("数据量过少，无法进行有意义的分割")

    data_sequence = data_dict[name][1]
    train_data = data_sequence[:window_size + predict_steps]
    test_data  = data_sequence[window_size + predict_steps:]

    train_x, train_y = build_instances(train_data, window_size, predict_steps)
    for k, v in data_dict.items():
        if k != name:
            data_x, data_y = build_instances(v[1], window_size, predict_steps)
            train_x = np.concatenate((train_x, data_x), axis=0)
            train_y = np.concatenate((train_y, data_y), axis=0)

    return train_x, train_y, train_data, test_data

def _flatten(a):
    return np.array(a).reshape(-1)

def relative_error(y_test, y_predict):
    y_test, y_predict = _flatten(y_test), _flatten(y_predict)
    return np.mean(np.abs(y_test - y_predict) / y_test)

def evaluation(y_test, y_predict):
    y_test, y_predict = _flatten(y_test), _flatten(y_predict)
    mae  = mean_absolute_error(y_test, y_predict)
    rmse = sqrt(mean_squared_error(y_test, y_predict))
    return mae, rmse

def setup_seed(seed):
    np.random.seed(seed)
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


# In[9]:


# ======== 模型相关 ========
def _best_gn_groups(C):
    # 选择一个能整除 C 的 group 数，优先 32→16→8→4→2→1
    for g in (32, 16, 8, 4, 2, 1):
        if C % g == 0:
            return g
    return 1

class CAB(nn.Module):
    """将 BN 改为 GN，更稳"""
    def __init__(self, in_channels, out_channels=None, ratio=16, activation='relu'):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels if out_channels else in_channels

        if self.in_channels != self.out_channels:
            self.channel_align = nn.Sequential(
                nn.Conv1d(self.in_channels, self.out_channels, 1),
                nn.GroupNorm(_best_gn_groups(self.out_channels), self.out_channels),
                nn.ReLU(inplace=True)
            )
        else:
            self.channel_align = nn.Identity()

        self.reduced_channels = max(1, self.out_channels // ratio)
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.max_pool = nn.AdaptiveMaxPool1d(1)

        self.fc1 = nn.Conv1d(self.out_channels, self.reduced_channels, 1)
        self.fc2 = nn.Conv1d(self.reduced_channels, self.out_channels, 1)

        self.activation = nn.ReLU(inplace=True)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        aligned_x = self.channel_align(x)
        avg_out = self.fc2(self.activation(self.fc1(self.avg_pool(aligned_x))))
        max_out = self.fc2(self.activation(self.fc1(self.max_pool(aligned_x))))
        channel_weights = self.sigmoid(avg_out + max_out)
        return aligned_x * channel_weights

class LDC(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1,
                 padding=1, dilation=1, groups=1, bias=False):
        super().__init__()
        assert kernel_size % 2 == 1, "Kernel size must be odd"
        self.register_buffer('center_mask', torch.zeros(kernel_size))
        self.center_mask[kernel_size // 2] = 1.0

        self.conv = nn.Conv1d(
            in_channels, out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=((kernel_size - 1) // 2) * dilation,
            dilation=dilation,
            groups=groups,
            bias=bias
        )
        self.base_mask = nn.Parameter(torch.ones(self.conv.weight.shape), requires_grad=False)
        self.learnable_mask = nn.Parameter(torch.ones(out_channels), requires_grad=True)
        self.learnable_theta = nn.Parameter(torch.ones(1) * 0.5, requires_grad=True)

    def forward(self, x):
        masked_theta = torch.clamp(self.learnable_theta, 0, 1)
        masked_weights = torch.clamp(self.learnable_mask, 0, 1)
        weight_sum = self.conv.weight.sum(dim=2)
        mask = self.base_mask - masked_theta * masked_weights[:, None, None] * self.center_mask[None, None, :] * weight_sum[:, :, None]
        conv_out = F.conv1d(
            x, self.conv.weight * mask, self.conv.bias,
            stride=self.conv.stride, padding=self.conv.padding,
            dilation=self.conv.dilation, groups=self.conv.groups
        )
        return conv_out

class TCNBlock(nn.Module):
    def __init__(self,
                 in_channels: int,
                 out_channels: int,
                 kernel_config: dict = {
                     'small': (3, 1, 2),   # (kernel_size, dilation, groups)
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

        self.ldc_branches = nn.ModuleDict()
        for name, (k, d, g) in kernel_config.items():
            assert out_channels % g == 0, f"输出通道数必须能被{name}分支的groups({g})整除"
            self.ldc_branches[name] = nn.Sequential(
                LDC(in_channels, out_channels // g, kernel_size=k, dilation=d, groups=g),
                nn.GroupNorm(num_groups=g, num_channels=out_channels // g),
                self._get_activation(activation)
            )

        if fusion_mode == 'add':
            self.fusion_layer = None
        elif fusion_mode == 'concat':
            self.fusion_layer = nn.Sequential(
                nn.Conv1d(out_channels * self.num_branches, out_channels, 1),
                nn.GroupNorm(_best_gn_groups(out_channels), out_channels),  # 用 GN 替 BN
                self._get_activation(activation)
            )
        elif fusion_mode == 'attn':
            self.fusion_layer = nn.Sequential(
                nn.Conv1d(out_channels, out_channels // ratio, 1),
                self._get_activation(activation),
                nn.Conv1d(out_channels // ratio, self.num_branches, 1),
                nn.Softmax(dim=1)
            )
        else:
            raise ValueError(f"不支持的融合模式: {fusion_mode}")

        if in_channels != out_channels:
            self.residual_conv = nn.Conv1d(in_channels, out_channels, kernel_size=1)
        else:
            self.residual_conv = nn.Identity()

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
        for name, branch in self.ldc_branches.items():
            _, _, g = self.kernel_config[name]
            assert C % g == 0, f"输入通道{C}必须能被分组数{g}整除"

        branch_outputs = []
        for name, branch in self.ldc_branches.items():
            out = branch(x)                                  # (B, out_channels//g, T)
            k, d, g = self.kernel_config[name]
            out = out.repeat_interleave(g, dim=1)            # (B, out_channels, T)
            branch_outputs.append(out)

        if self.fusion_mode == 'add':
            fused = sum(branch_outputs)
        elif self.fusion_mode == 'concat':
            concat = torch.cat(branch_outputs, dim=1)
            fused = self.fusion_layer(concat)
        else:  # 'attn'
            init_fused = sum(branch_outputs)
            attn_weights = self.fusion_layer(init_fused).unsqueeze(2)
            stacked = torch.stack(branch_outputs, dim=1)
            fused = (attn_weights * stacked).sum(dim=1)

        aligned = self.align_conv(fused)
        residual = self.residual_conv(x)
        return F.relu(aligned + residual)

class temporal_conv(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.filter_path = TCNBlock(
            in_channels=cin,
            out_channels=cout,
            kernel_config={'fast': (3, 1, 1), 'middle': (5, 1, 1), 'slow': (9, 1, 1)},
            fusion_mode='concat'
        )
        self.res_adapt = nn.Conv1d(cin, cout, 1) if cin != cout else nn.Identity()
        self.temporal_fusion = nn.Sequential(
            nn.Conv1d(cout, cout * 2, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv1d(cout * 2, cout, kernel_size=3, padding=1)
        )

    def forward(self, x):
        feat = self.filter_path(x)
        feat = self.temporal_fusion(feat)
        g = torch.sigmoid(feat)
        res = self.res_adapt(x)
        feat = F.relu(g * res)
        return feat

class SCAB(nn.Module):
    def __init__(self, in_channels: int = 1, window_size: int = 20, ratio: int = 8, activation: str = 'relu'):
        super().__init__()
        self.in_channels = in_channels
        self.window_size = window_size
        self.stat_channels = 5  # mean, max, std, median, kurt

        self.cab = CAB(in_channels=self.in_channels * self.stat_channels, ratio=ratio, activation=activation)
        self.fuse_linear = nn.Linear(self.stat_channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, T = x.shape
        w = self.window_size
        K = T - w + 1
        assert K > 0, "T 必须 >= window_size"

        windows = x.unfold(dimension=2, size=w, step=1)           # (B,C,K,w)
        mean_   = windows.mean(dim=3, keepdim=True)
        max_, _ = windows.max(dim=3, keepdim=True)
        std_    = windows.std(dim=3, keepdim=True)
        median_ = windows.median(dim=3, keepdim=True).values
        centered = windows - mean_
        kurt_   = ((centered**4).mean(dim=3, keepdim=True)) / (std_**4 + 1e-6) - 3

        stats = torch.cat([mean_, max_, std_, median_, kurt_], dim=3)  # (B,C,K,5)
        stats = stats.permute(0,1,3,2).reshape(B, C*self.stat_channels, K)
        attn_stats = self.cab(stats)                                   # (B,C*5,K)
        attn_stats = attn_stats.view(B, C, self.stat_channels, K).permute(0,1,3,2)  # (B,C,K,5)
        weights = torch.softmax(self.fuse_linear(attn_stats), dim=-1)               # (B,C,K,1)
        fused = (weights * attn_stats).sum(dim=-1)                                   # (B,C,K)
        fused_up = F.interpolate(fused, size=T, mode='linear', align_corners=False)  # (B,C,T)
        return x * fused_up

class UnetWithTemporalAttention(nn.Module):
    def __init__(self, input_channels=16, output_channels=16, seq_len=16, dropout_p=0., predict_steps=1):
        super().__init__()
        self.input_channels = input_channels
        self.output_channels = output_channels
        self.seq_len = seq_len
        self.dropout = nn.Dropout(p=dropout_p)

        self.down1 = nn.Sequential(
            nn.Conv1d(input_channels, input_channels * 2, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True)
        )
        self.lin1 = nn.Linear(input_channels * 2, input_channels * 2)
        self.enc_temporal1 = temporal_conv(cin=input_channels * 2, cout=input_channels * 2)

        self.down2 = nn.Sequential(
            nn.Conv1d(input_channels * 2, input_channels * 4, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True)
        )
        self.lin2 = nn.Linear(input_channels * 4, input_channels * 4)
        self.enc_temporal2 = temporal_conv(cin=input_channels * 4, cout=input_channels * 4)

        self.fuse1 = nn.Conv1d(in_channels=(input_channels * 4 + input_channels * 2),
                               out_channels=input_channels * 2, kernel_size=1)
        self.attn1 = SCAB(in_channels=input_channels * 2, window_size=seq_len//2)

        self.fuse2 = nn.Conv1d(in_channels=(input_channels * 2 + input_channels),
                               out_channels=input_channels, kernel_size=1)
        self.attn2 = SCAB(in_channels=input_channels, window_size=seq_len)

        self.pool = nn.AdaptiveMaxPool1d(1)
        self.fc = nn.Linear(output_channels, predict_steps)

    def forward(self, x):
        B, C, T = x.shape

        d1 = self.down1(x)
        e1 = self.enc_temporal1(d1)
        e1 = self.dropout(e1)
        e1 = self.lin1(e1.transpose(1, 2)).transpose(1, 2)

        d2 = self.down2(d1)
        e2 = self.enc_temporal2(d2)
        e2 = self.dropout(e2)
        e2 = self.lin2(e2.transpose(1, 2)).transpose(1, 2)

        e2 = F.interpolate(e2, size=e1.shape[-1], mode='linear', align_corners=False)
        cat1 = torch.cat([e2, e1], dim=1)
        u1 = self.fuse1(cat1)
        u1 = self.dropout(u1)

        attn1_feat = self.attn1(u1)
        gate1 = torch.sigmoid(attn1_feat)
        u1 = gate1 * torch.tanh(u1) + (1 - gate1) * torch.tanh(e1)

        u1 = F.interpolate(u1, size=T, mode='linear', align_corners=False)
        cat2 = torch.cat([u1, x], dim=1)
        u2 = self.fuse2(cat2)
        u2 = self.dropout(u2)

        attn2_feat = self.attn2(u2)
        gate2 = torch.sigmoid(attn2_feat)
        u2 = gate2 * torch.tanh(u2) + (1 - gate2) * torch.tanh(x)

        pooled = self.pool(u2).squeeze(-1)
        pooled = self.dropout(pooled)
        return self.fc(pooled)


# In[10]:


# ======== imports ========
import sys, time, os
from collections import deque
import numpy as np
import torch
import torch.nn as nn
import pandas as pd
from sklearn.metrics import mean_squared_error

EXPORT_DIR = r"./target"  # 保存目录（Windows 路径用 r''）
Rated_Capacity = 2.0  # 与数据一致

def _build_val_inputs(test_sequence, feature_size, predict_steps, feature_num, device, K):
    windows = []
    t = 0
    while t + feature_size <= len(test_sequence):
        x = np.array(test_sequence[t:t + feature_size], dtype=np.float32) / Rated_Capacity
        x = x.reshape(1, feature_num, feature_size)
        windows.append(x)
        t += predict_steps
    if not windows:
        return None, np.array([], dtype=np.float32)
    X = np.concatenate(windows, axis=0)          # (num_windows, 1, T)
    X_val = torch.from_numpy(X).to(device).repeat(1, K, 1)  # (num_windows, K, T)
    return X_val, None

def train(
    lr, feature_size, feature_num, K, heads, predict_steps,
    epochs=1000, drop=0.1, weight_decay=0.0, seed=0,
    metric='re', device=None, batch_size=64,
    aggregate='last',           # 'last' 或 'tail_mean'
    tail_k=5,                   # 尾部均值窗口
):
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(0.8)

    epochs = min(epochs, 500)
    # —— 早停参数（先判稳定，后判耐心）——
    patience = 50
    stability_window = 20
    min_epochs = 20
    rel_delta_frac = 0.02
    stability_frac = 0.15
    abs_floor = 1e-8
    DIAG_EVERY = 5

    fixed_score_list, final_result_list, last_result_list, battery_time_list = [], [], [], []
    setup_seed(seed)

    early_stop_thresholds = [0.0001, 0.0002, 0.0001, 0.0002]

    for i in range(4):
        start_batt = time.time()

        name = Battery_list[i]
        train_x, train_y, train_data, test_data = get_train_test(Battery, name, feature_size, predict_steps)
        test_sequence = train_data + test_data
        print(f"\nSample size: {train_x.shape}")

        X_val, _ = _build_val_inputs(test_sequence, feature_size, predict_steps, feature_num, device, K)
        if X_val is None:
            raise RuntimeError("验证滑窗构造失败，请检查 feature_size / predict_steps 配置。")

        epoch_list_fixed, re_list_fixed, mae_norm_list, rmse_norm_list, preds_list_fixed = [], [], [], [], []
        val_loss_hist = []

        model = UnetWithTemporalAttention(
            input_channels=K, output_channels=K,
            seq_len=feature_size, dropout_p=drop, predict_steps=predict_steps
        ).to(device)
        model = nn.DataParallel(model).to(device)

        optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=5, min_lr=1e-5
        )
        criterion = nn.MSELoss()

        current_threshold = early_stop_thresholds[i]
        last_epoch_log = ""

        best_val_loss = float('inf')
        patience_count = 0
        val_hist = deque(maxlen=stability_window)

        for epoch in range(epochs):
            # ---------- 训练 ----------
            model.train()
            perm = np.random.permutation(len(train_x))
            train_x_shuffled = train_x[perm]
            train_y_shuffled = train_y[perm]

            for j in range(0, len(train_x), batch_size):
                x_batch = train_x_shuffled[j:j + batch_size]
                y_batch = train_y_shuffled[j:j + batch_size]

                x_batch = (x_batch / Rated_Capacity).reshape(-1, feature_num, feature_size).astype(np.float32)
                y_batch = (y_batch / Rated_Capacity).astype(np.float32)

                x_batch = torch.from_numpy(x_batch).to(device).repeat(1, K, 1)
                y_batch = torch.from_numpy(y_batch).to(device)

                output = model(x_batch)
                loss = criterion(output, y_batch)
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

            # ---------- 验证 ----------
            model.eval()
            with torch.no_grad():
                preds_all_norm = model(X_val).cpu().numpy().reshape(-1)
                preds_all = preds_all_norm * Rated_Capacity

                # 对齐到测试段
                num_windows = int(preds_all.shape[0])
                start_idx = max(0, int(np.ceil((len(train_data) - feature_size) / float(predict_steps))))
                end_idx = start_idx + len(test_data)
                if end_idx > num_windows:
                    start_idx = max(0, num_windows - len(test_data))
                    end_idx = num_windows

                preds = preds_all[start_idx:end_idx]
                assert len(preds) == len(test_data), (
                    f"align mismatch: preds={len(preds)}, test={len(test_data)}, windows={num_windows}, start={start_idx}"
                )

                y_true = np.asarray(test_data, dtype=np.float32)

                re_fixed = relative_error(y_true, preds)
                y_true_norm = y_true / Rated_Capacity
                preds_norm  = preds / Rated_Capacity
                mae_norm    = np.mean(np.abs(y_true_norm - preds_norm))
                rmse_norm   = np.sqrt(mean_squared_error(y_true_norm, preds_norm))
                val_loss    = mean_squared_error(y_true_norm, preds_norm)

            # 记录
            epoch_list_fixed.append(epoch + 1)
            re_list_fixed.append(re_fixed)
            mae_norm_list.append(mae_norm)
            rmse_norm_list.append(rmse_norm)
            preds_list_fixed.append(preds)
            val_loss_hist.append(val_loss)

            scheduler.step(val_loss)

            # —— 耐心（相对改进）状态更新 ——
            if not np.isfinite(best_val_loss):
                best_val_loss = val_loss
                patience_count = 0
            else:
                rel_delta = max(abs_floor, rel_delta_frac * best_val_loss)
                improvement = best_val_loss - val_loss
                if improvement > rel_delta:
                    best_val_loss = val_loss
                    patience_count = 0
                else:
                    patience_count += 1

            # —— 稳定状态计算 + 诊断 ——
            val_hist.append(val_loss)
            stable_flag = False
            diag_msg = ""
            if len(val_hist) == stability_window:
                arr = np.array(val_hist, dtype=float)
                m   = float(np.mean(arr))
                rng = float(np.max(arr) - np.min(arr))
                std = float(np.std(arr))
                thr = max(abs_floor, stability_frac * m)
                stable_flag = (rng <= thr)
                if (epoch + 1) % DIAG_EVERY == 0:
                    diag_msg = (f" [stab] mean={m:.6e} range={rng:.6e} std={std:.6e} thr={thr:.6e} -> "
                                f"{'Y' if stable_flag else 'N'} | [align] windows={num_windows} "
                                f"start={start_idx} end={end_idx} test_len={len(test_data)}")

            # 日志（百分比）
            cur_lr = optimizer.param_groups[0]['lr']
            current_log = (f"Epoch {epoch+1}/{epochs} | LR:{cur_lr:.2e} | "
                           f"RE:{re_fixed*100:.4f}%, MAE@norm:{mae_norm*100:.4f}%, RMSE@norm:{rmse_norm*100:.4f}% "
                           f"| Val(MSE@norm):{val_loss:.6f} | Pat {patience_count}/{patience} | "
                           f"Stable? {'Y' if stable_flag else 'N'}" + diag_msg)
            sys.stdout.write("\r" + " " * len(last_epoch_log))
            sys.stdout.write("\r" + current_log)
            sys.stdout.flush()
            last_epoch_log = current_log

            # 早停：先稳定，再耐心，再硬阈值（可选）
            if (epoch + 1) >= min_epochs:
                if stable_flag:
                    print(f"\nEarly stopping (stability) at epoch {epoch+1} "
                          f"| range≤{stability_frac*100:.1f}% of mean over last {stability_window} epochs.")
                    break
                elif patience_count >= patience:
                    print(f"\nEarly stopping (patience) at epoch {epoch+1} "
                          f"| relΔ<{rel_delta_frac*100:.1f}% for {patience} epochs "
                          f"(abs>{max(abs_floor, rel_delta):.2e}).")
                    break
                elif (re_fixed < current_threshold and mae_norm < current_threshold and rmse_norm < current_threshold):
                    print(f"\nEarly stopping at epoch {epoch+1} | threshold: {current_threshold}")
                    break

        # ====== 三种“视图”打印：最后一轮 / 尾均 / 最佳RE（仅参考） ======
        if len(re_list_fixed) == 0:
            raise RuntimeError("No training epochs were recorded. Check data and loop conditions.")

        # 最后一轮
        last_idx     = len(re_list_fixed) - 1
        last_preds   = preds_list_fixed[last_idx]
        last_epoch   = epoch_list_fixed[last_idx]
        last_re      = re_list_fixed[last_idx]
        last_mae_n   = mae_norm_list[last_idx]
        last_rmse_n  = rmse_norm_list[last_idx]

        print(f"\n【Final @ Stop】epoch {last_epoch}")
        print(f"               ↳ RE        : {last_re*100:.4f}%")
        print(f"               ↳ MAE@norm  : {last_mae_n*100:.4f}%")
        print(f"               ↳ RMSE@norm : {last_rmse_n*100:.4f}%")

        # 尾部均值
        use_tail = (aggregate == 'tail_mean') and (len(preds_list_fixed) >= tail_k)
        if use_tail:
            tail_preds = np.stack(preds_list_fixed[-tail_k:], axis=0).mean(axis=0)
            y_true = np.asarray(test_data, dtype=np.float32)
            tail_re = relative_error(y_true, tail_preds)
            y_true_norm = y_true / Rated_Capacity
            tail_norm   = tail_preds / Rated_Capacity
            tail_mae_n  = np.mean(np.abs(y_true_norm - tail_norm))
            tail_rmse_n = np.sqrt(mean_squared_error(y_true_norm, tail_norm))
            print(f"\n【Final @ TailMean(k={tail_k})】based on last {tail_k} epochs")
            print(f"               ↳ RE        : {tail_re*100:.4f}%")
            print(f"               ↳ MAE@norm  : {tail_mae_n*100:.4f}%")
            print(f"               ↳ RMSE@norm : {tail_rmse_n*100:.4f}%")
        else:
            tail_preds = None
            tail_re = tail_mae_n = tail_rmse_n = None

        # 最佳 RE（参考）
        best_idx     = int(np.argmin(re_list_fixed))
        best_epoch   = epoch_list_fixed[best_idx]
        best_re      = re_list_fixed[best_idx]
        best_mae_n   = mae_norm_list[best_idx]
        best_rmse_n  = rmse_norm_list[best_idx]
        print(f"\n【Best @ RE】epoch {best_epoch}")
        print(f"             ↳ RE        : {best_re*100:.4f}%")
        print(f"             ↳ MAE@norm  : {best_mae_n*100:.4f}%")
        print(f"             ↳ RMSE@norm : {best_rmse_n*100:.4f}%")

        # ====== 准备“用于作图”的两套完整序列（观测段 + 预测段） ======
        train_arr = np.asarray(train_data, dtype=np.float32).reshape(-1)

        # A) 最后一轮序列
        last_arr  = np.asarray(last_preds, dtype=np.float32).reshape(-1)
        full_last = np.concatenate([train_arr, last_arr], axis=0).tolist()
        last_result_list.append(full_last)

        # B) 最终（fixed）序列：若 tail_mean 可用则用之，否则用最后一轮
        if use_tail:
            final_arr  = np.asarray(tail_preds, dtype=np.float32).reshape(-1)
        else:
            final_arr  = last_arr
        full_final = np.concatenate([train_arr, final_arr], axis=0).tolist()
        final_result_list.append(full_final)

        # 汇总分数（以最终选择为准）
        if use_tail:
            final_re, final_mae_n, final_rmse_n = tail_re, tail_mae_n, tail_rmse_n
        else:
            final_re, final_mae_n, final_rmse_n = last_re, last_mae_n, last_rmse_n

        fixed_score = [final_re, final_mae_n, final_rmse_n] if metric == 'all' else [final_re]
        fixed_score_list.append(fixed_score)

        # === 保存每轮度量到 CSV（如需）===
        try:
            export_dir = globals().get("EXPORT_DIR", os.getcwd())
            os.makedirs(export_dir, exist_ok=True)
            hist_df = pd.DataFrame({
                "epoch":        epoch_list_fixed,
                "RE":           re_list_fixed,
                "MAE_norm":     mae_norm_list,
                "RMSE_norm":    rmse_norm_list,
                "Val_MSE_norm": val_loss_hist,
            })
            hist_df["RE(%)"]        = hist_df["RE"] * 100.0
            hist_df["MAE@norm(%)"]  = hist_df["MAE_norm"] * 100.0
            hist_df["RMSE@norm(%)"] = hist_df["RMSE_norm"] * 100.0

            fname = (
                f"{name}_seed{seed}_fs{feature_size}_K{K}_bs{batch_size}"
                f"_lr{lr}_wd{weight_decay}_steps{predict_steps}"
                f"_epochs{len(epoch_list_fixed)}_{time.strftime('%Y%m%d-%H%M%S')}.csv"
            )
            fpath = os.path.join(export_dir, fname)
            hist_df.to_csv(fpath, index=False, encoding="utf-8-sig")
            print(f"[saved] per-epoch metrics -> {fpath}")
        except Exception as e:
            print(f"[warn] save CSV failed: {e}")

        batt_elapsed = time.time() - start_batt
        battery_time_list.append(batt_elapsed)
        print(f"[Battery {name}] 用时: {batt_elapsed:.1f} s")

    # ⬅️ 注意：此处多返回 last_result_list
    return fixed_score_list, final_result_list, last_result_list, battery_time_list


# In[11]:


# =========================
# 2) 通用作图：给定 predictions（dict）就能出图
# =========================
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, ConnectionPatch
from matplotlib.lines import Line2D
from pylab import mpl
import warnings
warnings.filterwarnings("ignore")
mpl.rcParams["font.sans-serif"] = ["SimHei"]
mpl.rcParams["axes.unicode_minus"] = False
plt.rcParams['font.family'] = ['Times New Roman', 'SimHei']
plt.rcParams['mathtext.fontset'] = 'stix'

def plot_battery_predictions_with_insets(
    Battery_list, predictions, get_train_test,
    Battery, feature_size, predict_steps,
    figsize_scale=4,
    zoom_length=60,
    inset_pos=(0.10, 0.10, 0.35, 0.25),
    zoom_starts_by_battery=None,
    legend_fontsize=14,
    label_fontsize=16,
    linewidth_main=1.2,
    linewidth_inset=1.6,
    eol_level=None,
    save_path=None
):
    models = list(predictions.keys())
    colors = ['#ff7f00', '#4daf4a', '#377eb8', '#984ea3', '#e41a1c', '#a65628', '#f781bf', '#999999']
    linestyles = ['-'] * len(models)

    if zoom_starts_by_battery is None:
        zoom_starts_by_battery = {b: 200 for b in Battery_list}

    if eol_level is None:
        eol_level = 0.7 * Rated_Capacity

    fig, axs = plt.subplots(1, len(Battery_list), figsize=(figsize_scale * len(Battery_list), 3.6), squeeze=False)
    axs = axs[0]

    for idx, batt in enumerate(Battery_list):
        ax = axs[idx]
        _, _, train_d, test_d = get_train_test(Battery, batt, feature_size, predict_steps)
        actual = np.asarray(train_d + test_d, dtype=float)
        train_len = len(train_d)

        # 真实
        ax.plot(actual, label='实际值', color='black', alpha=0.85, linewidth=linewidth_main)

        # 预测（每个模型）
        for j, m in enumerate(models):
            pred_series = np.asarray(predictions[m][idx], dtype=float)
            # 对齐长度
            L = min(len(pred_series), len(actual))
            if L < len(actual):
                pad = np.full(len(actual)-L, pred_series[-1] if L>0 else np.nan, dtype=float)
                pred_series = np.concatenate([pred_series[:L], pad], axis=0)
            elif L > len(actual):
                pred_series = pred_series[:len(actual)]
            ax.plot(pred_series, label=m, color=colors[j % len(colors)],
                    linestyle=linestyles[j % len(linestyles)], linewidth=linewidth_main)

        # SP
        ax.axvline(train_len, color="#66c2a5", alpha=0.8)
        ax.text(0.06, 0.78, f'SP = {train_len}', transform=ax.transAxes,
                fontsize=13, va='top', color='black')

        # 坐标等
        ax.set_title(batt, fontsize=label_fontsize)
        ax.set_xlabel("Cycles", fontsize=label_fontsize)
        ax.set_ylabel("Capacity (Ah)", fontsize=label_fontsize)
        ax.grid(True, alpha=0.35)

        # EOL
        ax.axhline(eol_level, color='black', linestyle='--', linewidth=1)
        ax.text(len(actual) * 1.02, eol_level, 'EOL', fontsize=12, va='center', ha='left', color='black')

        # inset
        default_zoom_start = max(train_len + 10, zoom_starts_by_battery.get(batt, train_len + 30))
        zoom_start = int(np.clip(default_zoom_start, 0, max(0, len(actual) - max(10, zoom_length))))
        zoom_end = min(zoom_start + zoom_length, len(actual))
        zoom_slice = slice(zoom_start, zoom_end)

        inset_ax = ax.inset_axes(inset_pos)
        inset_ax.set_facecolor("white")
        inset_ax.plot(actual[zoom_slice], '-', color='black', alpha=0.85, linewidth=linewidth_inset)

        y_data = [actual[zoom_slice]]
        for j, m in enumerate(models):
            y_pred = np.asarray(predictions[m][idx], dtype=float)
            y_pred = y_pred[:len(actual)]
            if len(y_pred) < len(actual):
                pad = np.full(len(actual)-len(y_pred), y_pred[-1] if len(y_pred)>0 else np.nan, dtype=float)
                y_pred = np.concatenate([y_pred, pad], axis=0)
            inset_ax.plot(y_pred[zoom_slice], color=colors[j % len(colors)],
                          linestyle='-', linewidth=linewidth_inset)
            y_data.append(y_pred[zoom_slice])

        inset_ax.set_xticks([]); inset_ax.set_yticks([])

        # 灰框 & 连接线
        y_stack = np.concatenate([arr for arr in y_data if arr.size > 0])
        y_min, y_max = np.nanmin(y_stack), np.nanmax(y_stack)
        y_range = (y_max - y_min) if (y_max > y_min) else 1e-3
        y_min_adj = y_min - 0.05 * y_range
        y_max_adj = y_max + 0.05 * y_range

        rect = Rectangle((zoom_start, y_min_adj),
                         zoom_end - zoom_start,
                         y_max_adj - y_min_adj,
                         linewidth=1, edgecolor='gray', facecolor='none', linestyle='--')
        ax.add_patch(rect)

        con1 = ConnectionPatch(xyA=(zoom_start, y_max_adj), coordsA=ax.transData,
                               xyB=(0, 1), coordsB=inset_ax.transAxes,
                               color="gray", linestyle='--', linewidth=1)
        ax.add_artist(con1)
        con2 = ConnectionPatch(xyA=(zoom_end, y_min_adj), coordsA=ax.transData,
                               xyB=(1, 0), coordsB=inset_ax.transAxes,
                               color="gray", linestyle='--', linewidth=1)
        ax.add_artist(con2)

    # 图例
    custom_lines = [Line2D([0], [0], color='black', linestyle='-', linewidth=4)] + \
                   [Line2D([0], [0], color=colors[j % len(colors)], linestyle='-', linewidth=4)
                    for j in range(len(models))]
    custom_labels = ['实际值'] + models

    fig.legend(custom_lines, custom_labels, loc='upper center',
               bbox_to_anchor=(0.5, 1.12), ncol=min(1 + len(models), 6),
               fontsize=legend_fontsize, frameon=False)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=600, bbox_inches='tight')
        print(f"[saved figure] {save_path}")
    plt.show()


# In[12]:


# =========================
# 3) 示例：训练一次并分别作两张图
# =========================
# 假定你已经有：
# Battery_list, Battery, feature_size_list=[29], PREDICT_STEPS=[1], device 等
# 下面给出最小示例（改成你的实参即可）：

if __name__ == "__main__":
    feature_num = 1
    lr = 2e-3
    drop = 0.0
    weight_decay = 1e-4
    seed = 10
    feature_size = 29
    K = 30
    predict_steps = 1
    batch_size = 128
    epochs = 500
    num_heads = 4
    metric = 'all'
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

    print(f'Running one training with aggregate=tail_mean (k=5)')
    fixed_scores, final_results, last_results, battery_times = train(
        heads=num_heads,
        lr=lr,
        feature_size=feature_size,
        feature_num=feature_num,
        weight_decay=weight_decay,
        epochs=epochs,
        seed=seed,
        drop=drop,
        metric=metric,
        device=device,
        K=K,
        predict_steps=predict_steps,
        batch_size=batch_size,
        aggregate='tail_mean',   # ← 尾部均值
        tail_k=5
    )

    # A) 用“尾部均值”作图（final_results 即为尾部均值的完整序列）
    predictions_tail = {'Ours (tail-mean k=5)': [np.asarray(s, dtype=float) for s in final_results]}
    save_path=r"./target/picture/NASA_tailmean.jpg"
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plot_battery_predictions_with_insets(
        Battery_list=Battery_list,
        predictions=predictions_tail,
        get_train_test=get_train_test,
        Battery=Battery,
        feature_size=feature_size,
        predict_steps=predict_steps,
        eol_level=0.8 * Rated_Capacity,
        save_path=save_path
    )

    # B) 用“最后一轮”作图（last_results 为最后一轮的完整序列）
    predictions_last = {'Ours (last-epoch)': [np.asarray(s, dtype=float) for s in last_results]}
    save_path=r"./target/picture/NASA_last.jpg"
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plot_battery_predictions_with_insets(
        Battery_list=Battery_list,
        predictions=predictions_last,
        get_train_test=get_train_test,
        Battery=Battery,
        feature_size=feature_size,
        predict_steps=predict_steps,
        eol_level=0.8 * Rated_Capacity,
        save_path=save_path
    )