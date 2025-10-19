import scipy.io
import pandas as pd
import numpy as np
import os

mat_file_path = "B0018.mat"
mat_data = scipy.io.loadmat(mat_file_path)

# 提取 'B0018' 数据
battery = mat_data["B0018"]  # (1,1) 形状的 object
struct = battery[0, 0]  # 访问内部结构体

# 提取循环数组（假设字段名为 'cycle'，根据实际检查调整）
if "cycle" in struct.dtype.names:
    cycles = struct["cycle"][0]  # 循环数组
else:
    raise KeyError("未找到 'cycle' 字段，请检查数据结构。")

# 初始化列表存储所有循环的数据
all_cycles = []

# 遍历每个循环
for i in range(len(cycles)):
    cycle = cycles[i]

    # 提取基本字段
    cycle_type = cycle["type"][0] if "type" in cycle.dtype.names else "unknown"
    ambient_temp = (
        cycle["ambient_temperature"][0][0]
        if "ambient_temperature" in cycle.dtype.names
        else np.nan
    )
    time_stamp = cycle["time"][0][0] if "time" in cycle.dtype.names else np.nan

    # 提取数据字段
    if "data" in cycle.dtype.names:
        data = cycle["data"][0][0]

        # 提取常见测量值（使用 flatten() 转换为 1D 数组）
        time = data["Time"][0].flatten() if "Time" in data.dtype.names else np.array([])
        voltage = (
            data["Voltage_measured"][0].flatten()
            if "Voltage_measured" in data.dtype.names
            else np.array([])
        )
        current = (
            data["Current_measured"][0].flatten()
            if "Current_measured" in data.dtype.names
            else np.array([])
        )
        temperature = (
            data["Temperature_measured"][0].flatten()
            if "Temperature_measured" in data.dtype.names
            else np.array([])
        )

        # 容量（通常只在 discharge 循环中）
        capacity = data["Capacity"][0][0] if "Capacity" in data.dtype.names else np.nan

        # 对于 impedance 循环，可能有额外字段如 Sense_current 等，视需添加
    else:
        continue  # 跳过无数据循环

    # 确保数组长度匹配（如果不匹配，填充 NaN）
    max_len = max(len(time), len(voltage), len(current), len(temperature))
    time = np.pad(time, (0, max_len - len(time)), constant_values=np.nan)
    voltage = np.pad(voltage, (0, max_len - len(voltage)), constant_values=np.nan)
    current = np.pad(current, (0, max_len - len(current)), constant_values=np.nan)
    temperature = np.pad(
        temperature, (0, max_len - len(temperature)), constant_values=np.nan
    )

    # 创建 DataFrame（每个循环添加 cycle_index）
    df_cycle = pd.DataFrame(
        {
            "Cycle_Index": i,
            "Cycle_Type": cycle_type,
            "Ambient_Temp": ambient_temp,
            "Time_Stamp": time_stamp,
            "Time": time,
            "Voltage": voltage,
            "Current": current,
            "Temperature": temperature,
            "Capacity": capacity,
        }
    )
    all_cycles.append(df_cycle)

# 合并所有循环为一个 DataFrame
df_all = pd.concat(all_cycles, ignore_index=True)

# 保存为 CSV
csv_path = "B0018_parsed.csv"  # 输出路径
df_all.to_csv(csv_path, index=False)
print(f"CSV 文件已保存到: {csv_path}")

# 可选：打印前几行检查
print(df_all.head())
