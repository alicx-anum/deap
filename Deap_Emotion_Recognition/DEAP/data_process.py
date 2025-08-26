# @Time : 2024/4/6
# 使用并行处理和向量化窗口加速PPG+GSR数据处理

import neurokit2 as nk
import numpy as np
import _pickle as pickle
from concurrent.futures import ThreadPoolExecutor
from sklearn.preprocessing import StandardScaler


# --------------------------
# 向量化滑动窗口函数
def vectorized_sliding_window(data, window_size, step):
    """生成滑动窗口，避免循环"""
    if len(data) < window_size:
        return np.array([])  # 忽略不完整窗口
    num_windows = (len(data) - window_size) // step + 1
    shape = (num_windows, window_size)
    strides = (data.strides[0] * step, data.strides[0])
    return np.lib.stride_tricks.as_strided(data, shape=shape, strides=strides)


# --------------------------
# 并行处理PPG和GSR信号
def process_signals(ppg_raw, gsr_raw, sampling_rate=128):
    """并行处理双通道信号，返回清洗后的数据"""
    with ThreadPoolExecutor(max_workers=2) as executor:
        # PPG
        ppg_future = executor.submit(
            nk.ppg_process, ppg_raw, sampling_rate=sampling_rate
        )
        # GSR
        gsr_future = executor.submit(
            nk.eda_process, gsr_raw, sampling_rate=sampling_rate
        )

        # PPG结果
        ppg_signals, _ = ppg_future.result()
        ppg_clean = ppg_signals['PPG_Clean'].values[384:]  # 去前3秒

        # GSR结果
        gsr_signals, _ = gsr_future.result()
        gsr_clean = gsr_signals['EDA_Clean'].values[384:]

    return ppg_clean, gsr_clean



window_size = 1280  # 窗口大小
step = 1280  # 无重叠

subsequences = []  # 存储合并信号
subsequence_labels_V = []  # 效价标签
subsequence_labels_A = []  # 唤醒标签

for i in range(1, 23):  # 处理前22个被试
    subject_id = f"{i:02d}"
    file_path = f'F:/研0/data_preprocessed_python/s{subject_id}.dat'

    with open(file_path, 'rb') as f:
        data = pickle.load(f, encoding='iso-8859-1')

    for j in range(40):  # 每个被试40个实验试次
        # 并行处理信号
        ppg_clean, gsr_clean = process_signals(
            data["data"][j][38],  # PPG通道
            data["data"][j][36]  # GSR通道
        )

        # 生成向量化窗口（PPG和GSR需等长）
        ppg_windows = vectorized_sliding_window(ppg_clean, window_size, step)
        gsr_windows = vectorized_sliding_window(gsr_clean, window_size, step)
        min_length = min(len(ppg_windows), len(gsr_windows))

        if min_length == 0:
            continue  # 跳过无有效窗口的试次

        # 预分配内存合并数据
        combined = np.empty((min_length, 2560), dtype=np.float32)
        combined[:, :1280] = ppg_windows[:min_length]
        combined[:, 1280:] = gsr_windows[:min_length]
        subsequences.extend(combined)

        # 添加标签（每个窗口对应同一试次的标签）
        valence, arousal = data['labels'][j][:2]
        subsequence_labels_V.extend([valence] * min_length)
        subsequence_labels_A.extend([arousal] * min_length)

    print(f"Subject {subject_id} 处理完成")

# --------------------------
# 分通道标准化
subsequences = np.array(subsequences)
ppg_data = subsequences[:, :1280]
gsr_data = subsequences[:, 1280:]

# 并行标准化
with ThreadPoolExecutor() as executor:
    scaler_ppg = StandardScaler()
    scaler_gsr = StandardScaler()
    futures = [
        executor.submit(scaler_ppg.fit_transform, ppg_data),
        executor.submit(scaler_gsr.fit_transform, gsr_data)
    ]
    norm_ppg = futures[0].result()
    norm_gsr = futures[1].result()

normalized_data = np.hstack([norm_ppg, norm_gsr])

# --------------------------
# 保存数据（含标签）
labels_V = np.array(subsequence_labels_V).reshape(-1, 1)
labels_A = np.array(subsequence_labels_A).reshape(-1, 1)
final_data = np.hstack([normalized_data, labels_V, labels_A])

np.savetxt('./stride_1s/combined_signals_optimized.csv', final_data, delimiter=',')

# --------------------------
# 二值化标签
binary_labels = (final_data[:, -2:] > 5).astype(int)
final_data[:, -2:] = binary_labels
np.savetxt('./stride_1s/combined_signals_binary_optimized.csv', final_data, delimiter=',', fmt='%d')