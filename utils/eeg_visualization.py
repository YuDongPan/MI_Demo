import numpy as np
import matplotlib.pyplot as plt
from scipy import signal
import seaborn as sns
from matplotlib.gridspec import GridSpec

plt.rcParams["font.family"] = "SimHei"  # 解决中文显示
plt.rcParams["axes.unicode_minus"] = False


def visualize_eeg_comparison(sample1, sample2, sampling_rate=250,
                             channel_idx=0, title1="Sample 1", title2="Sample 2",
                             save_path=None, figsize=(18, 12)):
    """
    可视化两个EEG样本的对比

    参数:
    sample1: 第一个样本数据 [n_channels, time_points]
    sample2: 第二个样本数据 [n_channels, time_points]
    sampling_rate: 采样率
    channel_idx: 要显示的通道索引
    title1: 第一个样本的标题
    title2: 第二个样本的标题
    save_path: 保存路径，如果为None则不保存
    figsize: 图形大小
    """

    fig = plt.figure(figsize=figsize)
    gs = GridSpec(3, 4, figure=fig)

    # 设置时间轴
    time_points = sample1.shape[1]
    t = np.linspace(0, 4, time_points)

    # 1. 时域信号对比
    ax1 = fig.add_subplot(gs[0, 0:2])
    ax1.plot(t, sample1[channel_idx], 'b-', linewidth=1.5, alpha=0.8)
    ax1.set_title(f'{title1} - 时域信号 (通道 {channel_idx})')
    ax1.set_xlabel('时间 (秒)')
    ax1.set_ylabel('幅度 (μV)')
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim([0, 4])

    ax2 = fig.add_subplot(gs[0, 2:4])
    ax2.plot(t, sample2[channel_idx], 'r-', linewidth=1.5, alpha=0.8)
    ax2.set_title(f'{title2} - 时域信号 (通道 {channel_idx})')
    ax2.set_xlabel('时间 (秒)')
    ax2.set_ylabel('幅度 (μV)')
    ax2.grid(True, alpha=0.3)
    ax2.set_xlim([0, 4])

    # 2. 功率谱密度对比
    f1, Pxx1 = signal.welch(sample1[channel_idx], fs=sampling_rate, nperseg=128)
    f2, Pxx2 = signal.welch(sample2[channel_idx], fs=sampling_rate, nperseg=128)

    ax3 = fig.add_subplot(gs[1, 0:2])
    ax3.semilogy(f1, Pxx1, 'b-', linewidth=1.5, alpha=0.8)
    ax3.set_title(f'{title1} - 功率谱密度')
    ax3.set_xlabel('频率 (Hz)')
    ax3.set_ylabel('功率谱密度')
    ax3.set_xlim([0, 50])
    ax3.grid(True, alpha=0.3)

    # 标记频带
    ax3.axvspan(8, 13, alpha=0.2, color='green', label='α频带')
    ax3.axvspan(13, 30, alpha=0.2, color='orange', label='β频带')
    ax3.legend()

    ax4 = fig.add_subplot(gs[1, 2:4])
    ax4.semilogy(f2, Pxx2, 'r-', linewidth=1.5, alpha=0.8)
    ax4.set_title(f'{title2} - 功率谱密度')
    ax4.set_xlabel('频率 (Hz)')
    ax4.set_ylabel('功率谱密度')
    ax4.set_xlim([0, 50])
    ax4.grid(True, alpha=0.3)

    ax4.axvspan(8, 13, alpha=0.2, color='green', label='α频带')
    ax4.axvspan(13, 30, alpha=0.2, color='orange', label='β频带')
    ax4.legend()

    # 3. 多通道时域图
    ax5 = fig.add_subplot(gs[2, 0:2])
    n_channels_show = min(8, sample1.shape[0])
    offset = 20

    for i in range(n_channels_show):
        ax5.plot(t, sample1[i] + i * offset, 'b-', linewidth=0.8, alpha=0.7)

    ax5.set_title(f'{title1} - 多通道时域信号')
    ax5.set_xlabel('时间 (秒)')
    ax5.set_ylabel('通道 (偏移显示)')
    ax5.set_yticks(np.arange(n_channels_show) * offset)
    ax5.set_yticklabels([f'Ch{i}' for i in range(n_channels_show)])
    ax5.grid(True, alpha=0.3)
    ax5.set_xlim([0, 4])

    ax6 = fig.add_subplot(gs[2, 2:4])
    for i in range(n_channels_show):
        ax6.plot(t, sample2[i] + i * offset, 'r-', linewidth=0.8, alpha=0.7)

    ax6.set_title(f'{title2} - 多通道时域信号')
    ax6.set_xlabel('时间 (秒)')
    ax6.set_ylabel('通道 (偏移显示)')
    ax6.set_yticks(np.arange(n_channels_show) * offset)
    ax6.set_yticklabels([f'Ch{i}' for i in range(n_channels_show)])
    ax6.grid(True, alpha=0.3)
    ax6.set_xlim([0, 4])

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"图像已保存到: {save_path}")

    plt.show()


def plot_time_frequency_analysis(eeg_data, channel_idx=0, sampling_rate=250,
                                 title="时频分析", save_path=None):
    """
    绘制单个通道的时频分析图

    参数:
    eeg_data: EEG数据 [n_channels, time_points]
    channel_idx: 通道索引
    sampling_rate: 采样率
    title: 图像标题
    save_path: 保存路径
    """

    signal_data = eeg_data[channel_idx]
    time_points = len(signal_data)
    t = np.linspace(0, 4, time_points)

    fig, axes = plt.subplots(2, 2, figsize=(15, 10))

    # 1. 时域信号
    axes[0, 0].plot(t, signal_data, 'b-', linewidth=1.2)
    axes[0, 0].set_title(f'时域信号 (通道 {channel_idx})')
    axes[0, 0].set_xlabel('时间 (秒)')
    axes[0, 0].set_ylabel('幅度 (μV)')
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].set_xlim([0, 4])

    # 2. 功率谱密度
    f, Pxx = signal.welch(signal_data, fs=sampling_rate, nperseg=256)
    axes[0, 1].semilogy(f, Pxx, 'g-', linewidth=1.5)
    axes[0, 1].set_title('功率谱密度')
    axes[0, 1].set_xlabel('频率 (Hz)')
    axes[0, 1].set_ylabel('功率谱密度')
    axes[0, 1].set_xlim([0, 50])
    axes[0, 1].grid(True, alpha=0.3)

    # 标记频带
    bands = {'δ(0.5-4Hz)': (0.5, 4, 'red'),
             'θ(4-8Hz)': (4, 8, 'orange'),
             'α(8-13Hz)': (8, 13, 'green'),
             'β(13-30Hz)': (13, 30, 'blue'),
             'γ(>30Hz)': (30, 45, 'purple')}

    for band_name, (f_low, f_high, color) in bands.items():
        if f_low < 50:
            axes[0, 1].axvspan(f_low, f_high, alpha=0.2, color=color, label=band_name)

    axes[0, 1].legend()

    # 3. 频谱图
    frequencies, times, Sxx = signal.spectrogram(signal_data, fs=sampling_rate,
                                                 nperseg=128, noverlap=64)
    pcm = axes[1, 0].pcolormesh(times, frequencies, 10 * np.log10(Sxx),
                                shading='gouraud', cmap='jet')
    axes[1, 0].set_title('频谱图')
    axes[1, 0].set_xlabel('时间 (秒)')
    axes[1, 0].set_ylabel('频率 (Hz)')
    axes[1, 0].set_ylim([0, 50])
    fig.colorbar(pcm, ax=axes[1, 0], label='功率 (dB)')

    # 4. 带通滤波后的信号
    # 设计带通滤波器 (8-30Hz，运动想象相关频带)
    nyquist = sampling_rate / 2
    low = 8 / nyquist
    high = 30 / nyquist
    b, a = signal.butter(4, [low, high], btype='band')
    filtered_signal = signal.filtfilt(b, a, signal_data)

    axes[1, 1].plot(t, filtered_signal, 'purple', linewidth=1.2)
    axes[1, 1].set_title('带通滤波信号 (8-30Hz)')
    axes[1, 1].set_xlabel('时间 (秒)')
    axes[1, 1].set_ylabel('幅度 (μV)')
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].set_xlim([0, 4])

    plt.suptitle(title, fontsize=16, y=1.02)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"时频分析图已保存到: {save_path}")

    plt.show()


def plot_feature_importance(feature_names, importance_scores,
                            top_n=20, title="特征重要性", save_path=None):
    """
    绘制特征重要性条形图

    参数:
    feature_names: 特征名称列表
    importance_scores: 特征重要性分数
    top_n: 显示前N个最重要的特征
    title: 图像标题
    save_path: 保存路径
    """

    # 获取最重要的特征
    indices = np.argsort(importance_scores)[-top_n:]

    plt.figure(figsize=(12, 8))
    bars = plt.barh(range(top_n), importance_scores[indices])
    plt.yticks(range(top_n), [feature_names[i] for i in indices])
    plt.xlabel('重要性分数')
    plt.title(title)
    plt.grid(True, alpha=0.3, axis='x')

    # 为条形图添加颜色渐变
    for i, bar in enumerate(bars):
        bar.set_color(plt.cm.viridis(i / top_n))

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"特征重要性图已保存到: {save_path}")

    plt.show()


def plot_confusion_matrix(cm, class_names, title="混淆矩阵", save_path=None):
    """
    绘制混淆矩阵热力图

    参数:
    cm: 混淆矩阵
    class_names: 类别名称列表
    title: 图像标题
    save_path: 保存路径
    """

    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names,
                yticklabels=class_names)
    plt.title(title)
    plt.ylabel('真实标签')
    plt.xlabel('预测标签')

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"混淆矩阵已保存到: {save_path}")

    plt.show()


def plot_erd_ers_pattern(eeg_data_left, eeg_data_right, channel_idx=0,
                         sampling_rate=250, title="ERD/ERS模式", save_path=None):
    """
    绘制左手和右手想象时的ERD/ERS模式

    参数:
    eeg_data_left: 左手想象的EEG数据 [n_samples, n_channels, time_points]
    eeg_data_right: 右手想象的EEG数据 [n_samples, n_channels, time_points]
    channel_idx: 通道索引
    sampling_rate: 采样率
    title: 图像标题
    save_path: 保存路径
    """

    # 计算平均信号
    avg_left = np.mean(eeg_data_left[:, channel_idx, :], axis=0)
    avg_right = np.mean(eeg_data_right[:, channel_idx, :], axis=0)

    time_points = avg_left.shape[0]
    t = np.linspace(0, 4, time_points)

    # 计算频谱功率变化
    def compute_band_power(signal_data, band=(8, 13)):
        f, Pxx = signal.welch(signal_data, fs=sampling_rate, nperseg=128)
        band_mask = (f >= band[0]) & (f <= band[1])
        return np.sum(Pxx[band_mask])

    # 滑动窗口分析
    window_size = 250  # 1秒窗口
    step_size = 50  # 0.2秒步长
    n_windows = (time_points - window_size) // step_size + 1

    alpha_power_left = []
    alpha_power_right = []
    beta_power_left = []
    beta_power_right = []
    window_times = []

    for i in range(n_windows):
        start_idx = i * step_size
        end_idx = start_idx + window_size
        window_time = t[start_idx + window_size // 2]

        # 计算左侧信号
        window_signal_left = avg_left[start_idx:end_idx]
        alpha_power_left.append(compute_band_power(window_signal_left, (8, 13)))
        beta_power_left.append(compute_band_power(window_signal_left, (13, 30)))

        # 计算右侧信号
        window_signal_right = avg_right[start_idx:end_idx]
        alpha_power_right.append(compute_band_power(window_signal_right, (8, 13)))
        beta_power_right.append(compute_band_power(window_signal_right, (13, 30)))

        window_times.append(window_time)

    # 归一化功率
    alpha_power_left = np.array(alpha_power_left) / np.max(alpha_power_left)
    alpha_power_right = np.array(alpha_power_right) / np.max(alpha_power_right)
    beta_power_left = np.array(beta_power_left) / np.max(beta_power_left)
    beta_power_right = np.array(beta_power_right) / np.max(beta_power_right)

    fig, axes = plt.subplots(2, 2, figsize=(15, 10))

    # 1. 平均时域信号
    axes[0, 0].plot(t, avg_left, 'b-', linewidth=1.5, label='左手想象')
    axes[0, 0].plot(t, avg_right, 'r-', linewidth=1.5, label='右手想象')
    axes[0, 0].set_title('平均时域信号')
    axes[0, 0].set_xlabel('时间 (秒)')
    axes[0, 0].set_ylabel('幅度 (μV)')
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].legend()
    axes[0, 0].axvline(x=2, color='gray', linestyle='--', alpha=0.7, label='提示时刻')

    # 2. α波段功率变化
    axes[0, 1].plot(window_times, alpha_power_left, 'b-', linewidth=2, label='左手想象')
    axes[0, 1].plot(window_times, alpha_power_right, 'r-', linewidth=2, label='右手想象')
    axes[0, 1].set_title('α波段(8-13Hz)功率变化')
    axes[0, 1].set_xlabel('时间 (秒)')
    axes[0, 1].set_ylabel('归一化功率')
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].legend()
    axes[0, 1].axvline(x=2, color='gray', linestyle='--', alpha=0.7)
    axes[0, 1].fill_between(window_times, alpha_power_left, alpha_power_right,
                            where=(alpha_power_left > alpha_power_right),
                            alpha=0.3, color='blue', label='左手更强')
    axes[0, 1].fill_between(window_times, alpha_power_left, alpha_power_right,
                            where=(alpha_power_left <= alpha_power_right),
                            alpha=0.3, color='red', label='右手更强')

    # 3. β波段功率变化
    axes[1, 0].plot(window_times, beta_power_left, 'b-', linewidth=2, label='左手想象')
    axes[1, 0].plot(window_times, beta_power_right, 'r-', linewidth=2, label='右手想象')
    axes[1, 0].set_title('β波段(13-30Hz)功率变化')
    axes[1, 0].set_xlabel('时间 (秒)')
    axes[1, 0].set_ylabel('归一化功率')
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].legend()
    axes[1, 0].axvline(x=2, color='gray', linestyle='--', alpha=0.7)
    axes[1, 0].fill_between(window_times, beta_power_left, beta_power_right,
                            where=(beta_power_left > beta_power_right),
                            alpha=0.3, color='blue')
    axes[1, 0].fill_between(window_times, beta_power_left, beta_power_right,
                            where=(beta_power_left <= beta_power_right),
                            alpha=0.3, color='red')

    # 4. 功率差异图
    alpha_diff = alpha_power_left - alpha_power_right
    beta_diff = beta_power_left - beta_power_right

    axes[1, 1].plot(window_times, alpha_diff, 'g-', linewidth=2, label='α波段差异')
    axes[1, 1].plot(window_times, beta_diff, 'orange', linewidth=2, label='β波段差异')
    axes[1, 1].set_title('功率差异 (左手 - 右手)')
    axes[1, 1].set_xlabel('时间 (秒)')
    axes[1, 1].set_ylabel('功率差异')
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].legend()
    axes[1, 1].axhline(y=0, color='gray', linestyle='-', alpha=0.5)
    axes[1, 1].axvline(x=2, color='gray', linestyle='--', alpha=0.7)
    axes[1, 1].fill_between(window_times, 0, alpha_diff, where=(alpha_diff > 0),
                            alpha=0.3, color='green')
    axes[1, 1].fill_between(window_times, 0, alpha_diff, where=(alpha_diff <= 0),
                            alpha=0.3, color='red')

    plt.suptitle(f'{title} - 通道 {channel_idx}', fontsize=16, y=1.02)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"ERD/ERS模式图已保存到: {save_path}")

    plt.show()


def plot_snr_comparison(invasive_snr_info, noninvasive_snr_info, save_path=None):
    """
    比较侵入式和非侵入式数据的信噪比

    参数:
    invasive_snr_info: 侵入式SNR信息
    noninvasive_snr_info: 非侵入式SNR信息
    save_path: 保存路径
    """

    fig, axes = plt.subplots(2, 2, figsize=(15, 10))

    # 1. SNR分布比较
    axes[0, 0].bar(['Invasive', 'Non-invasive'],
                   [invasive_snr_info['mean_snr_db'], noninvasive_snr_info['mean_snr_db']],
                   color=['blue', 'red'])
    axes[0, 0].set_ylabel('平均SNR (dB)')
    axes[0, 0].set_title('平均信噪比比较')
    axes[0, 0].grid(True, alpha=0.3, axis='y')

    # 在柱状图上添加数值
    axes[0, 0].text(0, invasive_snr_info['mean_snr_db'] + 0.5,
                    f"{invasive_snr_info['mean_snr_db']:.2f} dB",
                    ha='center', fontweight='bold')
    axes[0, 0].text(1, noninvasive_snr_info['mean_snr_db'] + 0.5,
                    f"{noninvasive_snr_info['mean_snr_db']:.2f} dB",
                    ha='center', fontweight='bold')

    # 2. 通道SNR对比
    channels = range(len(invasive_snr_info['snr_per_channel']))
    axes[0, 1].plot(channels, invasive_snr_info['snr_per_channel'], 'b-', label='Invasive', linewidth=2)
    axes[0, 1].plot(channels, noninvasive_snr_info['snr_per_channel'], 'r-', label='Non-invasive', linewidth=2)
    axes[0, 1].set_xlabel('通道编号')
    axes[0, 1].set_ylabel('SNR (dB)')
    axes[0, 1].set_title('各通道信噪比对比')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)

    # 3. 噪声功率对比
    axes[1, 0].plot(channels, invasive_snr_info['noise_power_per_channel'], 'b-', label='Invasive', linewidth=2)
    axes[1, 0].plot(channels, noninvasive_snr_info['noise_power_per_channel'], 'r-', label='Non-invasive', linewidth=2)
    axes[1, 0].set_xlabel('通道编号')
    axes[1, 0].set_ylabel('噪声功率')
    axes[1, 0].set_title('各通道噪声功率对比')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)

    # 4. 分类难度指标对比
    difficulty_metrics = {
        '侵入式': invasive_snr_info['classification_difficulty'],
        '非侵入式': noninvasive_snr_info['classification_difficulty'],
        '对侧比(左手)': [invasive_snr_info['contralateral_ratio_left'],
                         noninvasive_snr_info['contralateral_ratio_left']],
        '对侧比(右手)': [invasive_snr_info['contralateral_ratio_right'],
                         noninvasive_snr_info['contralateral_ratio_right']]
    }

    x = np.arange(len(difficulty_metrics))
    width = 0.35

    axes[1, 1].bar(x - width / 2,
                   [invasive_snr_info['classification_difficulty'],
                    invasive_snr_info['contralateral_ratio_left'],
                    invasive_snr_info['contralateral_ratio_right'],
                    0],  # 最后一个为占位
                   width, label='Invasive', color='blue')

    axes[1, 1].bar(x + width / 2,
                   [noninvasive_snr_info['classification_difficulty'],
                    noninvasive_snr_info['contralateral_ratio_left'],
                    noninvasive_snr_info['contralateral_ratio_right'],
                    0],  # 最后一个为占位
                   width, label='Non-invasive', color='red')

    axes[1, 1].set_xlabel('指标')
    axes[1, 1].set_ylabel('值')
    axes[1, 1].set_title('分类难度相关指标对比')
    axes[1, 1].set_xticks(x[:3])
    axes[1, 1].set_xticklabels(['分类难度', '左手对侧比', '右手对侧比'])
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3, axis='y')

    plt.suptitle('侵入式 vs 非侵入式脑电信号质量对比', fontsize=16)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"信噪比对比图已保存到: {save_path}")

    plt.show()

def calculate_snr_statistics(eeg_data, labels, is_invasive=True):
    """
    计算EEG数据的信噪比统计信息

    参数:
    eeg_data: EEG数据 [n_samples, n_channels, time_points]
    labels: 标签
    is_invasive: 是否为侵入式数据

    返回:
    snr_info: 信噪比统计信息字典
    """

    n_samples, n_channels, time_points = eeg_data.shape

    # 分离左右手想象数据
    left_indices = np.where(labels == 0)[0]
    right_indices = np.where(labels == 1)[0]

    left_data = eeg_data[left_indices]
    right_data = eeg_data[right_indices]

    # 计算任务相关信号（左右手差异）
    task_signal = np.mean(left_data[:, :, 500:750], axis=(0, 2)) - np.mean(right_data[:, :, 500:750], axis=(0, 2))

    # 计算噪声（使用静息期或整个信号）
    noise_power_per_channel = []
    snr_per_channel = []

    for ch in range(n_channels):
        # 计算噪声（使用信号的方差减去任务相关成分）
        channel_signals = eeg_data[:, ch, :]
        noise_power = np.var(channel_signals, axis=1).mean()

        # 估计信号功率（任务相关成分）
        # 这里我们使用任务期间的信号变化作为信号估计
        task_period_signal = eeg_data[:, ch, 500:750]
        rest_period_signal = eeg_data[:, ch, 0:250]

        signal_power = np.var(task_period_signal, axis=1).mean() - np.var(rest_period_signal, axis=1).mean()

        # 避免负值
        signal_power = max(signal_power, 1e-10)

        # 计算SNR（分贝）
        snr_db = 10 * np.log10(signal_power / (noise_power + 1e-10))

        noise_power_per_channel.append(noise_power)
        snr_per_channel.append(snr_db)

    # 计算分类难度指标
    left_mean = np.mean(left_data, axis=0)
    right_mean = np.mean(right_data, axis=0)

    # 计算类间距离（基于特定频带）
    from scipy import signal

    def compute_band_power(data, band=(8, 13)):
        """计算特定频带的平均功率"""
        f, psd = signal.welch(data, fs=250, nperseg=128)
        band_mask = (f >= band[0]) & (f <= band[1])
        return np.mean(psd[band_mask])

    # 计算C3和C4通道的alpha功率差异（这是运动想象的关键指标）
    # 假设通道16是C3（左侧感觉运动皮层），通道0是C4（右侧感觉运动皮层）
    c3_idx = min(16, n_channels - 1)
    c4_idx = min(0, n_channels - 1)

    left_alpha_c3 = compute_band_power(left_mean[c3_idx, 500:750], (8, 13))
    left_alpha_c4 = compute_band_power(left_mean[c4_idx, 500:750], (8, 13))
    right_alpha_c3 = compute_band_power(right_mean[c3_idx, 500:750], (8, 13))
    right_alpha_c4 = compute_band_power(right_mean[c4_idx, 500:750], (8, 13))

    # 计算对侧/同侧alpha比值（这是ERD的指标）
    contralateral_ratio_left = left_alpha_c4 / (left_alpha_c3 + 1e-10)  # 左手想象，对侧是右侧(C4)
    contralateral_ratio_right = right_alpha_c3 / (right_alpha_c4 + 1e-10)  # 右手想象，对侧是左侧(C3)

    classification_difficulty = 1.0 / (
                abs(contralateral_ratio_left - 1.0) + abs(contralateral_ratio_right - 1.0) + 1e-10)

    snr_info = {
        'mean_snr_db': np.mean(snr_per_channel),
        'std_snr_db': np.std(snr_per_channel),
        'min_snr_db': np.min(snr_per_channel),
        'max_snr_db': np.max(snr_per_channel),
        'snr_per_channel': snr_per_channel,
        'noise_power_per_channel': noise_power_per_channel,
        'classification_difficulty': classification_difficulty,
        'contralateral_ratio_left': contralateral_ratio_left,
        'contralateral_ratio_right': contralateral_ratio_right,
        'is_invasive': is_invasive,
        'expected_accuracy_range': {
            'invasive': (85, 98) if is_invasive else (60, 85),
            'noninvasive': (60, 85) if not is_invasive else (85, 98)
        }
    }

    return snr_info