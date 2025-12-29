import numpy as np


def generate_mock_eeg_data(n_samples=1000, n_channels=32, sampling_rate=250,
                           is_invasive=False, task_type="motor_imagery", difficulty_level=0.5):
    """
    生成模拟的侵入式或非侵入式运动想象脑电数据

    参数:
    n_samples: 样本数量
    n_channels: 通道数量
    sampling_rate: 采样率(Hz)
    is_invasive: 是否为侵入式数据
    task_type: 任务类型 ("motor_imagery" 或 "resting_state")
    difficulty_level: 分类难度级别 (0.0-1.0, 0.0最简单，1.0最难)

    返回:
    X: 脑电数据 [n_samples, n_channels, time_points]
    y: 标签 (0:左手想象, 1:右手想象)
    """

    time_points = 1000  # 4秒数据，250Hz采样率
    t = np.linspace(0, 4, time_points)

    X = []
    y = []

    for i in range(n_samples):
        # 随机生成标签
        label = np.random.randint(0, 2)

        # 每个通道的数据
        channel_data = []

        for ch in range(n_channels):
            # 个体差异：不同受试者的基线频率有差异
            alpha_freq_base = 10 + np.random.randn() * 1.5  # 个体差异
            beta_freq_base = 20 + np.random.randn() * 2.5  # 个体差异

            # 根据分类难度调整ERD强度
            erd_strength = 0.8 - (difficulty_level * 0.3)  # 难度越高，ERD效应越弱

            # 基线信号（alpha和beta节律）
            if task_type == "resting_state":
                # 静息态：alpha更强
                alpha_amplitude = 0.8 + np.random.randn() * 0.1
                beta_amplitude = 0.4 + np.random.randn() * 0.1

                baseline = (np.sin(2 * np.pi * alpha_freq_base * t) * alpha_amplitude +
                            np.sin(2 * np.pi * beta_freq_base * t) * beta_amplitude +
                            np.sin(2 * np.pi * (alpha_freq_base / 2) * t) * 0.3)  # theta波
            else:  # motor_imagery
                # 运动想象：beta相对更强
                alpha_amplitude = 0.5 + np.random.randn() * 0.1
                beta_amplitude = 0.3 + np.random.randn() * 0.1

                baseline = (np.sin(2 * np.pi * alpha_freq_base * t) * alpha_amplitude +
                            np.sin(2 * np.pi * beta_freq_base * t) * beta_amplitude)

            # 运动想象引起的ERD/ERS现象
            if task_type == "motor_imagery":
                # ERD开始时间有微小变化，模拟反应时间差异
                erd_start_time = 2.0 + np.random.randn() * 0.2  # 平均2秒开始，有变化

                # ERD空间分布：对侧半球更明显，但有一定扩散
                # 计算通道与大脑半球的关系
                hemisphere_factor = 1.0
                if ch < n_channels // 2:  # 假设前一半是右侧半球
                    if label == 0:  # 左手想象，对侧（右侧）半球
                        hemisphere_factor = 1.0
                    else:  # 右手想象，同侧（右侧）半球
                        hemisphere_factor = 0.3 + difficulty_level * 0.3  # 难度越大，同侧越明显
                else:  # 左侧半球
                    if label == 0:  # 左手想象，同侧（左侧）半球
                        hemisphere_factor = 0.3 + difficulty_level * 0.3  # 难度越大，同侧越明显
                    else:  # 右手想象，对侧（左侧）半球
                        hemisphere_factor = 1.0

                # ERD效应：高斯形状的时间窗口
                erd = np.exp(-((t - erd_start_time) ** 2) / 0.8) * erd_strength * hemisphere_factor

                # 应用ERD效应（在α和β频段）
                signal_ch = baseline * (1 - erd)

                # 在ERD之后可能有ERS反弹
                ers_start_time = erd_start_time + 0.5
                ers = np.exp(-((t - ers_start_time) ** 2) / 0.5) * 0.3 * erd_strength * hemisphere_factor
                signal_ch = signal_ch * (1 + ers)

            else:
                signal_ch = baseline

            # 添加噪声 - 根据侵入式/非侵入式有明显差异
            if is_invasive:
                # 侵入式数据：信噪比高，噪声小
                # 1. 高斯白噪声
                gaussian_noise = np.random.randn(time_points) * (0.05 + difficulty_level * 0.05)

                # 2. 轻微的系统噪声（例如放大器噪声）
                system_noise = np.random.randn(time_points) * 0.02 * np.sin(2 * np.pi * 60 * t)  # 轻微60Hz干扰

                # 3. 生理噪声（由于电极接触）
                contact_noise = np.random.randn(time_points) * 0.01 * (t / 4)  # 随时间变化的接触噪声

                noise = gaussian_noise + system_noise + contact_noise

                # 信噪比：约20-30dB

            else:
                # 非侵入式数据：信噪比低，噪声大，更多伪迹
                # 1. 高斯白噪声（比侵入式大得多）
                gaussian_noise = np.random.randn(time_points) * (0.3 + difficulty_level * 0.2)

                # 2. 工频干扰（50Hz）及其谐波
                powerline_noise = (np.sin(2 * np.pi * 50 * t) * 0.25 +
                                   np.sin(2 * np.pi * 100 * t) * 0.1 +
                                   np.sin(2 * np.pi * 150 * t) * 0.05)

                # 3. 基线漂移（低频漂移）
                baseline_drift = np.random.randn(time_points) * 0.15 * np.sin(2 * np.pi * 0.5 * t)

                # 4. 肌电伪迹（高频突发噪声）
                emg_noise = np.zeros(time_points)
                # 随机添加一些突发肌电
                for _ in range(np.random.randint(1, 4)):
                    start_idx = np.random.randint(0, time_points - 100)
                    duration = np.random.randint(20, 80)
                    emg_amplitude = np.random.randn() * 0.4
                    emg_noise[start_idx:start_idx + duration] += np.random.randn(duration) * emg_amplitude

                # 5. 眼电伪迹（前部通道更明显）
                if ch < 8:  # 前部通道更容易受眼电影响
                    # 眨眼伪迹（缓慢的大幅度变化）
                    blink_artifact = np.zeros(time_points)
                    for _ in range(np.random.randint(1, 3)):
                        blink_center = np.random.randint(200, 800)
                        blink_width = np.random.randint(30, 80)
                        blink_amplitude = np.random.randn() * 1.5
                        # 修复：确保blink_center是整数，使用正确的索引
                        blink_center_idx = int(blink_center)
                        blink_width_sec = blink_width / sampling_rate
                        # 使用时间轴t计算高斯函数
                        blink_artifact += blink_amplitude * np.exp(
                            -((t - blink_center_idx / sampling_rate) ** 2) / (blink_width_sec ** 2))

                    # 眼动伪迹 - 修复形状不匹配问题
                    saccade_artifact = np.zeros(time_points)
                    if np.random.rand() < 0.3:  # 30%的概率有眼动
                        saccade_time = np.random.randint(300, 700)
                        # 修复：确保切片长度匹配
                        remaining_points = time_points - saccade_time
                        saccade_artifact[saccade_time:] = np.random.randn() * 0.5 * np.linspace(0, 1,
                                                                                                remaining_points) * 0.1

                    eog_noise = blink_artifact + saccade_artifact
                else:
                    eog_noise = np.zeros(time_points)

                noise = (gaussian_noise + powerline_noise + baseline_drift +
                         emg_noise + eog_noise)

                # 信噪比：约0-10dB

            signal_ch += noise

            # 添加通道间相关性（空间相关性）
            if ch > 0:
                # 相邻通道有相关性
                correlation_strength = 0.1 + 0.05 * np.sin(ch * np.pi / n_channels)
                signal_ch += correlation_strength * channel_data[ch - 1][-time_points:]

            channel_data.append(signal_ch)

        # 添加全局噪声成分（例如参考电极噪声）
        if not is_invasive:
            # 非侵入式有更多全局噪声
            global_noise = np.random.randn(time_points) * 0.1
            for ch in range(n_channels):
                channel_data[ch] += global_noise * (0.5 + 0.5 * np.random.rand())

        X.append(np.array(channel_data))
        y.append(label)

    return np.array(X), np.array(y)