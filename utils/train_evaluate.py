import numpy as np
from scipy import signal
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score


def extract_features(eeg_data, sampling_rate=250):
    """
    提取脑电信号特征

    参数:
    eeg_data: 脑电数据 [n_samples, n_channels, time_points]
    sampling_rate: 采样率

    返回:
    features: 提取的特征 [n_samples, n_features]
    feature_names: 特征名称列表
    """
    n_samples, n_channels, time_points = eeg_data.shape
    features = []
    feature_names = []

    for i in range(n_samples):
        sample_features = []

        for ch in range(n_channels):
            signal_ch = eeg_data[i, ch, :]

            # 1. 时域特征
            # 均值
            mean_val = np.mean(signal_ch)
            # 方差
            var_val = np.var(signal_ch)
            # 标准差
            std_val = np.std(signal_ch)
            # 峰度
            kurtosis_val = np.mean((signal_ch - mean_val) ** 4) / (std_val ** 4)
            # 偏度
            skewness_val = np.mean((signal_ch - mean_val) ** 3) / (std_val ** 3)

            sample_features.extend([mean_val, var_val, std_val, kurtosis_val, skewness_val])

            if i == 0:  # 只在第一次迭代时生成特征名称
                feature_names.extend([f'Ch{ch}_Mean', f'Ch{ch}_Var', f'Ch{ch}_Std',
                                      f'Ch{ch}_Kurtosis', f'Ch{ch}_Skewness'])

            # 2. Hjorth参数
            diff1 = np.diff(signal_ch)
            diff2 = np.diff(diff1)

            activity = var_val
            mobility = np.std(diff1) / (np.std(signal_ch) + 1e-10)
            complexity = (np.std(diff2) / (np.std(diff1) + 1e-10)) / (mobility + 1e-10)

            sample_features.extend([activity, mobility, complexity])

            if i == 0:
                feature_names.extend([f'Ch{ch}_Activity', f'Ch{ch}_Mobility', f'Ch{ch}_Complexity'])

            # 3. 频域特征
            f, psd = signal.welch(signal_ch, fs=sampling_rate, nperseg=64)

            # 各频带功率
            bands = {
                'delta': (0.5, 4),
                'theta': (4, 8),
                'alpha': (8, 13),
                'beta': (13, 30),
                'gamma': (30, 45)
            }

            for band_name, (f_low, f_high) in bands.items():
                band_mask = (f >= f_low) & (f <= f_high)
                if np.any(band_mask):
                    band_power = np.sum(psd[band_mask])
                    sample_features.append(band_power)

                    if i == 0:
                        feature_names.append(f'Ch{ch}_{band_name}_Power')

            # 总功率
            total_power = np.sum(psd[f <= 45])
            sample_features.append(total_power)

            if i == 0:
                feature_names.append(f'Ch{ch}_Total_Power')

            # 峰值频率
            if len(psd) > 0:
                peak_freq = f[np.argmax(psd)]
                sample_features.append(peak_freq)

                if i == 0:
                    feature_names.append(f'Ch{ch}_Peak_Freq')

        features.append(sample_features)

    return np.array(features), feature_names


def train_and_evaluate_model(features, labels, model_type='svm', test_size=0.3,
                             random_state=42, return_model=False):
    """
    训练并评估分类模型

    参数:
    features: 特征矩阵
    labels: 标签
    model_type: 模型类型 ('svm' 或 'random_forest')
    test_size: 测试集比例
    random_state: 随机种子
    return_model: 是否返回训练好的模型

    返回:
    如果return_model为True，返回(模型, 结果字典)
    否则返回结果字典
    """

    # 划分训练集和测试集
    X_train, X_test, y_train, y_test = train_test_split(
        features, labels, test_size=test_size, random_state=random_state, stratify=labels
    )

    # 标准化特征
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # 选择模型
    if model_type == 'svm':
        model = SVC(kernel='rbf', C=1.0, gamma='scale', random_state=random_state)
    elif model_type == 'random_forest':
        model = RandomForestClassifier(n_estimators=100, random_state=random_state)
    else:
        raise ValueError(f"不支持的模型类型: {model_type}")

    # 训练模型
    model.fit(X_train_scaled, y_train)

    # 预测
    y_pred = model.predict(X_test_scaled)
    y_pred_train = model.predict(X_train_scaled)

    # 评估
    test_accuracy = accuracy_score(y_test, y_pred)
    train_accuracy = accuracy_score(y_train, y_pred_train)

    # 获取特征重要性（如果可用）
    feature_importance = None
    if hasattr(model, 'feature_importances_'):
        feature_importance = model.feature_importances_
    elif hasattr(model, 'coef_'):
        feature_importance = np.abs(model.coef_[0])

    # 结果字典
    results = {
        'model': model,
        'scaler': scaler,
        'X_train': X_train_scaled,
        'X_test': X_test_scaled,
        'y_train': y_train,
        'y_test': y_test,
        'y_pred': y_pred,
        'y_pred_train': y_pred_train,
        'test_accuracy': test_accuracy,
        'train_accuracy': train_accuracy,
        'feature_importance': feature_importance,
        'classification_report': classification_report(y_test, y_pred, output_dict=True),
        'confusion_matrix': confusion_matrix(y_test, y_pred)
    }

    if return_model:
        return model, results
    else:
        return results


def classify_motor_imagery(eeg_data, labels, feature_names=None, model_type='svm',
                           sampling_rate=250, test_size=0.3, random_state=42,
                           data_type="未知类型", return_all=False):
    """
    对运动想象（左手vs右手）进行分类

    参数:
    eeg_data: 脑电数据
    labels: 运动想象标签
    feature_names: 可选的预定义特征名称
    model_type: 模型类型
    sampling_rate: 采样率
    test_size: 测试集比例
    random_state: 随机种子
    data_type: 数据类型描述
    return_all: 是否返回所有中间结果

    返回:
    如果return_all为False，返回(模型, 准确率)
    否则返回(模型, 结果字典, 特征, 特征名称)
    """

    # 提取特征
    features, extracted_feature_names = extract_features(eeg_data, sampling_rate)

    # 使用提供的特征名称或提取的特征名称
    if feature_names is None:
        feature_names = extracted_feature_names

    # 训练和评估模型
    model, results = train_and_evaluate_model(
        features, labels, model_type=model_type,
        test_size=test_size, random_state=random_state,
        return_model=True
    )

    # 打印结果
    print(f"\n{'=' * 60}")
    print(f"{data_type}运动想象分类结果")
    print(f"{'=' * 60}")
    print(f"模型类型: {model_type}")
    print(f"训练集准确率: {results['train_accuracy']:.4f}")
    print(f"测试集准确率: {results['test_accuracy']:.4f}")
    print(f"\n详细分类报告:")
    print(classification_report(results['y_test'], results['y_pred'],
                                target_names=['左手想象', '右手想象']))

    if return_all:
        return model, results, features, feature_names
    else:
        return model, results['test_accuracy']