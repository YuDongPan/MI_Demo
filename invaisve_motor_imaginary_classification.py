#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
侵入式运动想象脑电分类主函数
"""
import os
import warnings
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report  # 添加这行
from utils.eeg_visualization import (
    visualize_eeg_comparison,
    plot_time_frequency_analysis,
    plot_feature_importance,
    plot_confusion_matrix,
    plot_erd_ers_pattern
)
from utils.generate_mock_eeg_data import generate_mock_eeg_data
from utils.train_evaluate import train_and_evaluate_model, classify_motor_imagery, extract_features
from datetime import datetime


def main():
    """
    侵入式运动想象脑电分类主函数
    """

    print("=" * 60)
    print("侵入式运动想象脑电分类")
    print("=" * 60)

    # 创建结果保存目录
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    result_dir = f"results/invasive_{timestamp}"
    os.makedirs(result_dir, exist_ok=True)
    print(f"结果将保存到: {result_dir}")

    # 1. 生成模拟数据
    print("\n1. 生成模拟数据...")

    # 设置难度级别 (0.0-1.0)
    difficulty_level = 0.7  # 中等偏难

    invasive_X, invasive_y = generate_mock_eeg_data(
        n_samples=300,
        n_channels=32,
        sampling_rate=250,
        is_invasive=True,
        task_type="motor_imagery",
        difficulty_level=difficulty_level  # 添加难度参数
    )

    # 计算信噪比统计
    from utils.eeg_visualization import calculate_snr_statistics

    invasive_snr_info = calculate_snr_statistics(invasive_X, invasive_y, is_invasive=True)

    print(f"侵入式数据形状: {invasive_X.shape}")
    print(f"标签分布 - 左手想象: {np.sum(invasive_y == 0)}, 右手想象: {np.sum(invasive_y == 1)}")
    print(f"平均信噪比: {invasive_snr_info['mean_snr_db']:.2f} dB")
    print(f"分类难度指标: {invasive_snr_info['classification_difficulty']:.4f}")
    print(f"左手想象对侧/同侧alpha比值: {invasive_snr_info['contralateral_ratio_left']:.4f}")
    print(f"右手想象对侧/同侧alpha比值: {invasive_snr_info['contralateral_ratio_right']:.4f}")
    print(
        f"预期准确率范围: {invasive_snr_info['expected_accuracy_range']['invasive'][0]}%-{invasive_snr_info['expected_accuracy_range']['invasive'][1]}%")


    # 2. 数据可视化
    print("\n2. 数据可视化...")

    # 2.1 对比两个样本
    sample1_idx = 0  # 左手想象样本
    sample2_idx = np.where(invasive_y == 1)[0][0]  # 第一个右手想象样本

    visualize_eeg_comparison(
        invasive_X[sample1_idx],
        invasive_X[sample2_idx],
        sampling_rate=250,
        channel_idx=10,  # 中央区通道
        title1="侵入式 - 左手想象",
        title2="侵入式 - 右手想象",
        save_path=f"{result_dir}/invasive_comparison.png"
    )

    # 2.2 时频分析
    plot_time_frequency_analysis(
        invasive_X[sample1_idx],
        channel_idx=10,
        sampling_rate=250,
        title="侵入式脑电时频分析 (左手想象)",
        save_path=f"{result_dir}/invasive_time_freq_left.png"
    )

    plot_time_frequency_analysis(
        invasive_X[sample2_idx],
        channel_idx=10,
        sampling_rate=250,
        title="侵入式脑电时频分析 (右手想象)",
        save_path=f"{result_dir}/invasive_time_freq_right.png"
    )

    # 2.3 ERD/ERS模式分析
    left_indices = np.where(invasive_y == 0)[0][:50]  # 取前50个左手样本
    right_indices = np.where(invasive_y == 1)[0][:50]  # 取前50个右手样本

    plot_erd_ers_pattern(
        invasive_X[left_indices],
        invasive_X[right_indices],
        channel_idx=16,  # C3通道（左侧感觉运动区）
        sampling_rate=250,
        title="侵入式脑电ERD/ERS模式",
        save_path=f"{result_dir}/invasive_erd_ers.png"
    )

    # 3. 特征提取和分类
    print("\n3. 特征提取和分类...")

    # 3.1 使用SVM分类
    svm_model, svm_results, features, feature_names = classify_motor_imagery(
        invasive_X, invasive_y,
        model_type='svm',
        sampling_rate=250,
        data_type="侵入式(SVM)",
        return_all=True
    )

    # 保存SVM分类结果
    with open(f"{result_dir}/invasive_svm_results.txt", "w") as f:
        f.write("侵入式运动想象分类结果 (SVM)\n")
        f.write("=" * 50 + "\n")
        f.write(f"训练集准确率: {svm_results['train_accuracy']:.4f}\n")
        f.write(f"测试集准确率: {svm_results['test_accuracy']:.4f}\n")
        f.write(f"\n分类报告:\n")
        f.write(classification_report(svm_results['y_test'], svm_results['y_pred'],
                                      target_names=['左手想象', '右手想象']))

    # 3.2 使用随机森林分类
    rf_model, rf_results, _, _ = classify_motor_imagery(
        invasive_X, invasive_y,
        model_type='random_forest',
        sampling_rate=250,
        data_type="侵入式(随机森林)",
        return_all=True
    )

    # 保存随机森林分类结果
    with open(f"{result_dir}/invasive_rf_results.txt", "w") as f:
        f.write("侵入式运动想象分类结果 (随机森林)\n")
        f.write("=" * 50 + "\n")
        f.write(f"训练集准确率: {rf_results['train_accuracy']:.4f}\n")
        f.write(f"测试集准确率: {rf_results['test_accuracy']:.4f}\n")
        f.write(f"\n分类报告:\n")
        f.write(classification_report(rf_results['y_test'], rf_results['y_pred'],
                                      target_names=['左手想象', '右手想象']))

    # 4. 结果可视化
    print("\n4. 结果可视化...")

    # 4.1 混淆矩阵
    plot_confusion_matrix(
        svm_results['confusion_matrix'],
        class_names=['左手想象', '右手想象'],
        title="侵入式运动想象分类混淆矩阵 (SVM)",
        save_path=f"{result_dir}/invasive_confusion_matrix_svm.png"
    )

    plot_confusion_matrix(
        rf_results['confusion_matrix'],
        class_names=['左手想象', '右手想象'],
        title="侵入式运动想象分类混淆矩阵 (随机森林)",
        save_path=f"{result_dir}/invasive_confusion_matrix_rf.png"
    )

    # 4.2 特征重要性 (随机森林)
    if rf_results['feature_importance'] is not None:
        # 选择最重要的特征
        top_n = min(30, len(feature_names))

        plot_feature_importance(
            feature_names,
            rf_results['feature_importance'],
            top_n=top_n,
            title="侵入式运动想象分类特征重要性 (随机森林)",
            save_path=f"{result_dir}/invasive_feature_importance_rf.png"
        )

    # 4.3 模型性能对比
    fig, ax = plt.subplots(figsize=(10, 6))
    models = ['SVM', '随机森林']
    train_acc = [svm_results['train_accuracy'], rf_results['train_accuracy']]
    test_acc = [svm_results['test_accuracy'], rf_results['test_accuracy']]

    x = np.arange(len(models))
    width = 0.35

    ax.bar(x - width / 2, train_acc, width, label='训练集', color='skyblue')
    ax.bar(x + width / 2, test_acc, width, label='测试集', color='lightcoral')

    ax.set_xlabel('模型')
    ax.set_ylabel('准确率')
    ax.set_title('侵入式运动想象分类模型性能对比')
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')

    # 在条形图上添加数值标签
    for i, (train, test) in enumerate(zip(train_acc, test_acc)):
        ax.text(i - width / 2, train + 0.01, f'{train:.3f}', ha='center', va='bottom')
        ax.text(i + width / 2, test + 0.01, f'{test:.3f}', ha='center', va='bottom')

    plt.tight_layout()
    plt.savefig(f"{result_dir}/invasive_model_comparison.png", dpi=300, bbox_inches='tight')
    plt.show()

    # 5. 高级分析：信号质量评估
    print("\n5. 信号质量评估...")

    # 计算信号噪声比 (SNR)
    def calculate_snr(signal_data):
        signal_power = np.mean(signal_data ** 2)
        noise = signal_data - np.convolve(signal_data, np.ones(50) / 50, mode='same')
        noise_power = np.mean(noise ** 2)
        snr = 10 * np.log10(signal_power / (noise_power + 1e-10))
        return snr

    # 计算每个通道的平均SNR
    snr_values = []
    for ch in range(invasive_X.shape[1]):
        channel_snr = calculate_snr(invasive_X[0, ch, :])
        snr_values.append(channel_snr)

    # SNR可视化
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(range(len(snr_values)), snr_values, 'b-o', linewidth=1.5, markersize=4)
    ax.axhline(y=np.mean(snr_values), color='r', linestyle='--', label=f'平均SNR: {np.mean(snr_values):.2f} dB')
    ax.set_xlabel('通道编号')
    ax.set_ylabel('信噪比 (dB)')
    ax.set_title('侵入式脑电信号信噪比分析')
    ax.grid(True, alpha=0.3)
    ax.legend()

    # 标记最佳和最差通道
    best_ch = np.argmax(snr_values)
    worst_ch = np.argmin(snr_values)
    ax.plot(best_ch, snr_values[best_ch], 'g^', markersize=10, label=f'最佳通道: {best_ch}')
    ax.plot(worst_ch, snr_values[worst_ch], 'rv', markersize=10, label=f'最差通道: {worst_ch}')
    ax.legend()

    plt.tight_layout()
    plt.savefig(f"{result_dir}/invasive_snr_analysis.png", dpi=300, bbox_inches='tight')
    plt.show()

    print(f"\n信号质量评估结果:")
    print(f"平均SNR: {np.mean(snr_values):.2f} dB")
    print(f"最佳通道: {best_ch} (SNR: {snr_values[best_ch]:.2f} dB)")
    print(f"最差通道: {worst_ch} (SNR: {snr_values[worst_ch]:.2f} dB)")

    # 6. 保存重要数据和结果
    print("\n6. 保存数据和结果...")

    # 保存特征矩阵
    np.savez_compressed(
        f"{result_dir}/invasive_features.npz",
        features=features,
        labels=invasive_y,
        feature_names=feature_names
    )

    # 生成总结报告
    with open(f"{result_dir}/invasive_summary.txt", "w") as f:
        f.write("侵入式运动想象脑电分类总结报告\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"数据样本数: {invasive_X.shape[0]}\n")
        f.write(f"通道数: {invasive_X.shape[1]}\n")
        f.write(f"时间点数: {invasive_X.shape[2]}\n")
        f.write(f"标签分布 - 左手: {np.sum(invasive_y == 0)}, 右手: {np.sum(invasive_y == 1)}\n\n")
        f.write(f"SVM模型测试准确率: {svm_results['test_accuracy']:.4f}\n")
        f.write(f"随机森林模型测试准确率: {rf_results['test_accuracy']:.4f}\n\n")
        f.write(f"平均信噪比: {np.mean(snr_values):.2f} dB\n")
        f.write(f"最佳通道: {best_ch}\n")
        f.write(f"最差通道: {worst_ch}\n")

    print(f"\n{'=' * 60}")
    print("侵入式运动想象分类完成!")
    print(f"所有结果已保存到: {result_dir}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    # 忽略字体警告
    warnings.filterwarnings("ignore", category=UserWarning)

    # 设置matplotlib配置
    plt.rcParams.update({
        'font.family': ['DejaVu Sans', 'Arial', 'sans-serif'],
        'font.sans-serif': ['DejaVu Sans', 'Arial', 'SimHei', 'Microsoft YaHei'],
        'axes.unicode_minus': False,  # 使用ASCII减号而不是Unicode减号
        'text.usetex': False,  # 禁用LaTeX渲染
    })

    # 设置中文字体支持
    plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False

    main()