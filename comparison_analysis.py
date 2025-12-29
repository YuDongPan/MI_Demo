#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
侵入式 vs 非侵入式运动想象脑电对比分析 - 简化版本
"""

import numpy as np
import matplotlib.pyplot as plt
from utils.generate_mock_eeg_data import generate_mock_eeg_data
from utils.train_evaluate import classify_motor_imagery
import os
from datetime import datetime


def main():
    print("=" * 60)
    print("侵入式 vs 非侵入式运动想象脑电对比分析")
    print("=" * 60)

    # 创建结果保存目录
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    result_dir = f"results/comparison_{timestamp}"
    os.makedirs(result_dir, exist_ok=True)

    # 设置中文字体和负号显示
    plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False

    # 生成不同难度的数据
    difficulty_levels = [0.3, 0.5, 0.7, 0.9]

    all_results = []

    for difficulty in difficulty_levels:
        print(f"\n难度级别: {difficulty}")
        print("-" * 40)

        try:
            # 生成侵入式数据
            print("生成侵入式数据...")
            invasive_X, invasive_y = generate_mock_eeg_data(
                n_samples=200,
                n_channels=16,  # 减少通道数以加快计算
                difficulty_level=difficulty,
                is_invasive=True
            )

            # 生成非侵入式数据
            print("生成非侵入式数据...")
            noninvasive_X, noninvasive_y = generate_mock_eeg_data(
                n_samples=200,
                n_channels=16,  # 减少通道数以加快计算
                difficulty_level=difficulty,
                is_invasive=False
            )

            # 分类
            print("训练侵入式分类器...")
            _, invasive_accuracy = classify_motor_imagery(
                invasive_X, invasive_y,
                data_type=f"Invasive (difficulty={difficulty})",
                return_all=False
            )

            print("训练非侵入式分类器...")
            _, noninvasive_accuracy = classify_motor_imagery(
                noninvasive_X, noninvasive_y,
                data_type=f"Non-invasive (difficulty={difficulty})",
                return_all=False
            )

            # 保存结果
            result = {
                'difficulty': difficulty,
                'invasive_accuracy': invasive_accuracy,
                'noninvasive_accuracy': noninvasive_accuracy
            }

            all_results.append(result)

            print(f"侵入式准确率: {invasive_accuracy:.4f}")
            print(f"非侵入式准确率: {noninvasive_accuracy:.4f}")
            print(f"准确率差异: {invasive_accuracy - noninvasive_accuracy:.4f}")

        except Exception as e:
            print(f"处理难度级别 {difficulty} 时出错: {str(e)}")
            continue

    if not all_results:
        print("没有生成任何结果，请检查错误！")
        return

    # 绘制难度与准确率的关系
    difficulties = [r['difficulty'] for r in all_results]
    invasive_accuracies = [r['invasive_accuracy'] for r in all_results]
    noninvasive_accuracies = [r['noninvasive_accuracy'] for r in all_results]

    fig, ax = plt.subplots(figsize=(10, 6))

    # 准确率 vs 难度
    ax.plot(difficulties, invasive_accuracies, 'b-o', label='侵入式', linewidth=2, markersize=8)
    ax.plot(difficulties, noninvasive_accuracies, 'r-s', label='非侵入式', linewidth=2, markersize=8)
    ax.set_xlabel('难度级别 (0.0=简单, 1.0=困难)')
    ax.set_ylabel('分类准确率')
    ax.set_title('分类准确率 vs 难度级别')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 设置坐标轴范围
    ax.set_ylim([0.5, 1.05])
    ax.set_xlim([0.2, 1.05])

    # 添加网格线
    ax.set_axisbelow(True)

    # 添加数值标签
    for i, (inv_acc, noninv_acc) in enumerate(zip(invasive_accuracies, noninvasive_accuracies)):
        ax.text(difficulties[i], inv_acc + 0.01, f'{inv_acc:.3f}', ha='center', fontsize=9)
        ax.text(difficulties[i], noninv_acc - 0.02, f'{noninv_acc:.3f}', ha='center', fontsize=9)

    plt.tight_layout()
    plt.savefig(f"{result_dir}/difficulty_analysis.png", dpi=300, bbox_inches='tight')
    plt.show()

    # 绘制准确率差异图
    fig2, ax2 = plt.subplots(figsize=(10, 6))

    accuracy_differences = [r['invasive_accuracy'] - r['noninvasive_accuracy'] for r in all_results]

    bars = ax2.bar(range(len(difficulties)), accuracy_differences, color='green', alpha=0.7)
    ax2.set_xlabel('难度级别')
    ax2.set_ylabel('准确率差异 (侵入式 - 非侵入式)')
    ax2.set_title('侵入式 vs 非侵入式准确率差异')
    ax2.set_xticks(range(len(difficulties)))
    ax2.set_xticklabels([f'{d:.1f}' for d in difficulties])
    ax2.grid(True, alpha=0.3, axis='y')

    # 在柱状图上添加数值
    for i, bar in enumerate(bars):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2., height + 0.002,
                 f'{height:.4f}', ha='center', va='bottom')

    plt.tight_layout()
    plt.savefig(f"{result_dir}/accuracy_difference.png", dpi=300, bbox_inches='tight')
    plt.show()

    # 保存详细结果
    with open(f"{result_dir}/comparison_results.txt", "w", encoding='utf-8') as f:
        f.write("侵入式 vs 非侵入式运动想象脑电对比分析结果\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")

        for i, result in enumerate(all_results):
            f.write(f"测试 {i + 1}: 难度级别 = {result['difficulty']}\n")
            f.write(f"  侵入式分类准确率: {result['invasive_accuracy']:.4f}\n")
            f.write(f"  非侵入式分类准确率: {result['noninvasive_accuracy']:.4f}\n")
            f.write(f"  准确率差异: {result['invasive_accuracy'] - result['noninvasive_accuracy']:.4f}\n")
            f.write(f"  差异百分比: {(result['invasive_accuracy'] - result['noninvasive_accuracy']) * 100:.2f}%\n\n")

        # 计算统计信息
        invasive_avg = np.mean([r['invasive_accuracy'] for r in all_results])
        noninvasive_avg = np.mean([r['noninvasive_accuracy'] for r in all_results])
        diff_avg = np.mean([r['invasive_accuracy'] - r['noninvasive_accuracy'] for r in all_results])

        f.write("\n统计摘要:\n")
        f.write("-" * 40 + "\n")
        f.write(f"平均侵入式准确率: {invasive_avg:.4f}\n")
        f.write(f"平均非侵入式准确率: {noninvasive_avg:.4f}\n")
        f.write(f"平均准确率差异: {diff_avg:.4f}\n")
        f.write(f"平均差异百分比: {diff_avg * 100:.2f}%\n")

        # 难度与准确率关系分析
        f.write("\n难度与准确率关系分析:\n")
        f.write("-" * 40 + "\n")
        for difficulty in [0.3, 0.5, 0.7, 0.9]:
            # 找到对应难度的结果
            results_for_difficulty = [r for r in all_results if abs(r['difficulty'] - difficulty) < 0.01]
            if results_for_difficulty:
                r = results_for_difficulty[0]
                f.write(f"难度 {difficulty}:\n")
                f.write(
                    f"  侵入式准确率: {r['invasive_accuracy']:.4f} (预期范围: {max(0.85, 1.0 - difficulty * 0.15):.2f}-{min(0.98, 1.0 - difficulty * 0.05):.2f})\n")
                f.write(
                    f"  非侵入式准确率: {r['noninvasive_accuracy']:.4f} (预期范围: {max(0.60, 0.85 - difficulty * 0.25):.2f}-{min(0.85, 0.90 - difficulty * 0.1):.2f})\n")

    print(f"\n对比分析完成! 结果已保存到: {result_dir}")
    print("\n总结:")
    print(f"平均侵入式准确率: {invasive_avg:.4f}")
    print(f"平均非侵入式准确率: {noninvasive_avg:.4f}")
    print(f"平均准确率差异: {diff_avg:.4f} (侵入式比非侵入式高{diff_avg * 100:.1f}%)")


if __name__ == "__main__":
    main()