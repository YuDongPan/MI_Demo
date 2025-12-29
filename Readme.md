# 运动想象脑电分类

## 项目简介
脑机接口（Brain-Computer Interface，BCI）是一种革命性的人机交互技术，它在大脑与外部设备之间建立直接通信通路，不依赖外围神经和肌肉的正常输出通路。
BCI系统通过采集和分析大脑活动产生的生理信号，将其转换为控制指令，实现对计算机、假肢、轮椅等外部设备的直接控制，为运动功能障碍患者提供了全新的交互方式[1]-[2]。

运动想象（Motor Imagery，MI）是指仅在大脑中想象某种身体运动（如左手、右手运动），而不实际执行该动作的心理过程。
当进行运动想象时，大脑的感觉运动皮层会产生特定的神经电生理变化，主要表现为事件相关去同步（ERD）和事件相关同步（ERS）现象 [3]-[4]：
- `事件相关去同步 (ERD)`：指在运动想象开始时，大脑感觉运动皮层特定区域的脑电节律（主要是μ节律：8-13Hz和β节律：13-30Hz）功率降低的现象。例如，想象左手运动时，右侧感觉运动皮层的μ节律和β节律功率会显著降低。
- `事件相关同步 (ERS)`：指在运动想象结束后，相应脑区脑电节律功率升高的现象。ERS通常发生在运动想象任务结束后，作为大脑活动的恢复过程。

![img.png](assets/motor_imaginary_erd_ers.png)

本项目旨在通过机器学习方法，对基于运动想象产生的脑电信号进行分类识别。项目涵盖了从信号模拟、特征提取、模型训练到结果评估的完整流程，支持两种不同类型的脑电信号处理：
1. `侵入式脑电信号`：通过植入大脑皮层的电极采集，信号质量高，空间分辨率好，但需要手术植入，存在一定风险。
2. `非侵入式脑电信号`：通过头皮表面的电极采集，安全无创，但信号质量较低，易受噪声干扰，空间分辨率较差。

通过生成模拟数据，简单对比分析两种信号的分类性能，本项目展示了不同采集方式对脑电信号分类效果的影响，为脑机接口研究和应用提供了重要参考。

## 项目结构
```text
├── invasive_motor_imagery_classification.py     # 侵入式脑电分类
├── noninvasive_motor_imagery_classification.py  # 非侵入式脑电分类
├── comparison_analysis.py                       # 侵入式和非侵入式对比分类
└── utils/                                       # 工具模块
    ├── generate_mock_eeg_data.py               # 生成模拟数据
    ├── eeg_visualization.py                    # 绘图函数
    └── train_evaluate.py                       # 训练和评估模型
```

## 快速开始
### 1. 安装依赖
```bash
pip install numpy scipy scikit-learn matplotlib seaborn
```

or 

```bash
pip install -r requirments.txt
```

### 2. 运行侵入式MI脑电分类

```bash
python invasive_motor_imagery_classification.py
```


### 3. 运行非侵入式MI脑电分类

```bash
python noninvasive_motor_imagery_classification.py
```

### 4. 运行侵入式VS非侵入式MI脑电分类

```bash
python comparison_analysis.py
```


## 实验内容
1. 模拟数据生成
- 侵入式数据：高信噪比，信号清晰

- 非侵入式数据：低信噪比，包含噪声

2. 特征提取
提取时域和频域特征：
- 均值、方差、Hjorth参数
- α、β波段功率
- 峰值频率等

3. 分类模型
使用两种分类器：
- 支持向量机（SVM）
- 随机森林（Random Forest）

4. 可视化分析
- 时域信号对比
- 功率谱密度分析
- 混淆矩阵
- 特征重要性图
- 信噪比分析


## 实验结果
程序运行后，结果会保存到 `results/` 目录下的时间戳文件夹中：


### 生成的文件
- 各种可视化图表（PNG格式）

![img.png](assets/motor_imaginary_time_freq_analysis.png)!

![img.png](assets/invasive_noninvasive_accuracy_difference.png)!


- 分类结果报告（TXT格式）
```text
侵入式运动想象分类结果 (随机森林)
==================================================
训练集准确率: 1.0000
测试集准确率: 1.0000

分类报告:
              precision    recall  f1-score   support

        左手想象       1.00      1.00      1.00        44
        右手想象       1.00      1.00      1.00        46

    accuracy                           1.00        90
   macro avg       1.00      1.00      1.00        90
weighted avg       1.00      1.00      1.00        90
```

- 特征数据（NPZ格式）


## 参考文献
[1] McFarland D J, Wolpaw J R. Brain-computer interfaces for communication and control[J]. Communications of the ACM, 2011, 54(5): 60-66. <a href="https://dl.acm.org/doi/abs/10.1145/1941487.1941506">https://dl.acm.org/doi/abs/10.1145/1941487.1941506</a>

[2] Schalk G, Mellinger J. A practical guide to brain–computer interfacing with BCI2000: General-purpose software for brain-computer interface research, data acquisition, stimulus presentation, and brain monitoring[M]. Springer Science & Business Media, 2010.<a href="books.google.com">books.google.com</a>

[3] Toro C, Deuschl G, Thatcher R, et al. Event-related desynchronization and movement-related cortical potentials on the ECoG and EEG[J]. Electroencephalography and Clinical Neurophysiology/Evoked Potentials Section, 1994, 93(5): 380-389.<a href="https://www.sciencedirect.com/science/article/abs/pii/0168559794901260">https://www.sciencedirect.com/science/article/abs/pii/0168559794901260</a>

[4] Lotte F, Guan C. Regularizing common spatial patterns to improve BCI designs: unified theory and new algorithms[J]. IEEE Transactions on biomedical Engineering, 2010, 58(2): 355-362.<a href="https://ieeexplore.ieee.org/abstract/document/5593210/">https://ieeexplore.ieee.org/abstract/document/5593210/</a>