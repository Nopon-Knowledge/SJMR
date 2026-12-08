# SJMR 成对恢复检测器

本仓库提供 SJMR 成对恢复检测器的原始 PyTorch 实现，对应 2026 年 12 月 8 日的 Sensors 投稿稿。

检测器在 YOLO11n 的 P3 融合处增加浅层分支。控制器把浅层特征分成 10×10 个区域，逐次恢复预测收益为正的单格。首次停止且预算允许时，它再评估水平和垂直相邻边。若最高分超过 0.12，就恢复两个端点并继续单格策略。每张图最多恢复八格，其中最多一次成对操作。

## 安装与自检

在项目目录执行以下命令。依赖版本见 requirements.txt，自检可在 CPU 上运行，不需要数据集或预训练权重。

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python smoke.py
```

自检使用合成图像验证零初始化浅层分支与基础检测器的输出一致性、成对评分的端点对称性、停止阈值和预算、固定目标回放，以及横竖图检测框的坐标还原。

## 输入数据

每个输入目录包含用 `torch.save(batch, path)` 保存的 .pt 文件。每个 batch 是包含以下张量的字典。

| 键 | 格式 |
| --- | --- |
| img | [B, 3, 640, 640]，RGB float32，范围 [0, 1] |
| batch_idx | [N]，每个真值框对应的图像编号，从 0 开始 |
| cls | [N, 1]，类别编号，从 0 开始 |
| bboxes | [N, 4]，按输入图像宽高归一化的中心 x、中心 y、宽、高 |

N 是整批的真值框数，可为零。probe 阶段支持多图 batch，其余阶段每个文件一图。按原始序列或数据集协议先划分训练、开发和测试集，再生成 batch。图像增强与同步变换标注在准备数据时完成。推理使用居中补边的 640×640 输入，生成训练数据时需按相同的空间变换调整框坐标。

## 训练与推理

以下命令中的目录名代表已准备好的数据。fit_images 取自训练池，dev_images 使用独立开发集。默认基础模型是 80 类 YOLO11n；使用 KITTI 或 BDD100K 时，需要准备与类别数一致的 YOLO11n YAML，并给每条 pipeline.py 和 predict.py 命令传入相同的 `--base`。以下命令均默认在 CPU 上运行，可用 `--device cuda:0` 选择 CUDA 设备。

```sh
python pipeline.py probe train_batches probe.pt
python pipeline.py router train_images router.pt --weights probe.pt
python pipeline.py single train_images single.pt --weights router.pt
python pipeline.py edges fit_images fit.pt --weights single.pt
python pipeline.py edges dev_images dev.pt --weights single.pt
python train_pair.py fit.pt dev.pt pair.pt
python predict.py road.jpg single.pt pair.pt result.jpg
```

- **probe** 用随机掩码训练检测器与浅层投影。默认训练 300 轮，按余弦计划更新学习率。
- **router** 用两个目标分配下的平均损失差训练初始门控。**single** 在教师轨迹上收集带符号的单格收益，每 4096 个样本更新一次，轮末处理余数。这两步默认各训练 30 轮，可用 `--scale` 传入在对应训练池估计的正效用尺度（默认 1）。
- **edges** 运行已训练的单格策略。在仍有至少两格预算的停止状态中，每图最多采样 32 条合格边，以全开掩码的匹配结果固定监督目标。输出记录为描述符、初始增益、停止掩码、边索引和原始收益。
- **train_pair.py** 用拟合池的平均绝对收益归一化标签，对三个学习率各训练 24 轮。根据同一尺度下的开发集 MAE 保存最佳权重。
- **predict.py** 在原图坐标系绘制检测框，保留原图尺寸。在终端输出每步恢复的网格编号，编号从零开始、按行递增。

## 与论文实验的关系

浅层对齐采用平均池化，并将 1×1 浅层投影初始化为零。固定目标的候选动作回放位于 supervision.py；sjmr.py 中的 census 可在预算允许的停止状态上穷举单格与相邻边并分类。仓库提供方法实现与合成自检，未包含作者训练权重、数据集或逐图实验结果。完整 AP、四路对象匹配、置信区间和设备延迟仍需独立评测。

## 许可证

本项目采用 GNU Affero General Public License v3.0（AGPL-3.0-only）。完整条款见 [LICENSE](LICENSE)。
