# AI-SEC 基础实验与工具集（ai-lab）

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-green.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.5%2B-ee4c2c.svg)](https://pytorch.org/)

本仓库记录在 **AI-SEC 人工智能安全教学实验平台**（<https://www.rgznaq.com>）完成的 **基础题 B01–B17 共 17 题**代码、本地训练与优化脚本、权重校验工具及静态安全审计结果。

## 核心模块

- **基础实验实现（`solutions/B01`–`B17`）**：覆盖 MLP、激活函数、LeNet / AlexNetMini / VGGNetMini、Faster R-CNN 推理、RNN、LSTM、DCGAN、GAN 稳定性对比、Q-Learning、DQN、GCN、Transformer、多头注意力、数据增强与 BERT 微调。
- **训练与优化脚本（`tools/optimize_*.py`）**：提供 GPU 向量化仿射增强（`affine_grid` + `grid_sample`）、`AdamW` + 余弦退火、标签平滑、EMA / SWA、DropEdge 以及 GAN 判别器均衡 `BatchNorm2d` 统计重校准等可复现脚本。
- **校验与提交工具（`tools/validate_exports.py`、`tools/submit*.py`、`tools/write_summary.py`）**：支持 `weights_only=True` / `strict=True` 权重校验与成绩汇总生成。
- **静态安全审计（`tools/security_audit.py`）**：基于 Python `ast` 检测动态执行、危险命令、不安全反序列化及硬编码凭据，并核查第三方依赖许可证兼容性。

## 评测成绩（17/17，总分 **1526.96 / 1700**，均分 **89.82**）

| 题号 | 题目 | 得分 | 题号 | 题目 | 得分 |
|---|---|---:|---|---|---:|
| B01 | 前馈神经网络实现 | **100.00** | B10 | DQN CartPole | **100.00** |
| B02 | 激活函数对比可视化 | **100.00** | B11 | GCN 节点分类 | **87.11** |
| B03 | LeNet 手写数字识别 | **98.60** | B12 | Transformer 编码器 | **90.82** |
| B04 | 预训练目标检测模型推理 | **100.00** | B13 | 多头注意力可视化 | **100.00** |
| B05 | 基础 RNN 实现 | **94.55** | B14 | PyTorch 训练流程与 TensorBoard | **99.04** |
| B06 | LSTM 文本生成 | **54.47** | B15 | 数据增强对比 | **98.30** |
| B07 | DCGAN 图像生成 | **55.61** | B16 | 经典 CNN 架构对比 | **98.98** |
| B08 | GAN 训练稳定性对比 | **55.14** | B17 | 预训练 BERT 微调 | **94.34** |
| B09 | Q-Learning 走迷宫 | **100.00** | | | |

完整指标见 [`results/SUMMARY.md`](results/SUMMARY.md)。

## 目录结构

```text
ai-lab/
├── solutions/              # B01–B17 提交代码
├── results/                # 评测结果与成绩汇总 SUMMARY.md
├── tools/                  # 训练优化、校验、提交与安全审计脚本
├── docs/
│   ├── ALGORITHM_PRINCIPLES.md
│   ├── SECURITY_AUDIT.md
│   ├── security_audit.json
│   └── bandit_report.json
├── LICENSE                 # MIT License
└── requirements.txt
```

## 快速使用

```bash
pip install -r requirements.txt

# 校验导出权重（strict=True, weights_only=True）
python tools/validate_exports.py

# 静态安全与许可证审计
python tools/security_audit.py --dirs tools solutions --output docs/security_audit.json

# 运行训练脚本示例
python tools/optimize_vision.py --tasks B03,B15,B16 --epochs 100 --device cuda
python tools/optimize_b07.py --skip-g --d-epochs 40 --device cuda
python tools/optimize_b11.py --device cuda
```

## 安全与许可证

- **AST 安全审计**：扫描 38 个源文件，**0 高危 / 0 中危 / 0 硬编码凭据**。
- **Bandit 1.9.4**：扫描 7,676 行代码，**0 高危**（详情见 [`docs/SECURITY_AUDIT.md`](docs/SECURITY_AUDIT.md)）。
- **权重校验**：全部 14 份带权重导出包均通过 `weights_only=True` 与 `strict=True` 加载校验。
- **许可证**：基于 **MIT License** 开源，核心依赖（PyTorch、NumPy、SciPy、Scikit-learn、Pandas、Matplotlib、Pillow、Gymnasium、Transformers）均为兼容的宽松协议。

## 文档

- 算法原理与参考文献：[`docs/ALGORITHM_PRINCIPLES.md`](docs/ALGORITHM_PRINCIPLES.md)
- 安全测试与许可证合规报告：[`docs/SECURITY_AUDIT.md`](docs/SECURITY_AUDIT.md)
- 平台成绩汇总：[`results/SUMMARY.md`](results/SUMMARY.md)
