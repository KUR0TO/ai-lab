# AI-SEC 基础实验与可复现优化工具集（ai-lab）

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-green.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.5%2B-ee4c2c.svg)](https://pytorch.org/)

本仓库记录在 **AI-SEC 人工智能安全教学实验平台**（<https://www.rgznaq.com>）完成 **基础题 B01–B17 全部 17 题**的完整实现、本地 GPU 优化训练管线、权重导出与严格校验工具、静态安全审计及线上评测成绩。

## 核心功能模块

1. **17 道基础实验标准实现（`solutions/B01`–`B17`）**
   覆盖前馈神经网络、激活函数求导校验、LeNet / AlexNetMini / VGGNetMini、Faster R-CNN 推理、RNN、字符级 LSTM、DCGAN、GAN 训练稳定性对比（Vanilla / Label Smoothing / Gradient Penalty）、Q-Learning 走迷宫、DQN CartPole、GCN 节点分类、Transformer 编码器、多头注意力可视化、数据增强对比与 BERT 微调。
2. **GPU 加速模型优化引擎（`tools/optimize_*.py`）**
   针对视觉、序列、图与生成对抗网络提供可复现的本地训练与交叉验证脚本，包含 GPU 向量化仿射增强（`affine_grid` + `grid_sample`）、`AdamW` + 余弦退火、标签平滑、EMA / SWA、DropEdge，以及面向 GAN 评测的精确均衡 `BatchNorm2d` 统计重校准与多随机种子留出验证。
3. **权重导出校验与平台自动化工具（`tools/validate_exports.py`、`tools/submit*.py`、`tools/write_summary.py`）**
   以 `weights_only=True` 与 `strict=True` 校验全部 14 份带权重导出包，支持一键批量提交与官方最高分汇总表自动生成。
4. **静态安全与许可证合规审计（`tools/security_audit.py`）**
   基于 Python `ast` 检查动态代码执行、危险命令调用、不安全反序列化及硬编码凭据，并自动核查核心依赖许可证与 MIT 协议兼容性。

## 平台成绩（17/17 全部完成，总分 **1526.96 / 1700**）

> 全部成绩均来自平台 `/api/questions?category=basic&view=hall` 官方 `myScore` 最高分（见 [`results/SUMMARY.md`](results/SUMMARY.md)）。本轮 GPU 优化通过校园网浏览器直连通道提交 7 题，**总分由 1516.40 提升至 1526.96（+10.56 分）**。

| 题号 | 题目 | 优化前平台分 | 最新平台最高分 | 提升与说明 |
|---|---|---:|---:|---|
| B01 | 前馈神经网络实现 | 100.00 | **100.00** | 满分 |
| B02 | 激活函数对比可视化 | 100.00 | **100.00** | 满分 |
| B03 | LeNet 手写数字识别 | 95.05 | **98.60** | **+3.55**（GPU 向量化仿射 + AdamW + EMA） |
| B04 | 预训练目标检测模型推理 | 100.00 | **100.00** | 满分 |
| B05 | 基础 RNN 实现 | 94.40 | **94.55** | **+0.15**（正交初始化 + 308k 合成序列） |
| B06 | LSTM 文本生成 | 54.47 | **54.47** | 4,000 步重训实测 54.41（平台保留最高 54.47） |
| B07 | DCGAN 图像生成 | 54.44 | **55.61** | **+1.17**（均衡 BatchNorm2d 重校准 + 监督式 D） |
| B08 | GAN 训练稳定性对比 | 55.14 | **55.14** | 保留未见种子更强对抗判别器，`gp_ok=1` |
| B09 | Q-Learning 走迷宫 | 100.00 | **100.00** | 满分（与 BFS 最短路径等长） |
| B10 | DQN CartPole | 100.00 | **100.00** | 满分（20 回合均值 500） |
| B11 | GCN 节点分类 | 86.56 | **87.11** | **+0.55**（5 折 CV 选优 DropEdge + 权重衰减 + SWA） |
| B12 | Transformer 编码器 | 90.82 | **90.82** | Warmup + Cosine + Label Smoothing |
| B13 | 多头注意力可视化 | 100.00 | **100.00** | 满分 |
| B14 | PyTorch 训练流程与 TensorBoard | 99.04 | **99.04** | 接近满分 |
| B15 | 数据增强对比 | 95.62 | **98.30** | **+2.68**（在线向量化 `RandomAffine` + EMA） |
| B16 | 经典 CNN 架构对比 | 96.52 | **98.98** | **+2.46**（三模型统一在线增强 + EMA） |
| B17 | 预训练 BERT 微调 | 94.34 | **94.34** | AG News 全量 120k / 3 epoch |

## 目录结构

```text
ai-lab/
├── solutions/              # B01–B17 最终提交代码（单文件 student.py）
├── results/                # 平台提交结果 JSON 与 SUMMARY.md 成绩汇总
├── tools/                  # 优化训练、权重校验、提交与安全审计工具
│   ├── optimize_b05.py
│   ├── optimize_b06.py
│   ├── optimize_b07.py
│   ├── optimize_b08.py
│   ├── optimize_b11.py
│   ├── optimize_vision.py
│   ├── validate_exports.py
│   ├── security_audit.py
│   ├── submit.py
│   ├── submit_batch.py
│   └── write_summary.py
├── docs/
│   ├── ALGORITHM_PRINCIPLES.md   # 算法原理与 14 篇经典参考文献
│   ├── SECURITY_AUDIT.md         # 安全测试与许可证合规审计报告
│   ├── security_audit.json       # AST 审计原始结果
│   └── bandit_report.json        # Bandit 扫描原始结果
├── LICENSE                 # MIT License
└── requirements.txt        # Python 依赖清单
```

> 说明：课程原始题面、数据集（`course/`、`work/`）、本地登录令牌（`.secrets/`）、运行缓存（`.cache/`）与可复现训练权重（`**/model.pt`）均已通过 `.gitignore` 排除，不进入版本库。

## 快速使用

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 获取课程数据（需在平台登录后写入 .secrets/aisec_token 或设置 AISEC_TOKEN）
python tools/fetch_course.py

# 3. 校验全部导出权重（strict=True, weights_only=True）
python tools/validate_exports.py

# 4. 运行静态安全与依赖许可证审计
python tools/security_audit.py --dirs tools solutions --output docs/security_audit.json

# 5. 运行本地 GPU 优化示例（如视觉三题 / B07 / B11）
python tools/optimize_vision.py --tasks B03,B15,B16 --epochs 100 --device cuda
python tools/optimize_b07.py --skip-g --d-epochs 40 --device cuda
python tools/optimize_b11.py --device cuda

# 6. 刷新官方成绩汇总表
python tools/write_summary.py
```

## 安全与合规

- **AST 后门审计（`tools/security_audit.py`）**：扫描 38 个源文件，**0 高危 / 0 中危 / 0 硬编码凭据**。
- **Bandit 1.9.4**：扫描 7,676 行代码，**0 高危**（详情与低风险/误报说明见 [`docs/SECURITY_AUDIT.md`](docs/SECURITY_AUDIT.md)）。
- **权重校验**：全部 14 份带权重导出包均通过 `weights_only=True` 与 `strict=True` 加载检验。
- **许可证**：本项目基于 **MIT License** 开源，所有核心第三方依赖（PyTorch、NumPy、SciPy、Scikit-learn、Pandas、Matplotlib、Pillow、Gymnasium、Transformers）均为兼容的宽松开源协议。

## 文档

- 算法原理与参考文献：[`docs/ALGORITHM_PRINCIPLES.md`](docs/ALGORITHM_PRINCIPLES.md)
- 安全测试与许可证合规报告：[`docs/SECURITY_AUDIT.md`](docs/SECURITY_AUDIT.md)
- 平台成绩汇总：[`results/SUMMARY.md`](results/SUMMARY.md)

## 致谢与说明

本仓库为《人工智能基础》课程开源成果（<https://github.com/KUR0TO/ai-lab>），开发过程中使用 AI 辅助编程工具协助编写脚本、重构与文档整理；所有训练、验证、导出校验、平台提交与安全审计均经真实运行核验。
