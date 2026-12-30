# 安全测试与开源许可证合规审计报告

本报告记录对仓库内 `tools/` 与 `solutions/` 全部 Python 源代码、导出的模型权重容器以及核心第三方依赖许可证的自动化安全审计结果。

## 1. 审计范围与工具

- **静态代码安全扫描（Bandit 1.9.4）**：扫描 `tools/` 与 `solutions/` 共 **7,676 行** Python 代码，重点检测高危注入、反序列化、命令执行与硬编码凭据。
- **自定义 AST 后门与风险模式审计（`tools/security_audit.py`）**：基于 Python `ast` 抽象语法树检测：
  1. 动态代码执行原语（`eval`、`exec`、`compile`、`__import__`）；
  2. 危险系统命令调用（`os.system`、`os.popen`、`subprocess(..., shell=True)`）；
  3. 不安全反序列化（`pickle.load`/`loads`、缺少 `weights_only=True` 的 `torch.load`）；
  4. 硬编码 JWT 令牌、私钥与 GitHub Personal Access Token。
- **导出权重严格加载校验（`tools/validate_exports.py`）**：以 `weights_only=True` 与 `strict=True` 重新加载全部 14 份带权重题目的 `model.pt` 容器。
- **依赖许可证兼容性核查**：比对核心依赖的 `License-Expression` / `Classifier` 元数据与本项目 **MIT License** 的兼容性。

## 2. 审计结果与修复记录

### 2.1 `tools/security_audit.py` AST 审计

- **初扫发现并已修复 2 项问题**：
  1. `tools/login_and_get_token.py:137`：原代码使用 `__import__('hashlib')`，已重构为显式 `import hashlib`；
  2. `solutions/B08/student.py:318`：本地评测入口中的 `torch.load(...)` 缺少 `weights_only=True`，已补充该安全参数（不影响模型结构与数学逻辑）。
- **复扫结果**：扫描 38 个源文件，**高危 0 项、中危 0 项、疑似硬编码凭据 0 项**（完整 JSON 见 `docs/security_audit.json`）。

### 2.2 Bandit 静态扫描结果

- **High（高危）：0 项**
- **Medium（中危）：9 项（均为已知无害提示）**：
  - 7 项 `B310`（`urllib.request.urlopen`）：均位于 `tools/` 下，请求目标为代码中硬编码的 `https://www.rgznaq.com` 与本地 `http://127.0.0.1:9222`，不存在用户可控 `file://` 等非法协议风险；
  - 2 项 `B615`（`from_pretrained` 未固定 revision）：位于课程原始脚手架 `solutions/B17/student.py`，实际训练与推理均读取本地离线 Hugging Face 缓存。
- **结论**：未发现人为植入的后门、恶意代码、隐蔽网络回传或凭据泄露风险。

### 2.3 权重导出与严格校验

全部 14 份带权重题目（B01、B03、B05、B06、B07、B08、B09、B10、B11、B12、B14、B15、B16、B17）均通过 `tools/validate_exports.py` 的 `torch.load(..., weights_only=True)` 与 `load_state_dict(..., strict=True)` 检验，**0 失败**。

## 3. 第三方依赖许可证兼容性

本项目采用 **MIT License** 开源发布，核心第三方依赖许可证核查结果如下：

| 依赖包 | 版本 | 许可证 | 与 MIT 兼容性 |
|---|---|---|---|
| `torch` | 2.5.1+cu121 | BSD-3-Clause | 兼容 |
| `torchvision` | 0.20.1+cu121 | BSD | 兼容 |
| `numpy` | 1.26.4 | BSD License | 兼容 |
| `pandas` | 3.0.6 | BSD 3-Clause | 兼容 |
| `matplotlib` | 3.11.2 | PSF-based | 兼容 |
| `scikit-learn` | 1.6.1 | BSD 3-Clause | 兼容 |
| `scipy` | 1.15.1 | BSD License | 兼容 |
| `pillow` | 13.0.0 | MIT-CMU | 兼容 |
| `gymnasium` | 1.4.0 | MIT License | 兼容 |
| `transformers` | 4.46.3 | Apache 2.0 | 兼容 |

所有依赖均为宽松开源协议（MIT / BSD / Apache 2.0 / PSF），**不存在许可证冲突**，课程原始数据与训练权重均通过 `.gitignore` 排除，避免再分发第三方受限资料。
