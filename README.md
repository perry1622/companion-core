# companion-core

Lightweight emotional companion agent core: dual-view memory, mood inertia, and configurable emotion clustering.

## 🌸 Release v0.2.0 · AI 回复情绪实时聚类判定（全平台零依赖版）

主模型流式生成伴侣（Momo）的回复后，结合完整多轮对话上下文，**即时、稳定地判定 AI 回复本身所表达的情绪聚类**，驱动角色表情 Emoji、氛围光斑与惯性情绪状态：

- **手机浏览器零安装直开**：https://perry1622.github.io/companion-core/ （或直接用浏览器打开单文件 [docs/index.html](docs/index.html)，支持「添加到主屏幕」）。
- **Termux / 电脑本地零依赖运行**：执行 `./start.sh` / 双击 `start.bat` / 运行 `python3 run.py`，无需安装 `fastapi` / `uvicorn`（自动回退至 Python 内置标准库服务器 [demo/stdlib_server.py](demo/stdlib_server.py)）。
- **AI 角色 8 类可配置情绪聚类（自带 Emoji）**（[configs/default_clusters.json](configs/default_clusters.json)）：
  `😌 平静温和` · `😄 开心雀跃` · `🥰 温柔亲昵` · `🥺 担心关切` · `😳 害羞脸红` · `😤 傲娇生气` · `😔 委屈低落` · `🤔 好奇惊讶`
- **极速 + 稳定防抖**：默认适配 `deepseekv4flash1017`，完整多轮 Append-Only 历史上下文（最大化 KV Prefix Cache 命中）+ Ultra-Fast 2 字段极简 JSON + `MoodInertiaStabilizer`（EMA 惯性 + 迟滞防抖 + 强情绪即时直切）。

## 快速启动

```bash
# 方式 1：手机 / 电脑浏览器直接打开（零安装）
# 访问 https://perry1622.github.io/companion-core/ 或本地打开 docs/index.html

# 方式 2：零依赖本地启动（macOS / Linux / Android Termux）
./start.sh
# Windows 双击 start.bat，或直接运行：
python3 run.py

# 方式 3：CLI 终端交互 / 基准测速
python3 demo/cli.py
python3 demo/cli.py --bench
```

## 运行测试

```bash
python3 -m unittest discover -s tests -v
```
