# companion-core

Lightweight emotional companion agent core: dual-view memory, mood inertia, and configurable emotion clustering.

## 🌸 Release v0.1.1 · 全平台零依赖打开即用版（手机 / 电脑通用）

轻量化磨砂玻璃聊天界面 + 实时大模型情绪聚类判定，**彻底移除强制 Web 依赖**：

- **手机浏览器直接打开（零安装、零 Python）**：
  - 在线直开：**https://perry1622.github.io/companion-core/** （支持「添加到主屏幕」像 App 一样打开）
  - 或直接用浏览器打开仓库里的单文件 [docs/index.html](docs/index.html)
  - 内置完整纯前端情绪聚类与惯性防抖引擎，点右上角「DeepSeek API」放入 Key 后由本机浏览器直连 API，不经过任何第三方服务器。
- **手机 Termux / 电脑本地运行（零 `pip install`）**：
  - `run.py` / `start.sh` / `start.bat` **不再强制安装 `fastapi` / `uvicorn` / `pydantic`**；若环境未装这些包，会自动切换至 **Python 标准库内置服务器**（[demo/stdlib_server.py](demo/stdlib_server.py)），Termux / 裸 Python 环境也能零依赖秒起！

## 快速启动

```bash
# 方式 1：手机 / 电脑浏览器零安装直开
# 直接打开 https://perry1622.github.io/companion-core/ 或本地打开 docs/index.html

# 方式 2：零依赖本地启动（macOS / Linux / Android Termux）
./start.sh
# Windows 直接双击 start.bat，或任意平台直接运行：
python3 run.py

# 方式 3：CLI 终端交互 Demo / 基准测速
python3 demo/cli.py
python3 demo/cli.py --bench
```

## 核心特性

- **可配置 8 类情绪聚类（自带 Emoji）**（[configs/default_clusters.json](configs/default_clusters.json)）：`😌 平静`、`😄 愉悦`、`🥰 亲昵依恋`、`😰 焦虑紧绷`、`😔 低落委屈`、`😤 烦躁生气`、`🥱 疲惫倦怠`、`🤔 困惑犹豫`，支持界面内 JSON 热更新。
- **低延迟优化**（[prompt.py](src/companion_core/emotion/prompt.py), [providers.py](src/companion_core/emotion/providers.py)）：默认模型 `deepseekv4flash1017`，静态 System Prompt + 完整多轮 Append-Only 历史上下文（最大化 KV Prefix Cache 命中）、Ultra-Fast 2 字段极简 JSON（约 10 tokens，`temperature=0`）、Keep-Alive 连接池、短词 fast-path。
- **情绪惯性与防抖**（[stabilizer.py](src/companion_core/emotion/stabilizer.py)）：时间衰减 EMA + 低置信短词阻尼 + 切换迟滞阈值 + 多轮确认 + 强情绪即时直切。

## 运行测试

```bash
python3 -m unittest discover -s tests -v
```
