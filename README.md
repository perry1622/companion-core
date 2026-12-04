# companion-core

Lightweight emotional companion agent core: dual-view memory, mood inertia, and configurable emotion clustering.

## Release v0.1.0 · 打开即用版（Momo 情绪陪伴）

轻量化磨砂玻璃聊天界面 + 实时大模型情绪聚类判定：
- **开箱即用**：双击 `start.sh`（macOS / Linux）或 `start.bat`（Windows），或运行 `python3 run.py`，自动启动服务并打开浏览器。
- **极简接入 DeepSeek API**：点击聊天界面右上角 **「DeepSeek API」** 按钮，粘贴 Key（默认模型 `deepseekv4flash1017`），一键测试连接并记忆在本地浏览器；未填 Key 时自动运行在离线陪伴体验模式。
- **回复前即时情绪感知**：每发一句对话，通过 SSE 先在毫秒级弹出当前稳定情绪聚类标签与耗时（点击可展开瞬时 Raw vs 惯性 Stable 详情），随后流式生成贴合当前情绪语气的伴侣回复。
- **高级状态抽屉**：点击右上角情绪胶囊即可查看 Valence/Arousal 情绪坐标、各聚类分数分布、实时微调惯性防抖参数、热更新聚类 JSON 及运行一致性基准测速。

## 快速启动

```bash
# 方式 1：一键启动（自动检测依赖、选空闲端口并打开浏览器）
./start.sh          # macOS / Linux
# Windows 直接双击 start.bat

# 方式 2：Python 直接启动
python3 run.py

# 方式 3：CLI 终端交互 Demo / 基准测速
python3 demo/cli.py
python3 demo/cli.py --bench
```

## 打包发布 Release 压缩包

```bash
python3 scripts/build_release.py
# 生成 dist/companion-core-v0.1.0-release.zip（解压即可双击启动）
```

## 核心特性

- **可配置情绪聚类表**（[configs/default_clusters.json](configs/default_clusters.json)）：预设 8 类陪伴情绪，支持运行时热更新。
- **低延迟优化**（[prompt.py](src/companion_core/emotion/prompt.py), [providers.py](src/companion_core/emotion/providers.py)）：静态 System Prompt 最大化 KV Prefix Cache、Ultra-Fast 2 字段极简 JSON（约 10 tokens，`temperature=0`）、Keep-Alive 连接池、短词 fast-path 与上下文感知微缓存，并支持传入 AI 上一句消歧。
- **情绪惯性与防抖**（[stabilizer.py](src/companion_core/emotion/stabilizer.py)）：时间衰减 EMA + 低置信短词阻尼 + 切换迟滞阈值 + 多轮确认 + 强情绪即时直切。

## HTTP API 端点

- `POST /api/chat/stream`：SSE 流式对话（先推 `emotion` 事件，再推 `delta` / `done` 事件）
- `POST /api/chat`：单次对话 JSON（含 `emotion` + `reply`）
- `POST /api/classify`：纯情绪聚类判定接口
- `PUT /api/config` / `POST /api/warmup`：动态配置 DeepSeek API 并预热连接
- `GET/PUT /api/clusters`：查看与热更新聚类表
- `POST /api/benchmark`：多轮抗抖动与重复一致性测速

## 运行测试

```bash
python3 -m unittest discover -s tests -v
```
