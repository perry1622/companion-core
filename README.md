# companion-core

Lightweight emotional companion agent core: dual-view memory, mood inertia, and configurable emotion clustering.

## 🌸 Release v0.3.0 · Q版「小大肥鱼」动态序列帧 + AI 回复情绪实时聚类

在磨砂玻璃陪伴聊天界面中正式集成 **5 种核心情绪 × 6 帧流畅像素序列动画（共 30 帧原生透明 PNG，仅 159.7 KB）**，由 `gpt-image-2.6-sunburst` 生成并经自动锚点对齐：

- **动态像素小鲸鱼（`小大肥鱼`）**：
  - `😌 平静漂浮`（轻缓呼吸眨眼）· `😄 喜悦雀跃`（弹跳摇尾 + 金色闪星）· `🥰 温暖拥抱`（抱粉色爱心 + 飘心脸红）· `🥺 低落心疼`（垂眸委屈 + 蓝雨滴）· `😤 傲娇生气`（鼓腮摇晃 + 红怒气符/蒸汽）
  - 每次 Momo 回复后，AI 情绪聚类判定结果自动驱动小鲸鱼流畅切换动作；也支持直接点击情绪按钮预览或戳一戳小鲸鱼互动，并暴露兼容接口 `window.WhaleCompanion`。
- **手机浏览器零安装直开**：https://perry1622.github.io/companion-core/ （或本地直接打开 [docs/index.html](docs/index.html)，支持「添加到主屏幕」）。
- **Termux / 电脑本地零依赖运行**：执行 `./start.sh` / 双击 `start.bat` / 运行 `python3 run.py`（无需安装 `fastapi` / `uvicorn`，自动使用内置标准库服务）。
- **AI 角色 8 类可配置情绪聚类（自带 Emoji）**（[configs/default_clusters.json](configs/default_clusters.json)）：
  `😌 平静温和` · `😄 开心雀跃` · `🥰 温柔亲昵` · `🥺 担心关切` · `😳 害羞脸红` · `😤 傲娇生气` · `😔 委屈低落` · `🤔 好奇惊讶`

## 快速启动

```bash
# 方式 1：手机 / 电脑浏览器零安装直开
# 访问 https://perry1622.github.io/companion-core/

# 方式 2：零依赖本地启动（macOS / Linux / Android Termux）
./start.sh
# Windows 双击 start.bat，或直接运行：
python3 run.py

# 方式 3：CLI 终端交互 / 基准测速
python3 demo/cli.py
python3 demo/cli.py --bench
```

## 精灵帧生成与后处理脚本

- [scripts/generate_whale_via_api.py](scripts/generate_whale_via_api.py)：调用 OpenAI 兼容生图 API（默认 `gpt-image-2.6-sunburst`，支持原生透明背景与参考图）并发生成 5 套 3×2 序列帧。
- [scripts/process_whale_sprites.py](scripts/process_whale_sprites.py)：自动切帧、透明通道清洗、按鲸鱼身体基线锚点对齐并压缩为 `256×208` 透明 PNG。

## 运行测试

```bash
python3 -m unittest discover -s tests -v
```
