# companion-core

Lightweight emotional companion agent core: dual-view memory, mood inertia, and configurable emotion clustering.

## 🌸 Release v0.4.0 · 极简高完成度磨砂玻璃 + 双款像素大肥鱼

彻底精简主界面，只保留纯净的粉嫩磨砂玻璃对话体验——左上角精致小巧的动态像素大肥鱼**完全由模型判定出的 AI 回复情绪自动驱动播放**，并支持两套形象自由切换（均由 `gpt-image-2.6-sunburst` 生成 5 情绪 × 6 帧原生透明序列图）：

- **双款像素大肥鱼形象（点左上角小鲸鱼或右上角情绪胶囊切换）**：
  - **经典大肥鱼（默认）**：侧颜流线像素鲸鱼，5 情绪 × 6 帧共 30 帧原生透明 PNG（仅 144.5 KB）。
  - **圆润小肥鱼**：Q 版软萌圆滚像素鲸鱼，5 情绪 × 6 帧共 30 帧原生透明 PNG（仅 159.7 KB）。
- **纯模型驱动动作联动**：AI 回复流式输出后，后台/浏览器即时聚类判定 AI 回复情绪，自动触发大肥鱼播放对应的 6 帧流畅动画（`calm` 平静漂浮 · `joy` 喜悦雀跃 · `warm` 温暖抱心 · `sad` 低落雨滴 · `angry` 傲娇炸毛）。
- **手机浏览器零安装直开**：https://perry1622.github.io/companion-core/ （或本地直接打开 [docs/index.html](docs/index.html)，支持「添加到主屏幕」）。
- **Termux / 电脑本地零依赖运行**：执行 `./start.sh` / 双击 `start.bat` / 运行 `python3 run.py`（无需安装 `fastapi` / `uvicorn`）。

## 运行测试

```bash
python3 -m unittest discover -s tests -v
```
