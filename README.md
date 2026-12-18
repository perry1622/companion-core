# companion-core

Lightweight emotional companion agent core: mood inertia, configurable emotion clustering, dual-skin animated pixel whale, and Arduino UNO R3 pneumatic hardware linkage.

## 🌸 Release v0.5.0 · 统一 5 类标准情绪 + Arduino UNO R3 气动联动

以 Arduino UNO R3 固件（[arduino/pneumatic_companion/pneumatic_companion.ino](arduino/pneumatic_companion/pneumatic_companion.ino)）中的 **5 类情绪类别为全链路唯一标准**，模型输出回复后经情绪聚类与惯性防抖，同步驱动像素小鲸鱼和气囊。

| Arduino 串口指令 (`9600 baud`) | 标准聚类 ID | 中文标签 | 像素大肥鱼动作 | Arduino 气动动作 |
| :---: | :---: | :---: | :---: | --- |
| `1` | `joy` | 喜悦 | 向上雀跃，再轻弹 | C → B → A → A 轻弹，共 2 轮 |
| `2` | `warmth` | 温暖 | 渐渐抱紧爱心 | B → A → C 累积充气。先松开 A、C，再松开 B，共 2 轮 |
| `3` | `calm` | 平静 | 闭眼呼吸 | A → B → C 依次起伏，共 2 轮 |
| `4` | `sadness` | 悲伤 | 低头、落泪、抽噎 | A 长保后，A → B → C 各抽噎一次，共 3 轮 |
| `5` | `anger` | 愤怒 | 紧绷、鼓起 | A、B、C 同步鼓起，共 4 次 |
| `0` | *(安全急停)* | 急停放气 🛑 | — | 立即停泵并打开全部气阀放气 |

经典版每种情绪有 12 个动作帧。小鲸鱼从首次充气开始做表情，跟随气囊的充、保、放切换姿态。悲伤轮间的 800 ms 排气保留含泪表情。末轮动作一结束就恢复日常，不等待最后 2 秒排气结束。详见[气动与动画时序](docs/hc05-ble.md#指令与动作)。

### 核心特性
- **按性格积累对话后反馈**：轻点右上角的鲸鱼查看性格，按住左滑更安静、右滑更热情，松手选定。热情（每1轮）、俏皮（每2轮）、温柔（每4轮）、安静（每8轮）或理性（不主动气动）。完整对话按窗口汇总主要情绪；聊天回复下方不再附带情绪标注。详见[性格与反馈节奏](docs/personality-feedback.md)。
- **浏览器零安装直连 Arduino（Web Serial API）**：在桌面 Chrome / Edge 打开在线页 https://perry1622.github.io/companion-core/ 或本地页面，点左上角大肥鱼或情绪胶囊打开右侧磨砂抽屉 → 点击 **「连接 UNO R3 (9600)」** 即可直接选择 COM 串口联动，内置 UNO 复位等待、实时串口日志回显与 **「急停放气 (0)」** 安全按钮。
- **BLE 蓝牙网页直连**：对于名称为 `HC-05`、提供 `FFE0/FFE1` GATT 串口服务的 BLE 兼容模块，点击 **「连接HC-05蓝牙」**，无需蓝牙 COM 口。传统经典蓝牙 HC-05 的 SPP 不适用此按钮。接线、回执和排查见 [蓝牙与气囊使用说明](docs/hc05-ble.md)。
- **可选 Python 后端串口桥接**：本地运行 `python3 run.py`（安装了 `pyserial` 时）同样支持 `/api/arduino/*` 串口连接与 AI 回复自动下发；未装 `pyserial` 时零报错降级。
- **双款像素大肥鱼形象**：默认 **经典大肥鱼**（P2 侧颜像素款）+ 可选 **圆润小肥鱼**（Q 版软萌款），均由 `gpt-image-2.6-sunburst` 原生透明通道生成。
- **跨平台零依赖**：支持 GitHub Pages 纯浏览器直连与 Python stdlib 零依赖本地运行（`./start.sh` / `start.bat` / `python3 run.py`）。

## 运行测试

```bash
python3 -m unittest discover -s tests -v
```

蓝牙和气动时序测试（Node.js 18+，无需安装 npm 包）：

```bash
node --test tests/test_hc05_ble.cjs tests/test_hc05_page.cjs tests/test_mimic.cjs tests/test_feedback.cjs
```
