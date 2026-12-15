# DeepSeek Live Demo

How long does it take DeepSeek Flash to see an image and emit a tool call? This small Python demo measures that path with a randomly generated color card. It also supports a separate Mandarin TTS → ASR round trip. No screen capture, microphone, GPU or local model required.

## 快速运行

Python 3.12。将自己的官方密钥设置为环境变量 `DEEPSEEK_API_KEY`，不要写入源码。每次调用按[官方价格](https://api-docs.deepseek.com/zh-cn/quick_start/pricing/)收费。

```sh
git clone https://github.com/Moeblack/deepseek-live-demo.git
cd deepseek-live-demo
python -m pip install -r requirements.txt
python demo.py
python demo.py --runs 5 --hd
python demo.py --voice
```

默认在内存中生成 640×360 JPEG，发给 `deepseek-flash`，关闭思考并读取 SSE 响应。`--hd` 改用 1280×720。`--runs` 控制串行请求次数，复用 HTTP 会话。

`first_tool_ms` 从发起请求计至收到工具调用片段，`tool_done_ms` 计至收到 `finish_reason=tool_calls`。包含网络时间，不含图片生成、工具执行或语音处理。输出同时列出预期颜色、实际参数和 API 返回的用量。

一次实测：黄色色卡识别正确，首段 2369 ms，完整调用 2420 ms，输入 485、输出 37 tokens。单次样本不代表平均性能。

`--voice` 另将固定中文问题合成为 WAV，再把音频交给官方识别接口。此演示不控制桌面，也不提供生成中的原生音视频注入。

[Vision](https://api-docs.deepseek.com/guides/vision/) · [Tool calls](https://api-docs.deepseek.com/guides/tool_calls/) · [TTS](https://api-docs.deepseek.com/guides/tts/) · [ASR](https://api-docs.deepseek.com/guides/asr/)

MIT · Independent community demo.

## Strata Live — 本地 Qwen4 双工实验

[引擎补丁](strata/duplex.patch)与[新增源码](strata/overlay)独立于上面的 DeepSeek API 实验。允许在单次生成途中注入文字和图片。原生单卡 CUDA，关闭 MTP 和批处理。语音通过 CPU SenseVoice 转写，图片逐行注入，高分辨率画面存在明显延迟。

Windows PowerShell 7，Python 3.12，VS 2022 Build Tools，CMake、Ninja、CUDA 13.1，目标 SM120。由本仓库根目录运行：

```powershell
$src = (Resolve-Path ./strata).Path
git clone https://github.com/Niko1221/Strata.git ../Strata-local
cd ../Strata-local
git checkout --detach a88dd186889428aff77f9c1d2ad24974d06e2957
git apply "$src/duplex.patch"
Copy-Item "$src/overlay/*" . -Recurse -Force
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r terminal/requirements.txt websockets==16.0 av sounddevice pywin32 opencv-python onnxruntime kaldi-native-fbank
.\build-duplex.ps1
```

把构建脚本打印的命令依次放到 cmd.exe 执行。将 [Unsloth GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) 的 `UD-IQ4_XS/` 双分片（保留子目录）、`mmproj-F16.gguf` 和 [Qwen 的 tokenizer.json](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/main/tokenizer-compat) 放到 `models/Qwen4-35B-A3B/`。麦克风和内置插话演示需要匹配的 SenseVoiceSmall ONNX 导出，含 `model.onnx`、`config.yaml` 和 `tokens.json`，默认路径 `%APPDATA%\Shandianshuo\models\sensevoice-small`。权重需自行取得。

```powershell
.venv\Scripts\python.exe prepare-duplex.py
.\duplex.ps1
```

服务就绪后在另一个 PowerShell 窗口进入 Strata-local，运行 `cd terminal` 和 `..\.venv\Scripts\python.exe -m serve.duplex_gui`。手动启动服务无需 hc。双工端点 `ws://127.0.0.1:18241/duplex` 无鉴权，勿对外转发。桌面操作默认关闭；启用后 F8 确认、Esc 拒绝。
