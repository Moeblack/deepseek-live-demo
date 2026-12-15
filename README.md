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
