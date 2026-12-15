"""Local terminal for Strata duplex. Run via duplex.ps1 or python -m serve.duplex_client."""
import argparse
import asyncio
import ctypes
import json
import sys
import threading
import time

from websockets.asyncio.client import connect

from . import duplex_desktop as desktop
from .duplex_media import media_source, microphone, video_source
from .duplex_speaker import Speaker

URL = 'ws://127.0.0.1:18241/duplex'


def clean(text):
    return ''.join(ch for ch in str(text) if ch in '\n\t' or 32 <= ord(ch) < 127 or ord(ch) >= 160)


class Duplex:
    def __init__(self, ws, args, speaker):
        self.ws, self.args, self.speaker = ws, args, speaker
        self.mic_epoch = 0
        self.speaking = 0
        self.pending = None
        self.muted = False
        self.done = asyncio.Event()
        self.done.set()

    async def send(self, payload):
        await self.ws.send(payload if isinstance(payload, bytes) else json.dumps(payload, ensure_ascii=False))

    def note(self, message):
        print('\n' + clean(message), flush=True)

    def interrupt(self):
        self.muted = True
        if self.speaker:
            self.speaker.interrupt()
        if self.pending:
            self.pending.cancel()
            self.pending = None

    async def action(self, event):
        name, params = event['name'], event['arguments']
        result = {'ok': False, 'error': 'not approved'}
        try:
            description = desktop.preview(name, params)
            user = ctypes.windll.user32
            user.GetForegroundWindow.restype = ctypes.c_void_p
            window = user.GetForegroundWindow()
            self.note(f'[请求] {description}\n在目标窗口按 F8 后松开确认，Esc 拒绝。切换窗口或等待 15 秒自动取消。')
            end = time.monotonic() + 15
            pressed = False
            armed = not (user.GetAsyncKeyState(0x77) & 0x8000)
            while window and time.monotonic() < end and user.GetForegroundWindow() == window:
                if user.GetAsyncKeyState(0x1B) & 0x8000:
                    break
                down = user.GetAsyncKeyState(0x77) & 0x8000
                if not down and pressed:
                    result = desktop.execute(name, params)
                    break
                if not down:
                    armed = True
                pressed = bool(armed and down)
                await asyncio.sleep(0.025)
        except (ValueError, OSError, TypeError) as exc:
            result = {'ok': False, 'error': str(exc)}
        self.note('[执行结果] ' + str(result))
        await self.send({'type': 'tool_result', 'id': event['id'], 'result': result})

    def output(self, text):
        print(text, end='', flush=True)

    def on_event(self, event):
        pass

    async def receive(self):
        async for raw in self.ws:
            event = json.loads(raw)
            self.on_event(event)
            kind = event['type']
            if kind == 'start':
                self.muted = bool(self.speaking)
                self.done.clear()
            elif kind == 'speech_started':
                self.speaking += 1
                self.interrupt()
            elif kind == 'speech_discarded':
                self.speaking = 0 if event.get('all') else max(0, self.speaking - 1)
                self.muted = bool(self.speaking)
            elif kind == 'injected' and event.get('user'):
                self.muted = bool(self.speaking)
            elif kind == 'transcript' and event.get('final'):
                self.speaking = max(0, self.speaking - 1)
                self.note('[语音] ' + event['text'])
            elif kind == 'delta' and not self.muted:
                text = clean(event['text'])
                self.output(text)
                if self.speaker:
                    self.speaker.feed(text)
            elif kind == 'tool_call':
                if event.get('local'):
                    self.note('[工具] ' + event['name'])
                elif self.args.tools and not self.muted:
                    self.pending = asyncio.create_task(self.action(event))
                else:
                    await self.send({'type': 'tool_result', 'id': event['id'], 'result': {'error': 'disabled'}})
            elif kind == 'tool_result' and self.pending:
                self.pending.cancel()
                self.pending = None
            elif kind == 'error':
                self.interrupt()
                self.note('[错误] ' + event['message'])
                self.done.set()
            elif kind == 'done':
                if self.pending:
                    self.pending.cancel()
                    self.pending = None
                if self.speaker and not self.muted:
                    self.speaker.finish()
                self.output('\n')
                self.done.set()

    async def console(self):
        loop = asyncio.get_running_loop()
        lines = asyncio.Queue()

        def read():
            try:
                for line in sys.stdin:
                    loop.call_soon_threadsafe(lines.put_nowait, line.strip())
                loop.call_soon_threadsafe(lines.put_nowait, None)
            except (RuntimeError, OSError):
                return

        threading.Thread(target=read, daemon=True).start()
        while True:
            line = await lines.get()
            if line == '/quit':
                return
            if line is None:
                if self.args.mic or self.args.media or self.args.screen or self.args.camera is not None:
                    await asyncio.Future()
                await asyncio.wait_for(self.done.wait(), timeout=60)
                if self.speaker:
                    await asyncio.to_thread(self.speaker.wait, 60)
                return
            if not line:
                continue
            self.interrupt()
            if line == '/stop':
                self.mic_epoch += 1
                self.speaking = 0
                await self.send({'type': 'stop'})
            else:
                self.done.clear()
                await self.send({'type': 'text', 'text': line})


async def run(args):
    async with connect(URL, proxy=None, compression=None, close_timeout=2) as ws:
        speaker = Speaker(args.voice, args.rate, output_wav=args.wav) if args.speak or args.wav else None
        client = Duplex(ws, args, speaker)
        tasks = []
        try:
            await client.send({'type': 'session', 'tools': desktop.TOOLS if args.tools else [],
                               'audio': bool(args.mic or args.media), 'threshold_db': args.mic_threshold})
            hello = json.loads(await ws.recv())
            if hello['type'] != 'ready':
                raise RuntimeError(hello.get('message', '服务未就绪'))
            client.note('已连接本地服务。/stop 停止，/quit 退出。可用工具：' + ', '.join(hello['tools']))
            tasks = [asyncio.create_task(client.receive()), asyncio.create_task(client.console())]
            if args.screen or args.camera is not None:
                tasks.append(asyncio.create_task(video_source(client, args)))
            if args.mic:
                tasks.append(asyncio.create_task(microphone(client, args.mic_device)))
            if args.media:
                tasks.append(asyncio.create_task(media_source(client, args)))
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                task.result()
        finally:
            if client.pending:
                client.pending.cancel()
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            if speaker:
                speaker.close()


def main():
    p = argparse.ArgumentParser(description='本机双工客户端，默认文字模式。')
    source = p.add_mutually_exclusive_group()
    source.add_argument('--screen', action='store_true')
    source.add_argument('--camera', type=int)
    source.add_argument('--media', help='音视频文件或流地址，播放其音轨并送入识别器')
    p.add_argument('--mic', action='store_true')
    p.add_argument('--speak', action='store_true')
    p.add_argument('--tools', action='store_true')
    p.add_argument('--voice')
    p.add_argument('--rate', type=int, default=1)
    p.add_argument('--wav', help='将回复写到 WAV 文件，替代扬声器播放')
    p.add_argument('--mic-device')
    p.add_argument('--mic-threshold', type=float, default=-43)
    p.add_argument('--screen-interval', type=float, default=0.35)
    p.add_argument('--edge', type=int, default=640)
    args = p.parse_args()
    if args.media and args.mic:
        p.error('媒体音轨和麦克风需分开使用')
    if args.tools and not args.screen:
        p.error('桌面操作需显式启用主屏幕采集')
    if not 0.1 <= args.screen_interval <= 60 or not 224 <= args.edge <= 1920:
        p.error('采样间隔 0.1–60 秒，画面长边 224–1920 像素')
    if args.mic_device is not None and args.mic_device.isdecimal():
        args.mic_device = int(args.mic_device)
    try:
        asyncio.run(run(args))
    except KeyboardInterrupt:
        return 130
    except Exception as exc:
        print('[错误]', clean(exc), file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
