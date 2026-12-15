"""Windows desktop demo for the local Strata duplex server."""
import asyncio
import ctypes
import io
import json
import queue
import random
import subprocess
import sys
import tempfile
import threading
import time
import tkinter as tk
from pathlib import Path
from types import SimpleNamespace

from PIL import Image, ImageTk
from websockets.asyncio.client import connect

from .duplex_client import Duplex, URL, Speaker, desktop, clean
from .duplex_media import microphone, video_source, Video

ROOT = Path(__file__).resolve().parents[2]
BG, PANEL, TEXT, DIM = '#10151e', '#192231', '#eff5ff', '#a2b3cb'
MINT, BLUE, RED = '#60e1c1', '#8eb9ff', '#ff968b'


def demo_audio():
    import av
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / 'question.wav'
        voice = Speaker(rate=4, output_wav=path)
        try:
            voice.feed('停止数数，告诉我画面是什么颜色。')
            voice.finish()
            if not voice.wait(10):
                raise RuntimeError('合成语音超时')
        finally:
            voice.close()
        convert = av.AudioResampler(format='s16', layout='mono', rate=16000)
        with av.open(str(path)) as source:
            return b''.join(chunk.to_ndarray().tobytes() for frame in source.decode(audio=0)
                            for chunk in convert.resample(frame))


async def ensure_service(post):
    for attempt in range(151):
        try:
            _, writer = await asyncio.wait_for(asyncio.open_connection('127.0.0.1', 18241), 2)
            writer.close()
            await writer.wait_closed()
            return
        except OSError:
            if attempt == 0:
                post('status', '正在加载本地模型…')
                proc = await asyncio.create_subprocess_exec(
                    'hc', 'run', '--bg', '--outlive-parent', '--cwd', str(ROOT), '--',
                    'pwsh', '-NoProfile', '-File', './duplex.ps1', creationflags=subprocess.CREATE_NO_WINDOW,
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                if await proc.wait():
                    raise RuntimeError('无法启动服务，请在项目目录运行 .\\duplex.ps1')
            await asyncio.sleep(1)
    raise RuntimeError('模型未就绪，请检查显存和 Strata 服务')


class WindowClient(Duplex):
    def __init__(self, ws, args, speaker, post):
        super().__init__(ws, args, speaker)
        self.post = post
        self.started = asyncio.Event()
        self.in_demo = False
        self.demo_count = 0
        self.injected = False

    def note(self, message):
        self.post('note', message)

    def output(self, text):
        self.started.set()
        if self.in_demo and not self.injected:
            self.demo_count += len(text)
            if self.demo_count > 68:
                return
        self.post('delta', text)

    async def send(self, payload):
        if isinstance(payload, bytes) and payload.startswith(b'V'):
            self.post('preview', payload[1:])
        await super().send(payload)

    def on_event(self, event):
        kind = event['type']
        if kind == 'start':
            self.post('status', '正在回答')
            self.post('label', 'QWEN4')
        elif kind == 'speech_started':
            self.post('status', '正在听')
        elif kind == 'transcript':
            self.post('partial', '' if event['final'] else event['text'])
        elif kind == 'injected' and event.get('user'):
            self.injected = True
            self.post('label', f"已插话  ·  同一轮第 {event['after_tokens']} 个 token 后")
            self.post('status', '按新指令回答')
        elif kind == 'tool_call':
            self.post('status', '调用工具' if event.get('local') else '等待 F8 确认')
        elif kind == 'tool_result':
            self.post('status', '正在回答')
        elif kind in ('done', 'speech_discarded'):
            self.post('status', '会话中')

    async def demo(self):
        self.in_demo = True
        self.post('status', '准备合成语音')
        audio = await asyncio.to_thread(demo_audio)
        color = random.choice(['#1255ff', '#ff1818', '#00de26', '#ffff00'])
        await self.send(Video(320).packet(Image.new('RGB', (320, 192), color)))
        self.note('演示开始：先让模型数数，再用合成语音问它色卡的颜色。')
        self.done.clear()
        await self.send({'type': 'text', 'text': '从1连续数到1000，数字之间用空格隔开。收到插话后请立即停止，按新要求简短作答，不要添加日期时间等无关信息。'})
        await asyncio.wait_for(self.started.wait(), 25)
        await asyncio.sleep(.16)
        for i in range(0, len(audio), 1280):
            await self.send(b'A' + audio[i:i + 1280])
            await asyncio.sleep(.04)
        await self.send({'type': 'audio_commit'})
        await asyncio.wait_for(self.done.wait(), 25)
        if self.speaker:
            await asyncio.to_thread(self.speaker.wait, 10)


async def session(args, post, commands):
    await ensure_service(post)
    if args.ending.is_set():
        return
    async with connect(URL, proxy=None, compression=None, close_timeout=1) as ws:
        speaker = Speaker() if args.speak else None
        client = WindowClient(ws, args, speaker, post)
        tasks = []

        async def control():
            while True:
                command, text = await commands.get()
                client.interrupt()
                if command == 'end' or command == 'stop':
                    client.mic_epoch += 1
                    client.speaking = 0
                    await client.send({'type': 'stop'})
                    if command == 'end' or args.demo:
                        return
                    post('status', '已停止回答')
                else:
                    post('label', '你')
                    post('delta', text + '\n')
                    await client.send({'type': 'text', 'text': text})

        try:
            await client.send({'type': 'session', 'audio': args.mic or args.demo,
                               'tools': desktop.TOOLS if args.tools else []})
            hello = json.loads(await asyncio.wait_for(ws.recv(), 8))
            if hello.get('type') != 'ready':
                raise RuntimeError(hello.get('message', '连接未就绪'))
            if args.ending.is_set():
                return
            post('status', '会话中')
            tasks = [asyncio.create_task(client.receive()), asyncio.create_task(control())]
            if args.demo:
                tasks.append(asyncio.create_task(client.demo()))
            if args.mic:
                tasks.append(asyncio.create_task(microphone(client, None)))
            if args.screen or args.camera is not None:
                tasks.append(asyncio.create_task(video_source(client, args)))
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


class App:
    def __init__(self, root):
        self.root = root
        root.title('Strata Live  ·  本地双工助手')
        root.configure(bg=BG)
        root.minsize(810, 550)
        root.geometry('935x625')
        self.events = queue.Queue()
        self.commands = None
        self.loop = None
        self.controls = []
        self.active = self.demo = False
        self.body = tk.Frame(root, bg=BG, padx=22, pady=18)
        self.body.pack(fill='both', expand=True)
        header = tk.Frame(self.body, bg=BG)
        header.pack(fill='x', pady=(0, 16))
        self.label(header, 'Strata Live', 19, TEXT, True).pack(side='left')
        self.label(header, '   /   Qwen4-35B-A3B', 11, DIM).pack(side='left', pady=(5, 0))
        self.state = self.label(header, '等待开始', 11, MINT, True)
        self.state.pack(side='right')
        main = tk.Frame(self.body, bg=BG)
        main.pack(fill='both', expand=True)
        left = tk.Frame(main, bg=PANEL, padx=16, pady=14)
        left.pack(side='left', fill='y', padx=(0, 16))
        self.label(left, '画面来源', 11, TEXT, True).pack(anchor='w')
        self.preview = tk.Canvas(left, width=232, height=130, highlightthickness=0, bg='#0d121b')
        self.preview.pack(pady=(10, 8))
        self.clear_preview()
        self.source = tk.StringVar(value='off')
        row = tk.Frame(left, bg=PANEL)
        row.pack(fill='x', pady=(0, 10))
        for val, name in [('off', '关闭'), ('screen', '主屏幕'), ('camera', '摄像头')]:
            b = tk.Radiobutton(row, text=name, variable=self.source, value=val, command=self.source_changed,
                               **self.opts())
            b.pack(side='left', expand=True)
            self.controls.append(b)
        self.mic, self.speak, self.tools = tk.BooleanVar(), tk.BooleanVar(), tk.BooleanVar()
        for var, name in [(self.mic, '麦克风输入'), (self.speak, '语音朗读'), (self.tools, '桌面操作 · 每次确认')]:
            b = tk.Checkbutton(left, text=name, variable=var, **self.opts())
            b.pack(anchor='w', pady=3)
            self.controls.append(b)
        self.source_changed()
        self.label(left, '使用麦克风时建议戴耳机', 9, DIM).pack(anchor='w', pady=(9, 10))
        self.toggle = self.button(left, '开始会话', self.change, MINT, BG)
        self.toggle.pack(fill='x', side='bottom', pady=(8, 0))
        self.quick = self.button(left, '体验插话', lambda: self.start(True))
        self.quick.pack(fill='x', side='bottom')
        right = tk.Frame(main, bg=BG)
        right.pack(fill='both', expand=True)
        top = tk.Frame(right, bg=BG)
        top.pack(fill='x', pady=(0, 9))
        self.label(top, '实时对话', 12, TEXT, True).pack(side='left')
        self.clock = self.button(top, '调用本机时钟', lambda: self.ask('请调用 local_time，告诉我现在几点。'))
        self.clock.pack(side='right')
        self.log = tk.Text(right, wrap='char', bg=PANEL, fg=TEXT, relief='flat', insertbackground=TEXT,
                           font=('Microsoft YaHei UI', 11), padx=16, pady=9, width=34, height=8,
                           spacing2=4, state='disabled', selectbackground='#375a86')
        self.log.pack(fill='both', expand=True)
        for tag, color in [('label', MINT), ('note', BLUE), ('error', RED)]:
            self.log.tag_configure(tag, foreground=color, spacing1=5)
        self.append('note', '点击左下角的「体验插话」，看模型边数数边听问题。\n演示使用随机色卡和合成语音，不采集你的设备。\n')
        self.append('delta', '\n想自己试？选好左侧输入，点击「开始会话」。\n也可以直接在下方输入问题，按回车发送。\n')
        self.partial = self.label(right, '', 10, DIM)
        self.partial.pack(fill='x', pady=7)
        bottom = tk.Frame(right, bg=BG)
        bottom.pack(fill='x')
        self.entry = tk.Entry(bottom, bg=PANEL, fg=TEXT, insertbackground=MINT, font=('Microsoft YaHei UI', 11),
                              relief='flat', highlightthickness=1, highlightbackground='#364456', highlightcolor=MINT)
        self.entry.pack(side='left', fill='x', expand=True, ipady=9)
        self.entry.bind('<Return>', lambda e: self.ask())
        self.send_button = self.button(bottom, '发送', self.ask, MINT, BG)
        self.send_button.pack(side='left', padx=7)
        self.button(bottom, '打断', self.stop, '#402833', '#ffb7bb').pack(side='right')
        self.entry.focus_set()
        root.bind('<Escape>', lambda e: self.stop())
        root.protocol('WM_DELETE_WINDOW', self.close)
        root.after(25, self.drain)
        if '--demo' in sys.argv:
            root.after(250, lambda: self.start(True))

    def opts(self):
        return dict(bg=PANEL, fg=TEXT, font=('Microsoft YaHei UI', 10), activebackground=PANEL,
                    activeforeground=MINT, selectcolor=BG, highlightthickness=0, disabledforeground=DIM)

    def label(self, parent, text, size, color, bold=False):
        return tk.Label(parent, text=text, font=('Microsoft YaHei UI', size, 'bold' if bold else 'normal'),
                        fg=color, bg=parent['bg'], anchor='w')

    def button(self, parent, title, fn, bg='#283a50', fg=TEXT):
        return tk.Button(parent, text=title, command=fn, bg=bg, fg=fg, activebackground=BLUE, activeforeground=BG,
                         disabledforeground=DIM, bd=0, padx=13, pady=8, cursor='hand2', font=('Microsoft YaHei UI', 10, 'bold'))

    def source_changed(self):
        enabled = self.source.get() == 'screen'
        if not enabled:
            self.tools.set(False)
        self.controls[-1].configure(state='normal' if enabled else 'disabled')

    def clear_preview(self):
        self.preview.delete('all')
        self.picture = None
        self.preview.create_text(116, 65, text='未共享画面', fill=DIM, font=('Microsoft YaHei UI', 10))

    def append(self, tag, text):
        self.log.configure(state='normal')
        self.log.insert('end', clean(text), tag)
        self.log.see('end')
        self.log.configure(state='disabled')

    def drain(self):
        parts = []
        while not self.events.empty():
            tag, text = self.events.get_nowait()
            if tag == 'delta':
                parts.append(text)
                continue
            if parts:
                self.append('delta', ''.join(parts))
                parts.clear()
            if tag == 'preview':
                img = Image.open(io.BytesIO(text))
                img.thumbnail((232, 130))
                self.picture = ImageTk.PhotoImage(img)
                self.preview.delete('all')
                self.preview.create_image(116, 65, image=self.picture)
            elif tag == 'status':
                self.state.configure(text=text)
            elif tag == 'partial':
                self.partial.configure(text=clean(text)[-35:])
            elif tag == 'end':
                self.active = False
                self.state.configure(text='演示结束' if self.demo else '会话已结束')
                self.partial.configure(text='')
                if not self.demo:
                    self.clear_preview()
                self.toggle.configure(text='开始会话', bg=MINT, fg=BG)
                for w in [*self.controls, self.quick, self.entry, self.send_button, self.clock]:
                    w.configure(state='normal')
                self.source_changed()
            else:
                self.append(tag, '\n' + text + '\n')
        if parts:
            self.append('delta', ''.join(parts))
        self.root.after(30, self.drain)

    def start(self, demo=False):
        if self.active:
            return
        self.active, self.demo = True, demo
        self.clear_preview()
        self.state.configure(text='连接本机…')
        self.toggle.configure(text='结束演示' if demo else '结束会话', bg='#402833', fg=RED)
        for w in [*self.controls, self.quick] + ([self.entry, self.send_button, self.clock] if demo else []):
            w.configure(state='disabled')
        source = 'off' if demo else self.source.get()
        self.ending = threading.Event()
        args = SimpleNamespace(ending=self.ending, mic=not demo and self.mic.get(), demo=demo, speak=self.speak.get(),
                               camera=0 if source == 'camera' else None, screen=source == 'screen',
                               tools=not demo and self.tools.get(), edge=640, screen_interval=.5)
        self.commands = asyncio.Queue()
        self.loop = asyncio.new_event_loop()
        post = lambda kind, data: self.events.put((kind, data))

        def worker():
            try:
                self.loop.run_until_complete(session(args, post, self.commands))
            except Exception as exc:
                post('error', str(exc) or type(exc).__name__)
            finally:
                self.loop.close()
                post('end', '')
        threading.Thread(target=worker, daemon=True).start()

    def command(self, kind, text=''):
        if self.active and kind == 'end':
            self.ending.set()
        if self.active and not self.loop.is_closed():
            self.loop.call_soon_threadsafe(self.commands.put_nowait, (kind, text))

    def change(self):
        if self.active:
            self.command('end')
        else:
            self.start()

    def ask(self, text=None):
        text = text or self.entry.get().strip()
        if not text:
            return
        if not self.active:
            self.start()
        self.command('ask', text)
        self.entry.delete(0, 'end')

    def stop(self):
        self.command('stop')

    def close(self):
        self.command('end')
        self.root.after(160, self.root.destroy)


if __name__ == '__main__':
    ctypes.windll.user32.SetProcessDPIAware()
    root = tk.Tk()
    app = App(root)
    root.update_idletasks()
    # Keep the assistant's live transcript out of its own desktop stream.
    user = ctypes.windll.user32
    user.GetParent.restype = ctypes.c_void_p
    user.SetWindowDisplayAffinity(ctypes.c_void_p(user.GetParent(root.winfo_id())), 0x11)
    root.mainloop()
