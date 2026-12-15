"""Binary websocket media: A + 16 kHz mono S16LE, V + complete JPEG."""
import asyncio
import io
import time

from PIL import Image, ImageChops, ImageGrab


class Video:
    def __init__(self, edge):
        self.previous = None
        self.edge = edge

    def packet(self, image):
        preview = image.resize((160, 90), Image.Resampling.BOX).convert('RGB')
        if self.previous is not None:
            hist = ImageChops.difference(preview, self.previous).histogram()
            if sum(sum(hist[i + 18:i + 256]) for i in (0, 256, 512)) < 18:
                return None
        self.previous = preview
        image.thumbnail((self.edge, self.edge), Image.Resampling.BILINEAR)
        with io.BytesIO() as buf:
            image.convert('RGB').save(buf, 'JPEG', quality=80)
            return b'V' + buf.getvalue()


async def microphone(client, device):
    import sounddevice as sd
    loop = asyncio.get_running_loop()
    inbox = asyncio.Queue(25)

    def enqueue(epoch, data):
        if inbox.full():
            inbox.get_nowait()
        inbox.put_nowait((epoch, data))

    def capture(indata, frames, timing, status):
        loop.call_soon_threadsafe(enqueue, client.mic_epoch, bytes(indata))

    with sd.RawInputStream(samplerate=16000, channels=1, dtype='int16', blocksize=640,
                           device=device, callback=capture):
        client.note('[麦克风] 已接入本地语音服务，建议使用耳机。')
        while True:
            epoch, pcm = await inbox.get()
            if epoch == client.mic_epoch:
                await client.send(b'A' + pcm)


async def video_source(client, args):
    video = Video(args.edge)
    camera = None
    if args.camera is not None:
        import cv2
        camera = await asyncio.to_thread(cv2.VideoCapture, args.camera, cv2.CAP_DSHOW)
        if not camera.isOpened():
            camera.release()
            raise RuntimeError('无法打开选定的摄像头')
        client.note('[视频] 摄像头已开启。')
    else:
        client.note('[视频] 正在采集主屏幕。')

    def capture():
        if camera is None:
            return video.packet(ImageGrab.grab())
        ok, bgr = camera.read()
        if not ok:
            raise RuntimeError('读取摄像头失败')
        return video.packet(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))

    try:
        while True:
            started = time.monotonic()
            data = await asyncio.to_thread(capture)
            if data:
                await client.send(data)
            await asyncio.sleep(max(0, args.screen_interval - (time.monotonic() - started)))
    finally:
        if camera is not None:
            camera.release()


async def media_source(client, args):
    import av
    video = Video(args.edge)
    resample = av.AudioResampler(format='s16', layout='mono', rate=16000)
    stream = await asyncio.to_thread(av.open, args.media, timeout=(8, 5))
    tracks = list(stream.streams.video[:1]) + list(stream.streams.audio[:1])
    if not tracks:
        stream.close()
        raise ValueError('媒体中没有可用的音频或视频轨道')
    client.note('[媒体] 按播放时间发送画面和音频，/quit 退出。')
    frames = stream.decode(*tracks)
    origin = None
    next_frame = 0
    try:
        while True:
            frame = await asyncio.to_thread(next, frames, None)
            if frame is None:
                break
            now = time.monotonic()
            stamp = frame.time
            if stamp is not None:
                if origin is None:
                    origin = now - stamp
                delay = origin + stamp - now
                if delay > 0:
                    await asyncio.sleep(delay)
            if isinstance(frame, av.VideoFrame):
                now = time.monotonic()
                if now < next_frame:
                    continue
                next_frame = now + args.screen_interval
                data = await asyncio.to_thread(lambda: video.packet(frame.to_image()))
                if data:
                    await client.send(data)
            else:
                for part in resample.resample(frame):
                    await client.send(b'A' + part.to_ndarray().tobytes())
        if stream.streams.audio:
            for part in resample.resample(None):
                await client.send(b'A' + part.to_ndarray().tobytes())
            await client.send({'type': 'audio_commit'})
        client.note('[媒体] 播放结束，可继续输入或 /quit。')
    finally:
        stream.close()
    await asyncio.Future()
