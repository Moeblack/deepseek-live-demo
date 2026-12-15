"""Server-side VAD and SenseVoice transcription of 16 kHz s16le PCM."""

from __future__ import annotations

from collections import deque
from contextlib import nullcontext
import json
from pathlib import Path
import os
import struct
import threading


MODEL_SUBDIR = Path("Shandianshuo/models/sensevoice-small")
ASR_DEPS = "numpy onnxruntime PyYAML kaldi-native-fbank"

# FunASR SenseVoiceSmall am.mvn, reproduced in the generated header:
# https://github.com/lovemefan/SenseVoice.cpp/blob/main/sense-voice/csrc/sense-voice-cmvn.h
# Each row is seven identical groups of 80, so normalize mel frames before LFR.
# The Shandianshuo export does not bundle am.mvn or apply CMVN in the ONNX graph.
_MEL_SHIFT = (
    -8.311879, -8.600912, -9.615928, -10.43595, -11.21292, -11.88333, -12.36243, -12.63706,
    -12.88180, -12.83066, -12.89103, -12.95666, -13.19763, -13.40598, -13.49113, -13.55460,
    -13.55639, -13.51915, -13.68284, -13.53289, -13.42107, -13.65519, -13.50713, -13.75251,
    -13.76715, -13.87408, -13.73109, -13.70412, -13.56073, -13.53488, -13.54895, -13.56228,
    -13.59408, -13.62047, -13.64198, -13.66109, -13.62669, -13.58297, -13.57387, -13.47390,
    -13.53063, -13.48348, -13.61047, -13.64716, -13.71546, -13.79184, -13.90614, -14.03098,
    -14.18205, -14.35881, -14.48419, -14.60172, -14.70591, -14.83362, -14.92122, -15.00622,
    -15.05122, -15.03119, -14.99028, -14.92302, -14.86927, -14.82691, -14.79720, -14.76909,
    -14.71356, -14.61277, -14.51696, -14.42252, -14.36405, -14.30451, -14.23161, -14.19851,
    -14.16633, -14.15649, -14.10504, -13.99518, -13.79562, -13.39960, -12.77670, -11.71208,
)
_MEL_SCALE = (
    0.1557750, 0.1544840, 0.1527379, 0.1518718, 0.1506028, 0.1489256, 0.1470670, 0.1447061,
    0.1436307, 0.1443568, 0.1451849, 0.1455157, 0.1452821, 0.1445717, 0.1439195, 0.1435867,
    0.1436018, 0.1438781, 0.1442086, 0.1448844, 0.1454756, 0.1456630, 0.1462680, 0.1467386,
    0.1472724, 0.1476640, 0.1480913, 0.1483739, 0.1488841, 0.1493636, 0.1497088, 0.1500379,
    0.1502916, 0.1505389, 0.1506787, 0.1507102, 0.1505992, 0.1505445, 0.1505938, 0.1508133,
    0.1509569, 0.1512396, 0.1514625, 0.1516195, 0.1516156, 0.1515561, 0.1514966, 0.1513976,
    0.1512612, 0.1510760, 0.1510596, 0.1510431, 0.1510770, 0.1511168, 0.1511917, 0.1510230,
    0.1508045, 0.1505885, 0.1503493, 0.1502373, 0.1501726, 0.1500762, 0.1500065, 0.1499782,
    0.1500570, 0.1502658, 0.1504690, 0.1505335, 0.1505505, 0.1505328, 0.1504275, 0.1502438,
    0.1499674, 0.1497118, 0.1494661, 0.1493102, 0.1493681, 0.1495501, 0.1499738, 0.1509654,
)


class SenseVoice:
    """CPU-only SenseVoiceSmall FunASR ONNX frontend and greedy CTC decoder."""

    def __init__(self, directory: Path, threads: int):
        try:
            import kaldi_native_fbank as fbank
            import numpy as np
            import onnxruntime as ort
            import yaml
        except ImportError as exc:
            raise RuntimeError(f"语音转写需要 {exc.name}；请安装：python -m pip install {ASR_DEPS}") from exc

        model, config, tokens = (directory / name for name in ("model.onnx", "config.yaml", "tokens.json"))
        for path in (model, config, tokens):
            if not path.is_file():
                raise FileNotFoundError(f"找不到本地 SenseVoice 文件：{path}")
        frontend = yaml.safe_load(config.read_text(encoding="utf-8-sig"))["frontend_conf"]
        self.rate = int(frontend["fs"])
        self.lfr_m = int(frontend["lfr_m"])
        self.lfr_n = int(frontend["lfr_n"])
        n_mels = int(frontend["n_mels"])
        if self.rate != 16000 or (n_mels, self.lfr_m, self.lfr_n) != (80, 7, 6):
            raise ValueError("需要闪电说 SenseVoiceSmall 的 16 kHz / 80 mel / 7×6 LFR 前端配置")

        self.tokens = json.loads(tokens.read_text(encoding="utf-8-sig"))
        if not isinstance(self.tokens, list) or not all(isinstance(piece, str) for piece in self.tokens):
            raise ValueError("tokens.json 应为按 ID 排列的字符串数组")
        self.np, self.fbank = np, fbank
        self.shift = np.asarray(_MEL_SHIFT, dtype=np.float32)
        self.scale = np.asarray(_MEL_SCALE, dtype=np.float32)
        self.opts = fbank.FbankOptions()
        self.opts.frame_opts.samp_freq = self.rate
        self.opts.frame_opts.dither = 0.0  # deterministic overlapping hypotheses
        self.opts.frame_opts.window_type = frontend["window"]
        self.opts.frame_opts.frame_length_ms = float(frontend["frame_length"])
        self.opts.frame_opts.frame_shift_ms = float(frontend["frame_shift"])
        self.opts.frame_opts.snip_edges = True
        self.opts.mel_opts.num_bins = n_mels
        self.opts.energy_floor = 0.0

        session_opts = ort.SessionOptions()
        session_opts.intra_op_num_threads = threads
        session_opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.session = ort.InferenceSession(
            str(model), sess_options=session_opts, providers=["CPUExecutionProvider"]
        )

    def transcribe(self, pcm: bytes) -> str:
        np = self.np
        if not any(pcm):
            return ''
        fbank = self.fbank.OnlineFbank(self.opts)
        # This export expects Kaldi features from PCM on the int16 scale.
        fbank.accept_waveform(self.rate, np.frombuffer(pcm, dtype="<i2").astype(np.float32).tolist())
        count = fbank.num_frames_ready
        if count == 0:
            return ""
        mel = np.asarray([fbank.get_frame(i) for i in range(count)], dtype=np.float32)
        mel = (mel + self.shift) * self.scale
        centers = np.arange(0, count, self.lfr_n)[:, None]
        offsets = np.arange(self.lfr_m) - (self.lfr_m - 1) // 2
        speech = mel[(centers + offsets).clip(0, count - 1)].reshape(1, len(centers), -1)
        logits, lengths = self.session.run(["ctc_logits", "encoder_out_lens"], {
            "speech": speech,
            "speech_lengths": np.array([len(centers)], dtype=np.int32),
            "language": np.array([0], dtype=np.int32),  # auto
            "textnorm": np.array([14], dtype=np.int32),  # with ITN
        })
        ids = logits[0, :int(lengths[0])].argmax(axis=-1)
        # Four query frames contain language/event/emotion/ITN metadata, not speech.
        if any(self.tokens[i] == "<|nospeech|>" for i in ids[:4]):
            return ""
        pieces = []
        prev = 0  # CTC blank
        for i in ids[4:]:
            if i != prev and i > 2:
                token = self.tokens[i]
                if not token.startswith("<|"):
                    pieces.append(token)
            prev = i  # a blank separates two copies of the same token
        return "".join(pieces).replace("▁", " ").strip()


_RATE = 16000
_FRAME_BYTES = _RATE * 40 // 1000 * 2
_END_SILENCE = 9  # 360 ms
_PRE_ROLL = 4
_MIN_VOICE = 5
_FIRST_PARTIAL = 20
_PARTIAL_STEP = 16
_MAX_UTTERANCE = 30_000 // 40
_MAX_INPUT_BYTES = 32 * _RATE * 2
_MAX_INPUT_PACKETS = 256
_MAX_FINALS = 4

_model: SenseVoice | None = None
_model_lock = threading.Lock()  # one lazy model and one CPU inference at a time


class AudioInput:
    """One connection's raw 16 kHz mono signed little-endian PCM input.

    Workers call emit(kind, **kwargs) and submit(text); callbacks must be
    thread-safe. VAD confirms speech after five voiced frames and ends it at
    360 ms of trailing PCM silence or commit(). An announced utterance ends
    with a final transcript or speech_discarded, unless stopped or closed.
    Input overrun discards the whole audio epoch (speech_discarded, all=True).

    To order submit atomically against a websocket stop, supply its queue
    lock as submit_lock and hold it while resetting/closing audio and clearing
    the instruction queue. Only submit runs with that lock held. The first
    audio session to load the shared CPU model sets its thread count.
    """

    def __init__(self, emit, submit, *, threshold_db: float = -43,
                 threads: int | None = None, submit_lock=None):
        if not -100 <= threshold_db <= 0:
            raise ValueError("threshold_db must be between -100 and 0")
        if threads is not None and threads < 1:
            raise ValueError("threads must be positive")
        self._threshold_sq = (32768 * 10 ** (threshold_db / 20)) ** 2
        self._threads = threads if threads is not None else min(4, os.cpu_count() or 1)
        self._emit, self._submit = emit, submit
        self._submit_lock = submit_lock
        self._cv = threading.Condition()
        self._closed = False
        self._epoch = 0
        self._rearm = False
        self._active: object | None = None
        self._input: deque[bytes | memoryview | None] = deque()
        self._input_bytes = 0
        self._input_overflow = False
        self._stream_odd = self._skip_leading_byte = False
        self._finals: deque[tuple[int, bytes]] = deque()
        self._partial: tuple[int, object, bytes] | None = None
        self._decoder: threading.Thread | None = None
        threading.Thread(target=self._capture, name="duplex-vad", daemon=True).start()

    def feed(self, pcm: bytes) -> None:
        """Queue PCM without waiting for VAD or ASR; packet boundaries are arbitrary."""
        if not pcm:
            return
        with self._cv:
            if self._closed:
                return
            stream_odd = self._stream_odd ^ bool(len(pcm) & 1)
            if (len(self._input) >= _MAX_INPUT_PACKETS or
                    self._input_bytes + len(pcm) > _MAX_INPUT_BYTES):
                # Never transcribe across dropped samples or submit the remaining tail.
                self._discard(rearm=True)
                self._input_overflow = True
                self._stream_odd = self._skip_leading_byte = stream_odd
                self._cv.notify_all()
                return
            self._stream_odd = stream_odd
            if self._skip_leading_byte:
                # Dropped audio may end halfway through a sample.
                self._skip_leading_byte = False
                packet = memoryview(pcm)[1:]
            else:
                packet = pcm
            if packet:
                self._input.append(packet)
                self._input_bytes += len(packet)
                self._cv.notify_all()

    def commit(self) -> None:
        """Request a final decode of active speech after all preceding PCM."""
        with self._cv:
            if not self._closed and (not self._input or self._input[-1] is not None):
                self._input.append(None)
                self._stream_odd = self._skip_leading_byte = False
                self._cv.notify_all()

    def reset(self) -> None:
        """Discard pending audio and results; rearm after an interrupted phrase ends."""
        with self._cv:
            if not self._closed:
                self._discard(rearm=self._rearm or self._active is not None)
                self._cv.notify_all()

    def close(self) -> None:
        """Discard work and stop the workers without waiting for in-flight ASR."""
        with self._cv:
            if not self._closed:
                self._closed = True
                self._discard(rearm=False)
                self._cv.notify_all()

    def _discard(self, *, rearm: bool) -> None:
        # Called under _cv. Work already dequeued is invalidated by its epoch.
        self._epoch += 1
        self._active = self._partial = None
        self._rearm = rearm
        self._input.clear()
        self._input_bytes = 0
        self._input_overflow = False
        self._stream_odd = self._skip_leading_byte = False
        self._finals.clear()

    def _live(self, epoch: int, token: object | None = None) -> bool:
        with self._cv:
            return not self._closed and self._epoch == epoch and (token is None or self._active is token)

    def _event(self, epoch: int, kind: str, /, *, token: object | None = None, **kwargs) -> bool:
        if not self._live(epoch, token):
            return False
        try:
            self._emit(kind, **kwargs)
        except Exception:
            # In particular, a websocket can disconnect during a callback.
            return False
        return True

    def _voiced(self, block: bytes) -> bool:
        if not block:
            return False
        samples = struct.unpack(f"<{len(block) // 2}h", block)
        mean = sum(samples) / len(samples)
        # Ignore DC offset; retain the original client's energy threshold.
        return sum(sample * sample for sample in samples) / len(samples) - mean * mean >= self._threshold_sq

    def _capture(self) -> None:
        epoch = -1
        token = None
        tail = b""
        history: deque[bytes] = deque(maxlen=_PRE_ROLL)
        window: list[bytes] = []
        voice = silence = 0
        next_partial = _FIRST_PARTIAL

        def frame(block: bytes, *, commit: bool = False) -> bool:
            nonlocal token, voice, silence, next_partial
            speaking = self._voiced(block)
            with self._cv:
                if self._closed or self._epoch != epoch:
                    return False
                if self._rearm:
                    silence = 0 if speaking else silence + 1
                    if commit or silence >= _END_SILENCE:
                        self._rearm = False
                        silence = 0
                    return True
                started = token is None and speaking
                if started:
                    token = self._active = object()
            if token is None:
                if commit:
                    history.clear()
                else:
                    history.append(block)
                return True
            if started:
                window.extend(history)
                history.clear()
            if block:
                window.append(block)
                voice += int(speaking)
                silence = 0 if speaking else silence + 1
                if speaking and voice == _MIN_VOICE:
                    self._event(epoch, "speech_started")
            if commit or silence >= _END_SILENCE:
                # Keep a short right context but don't send the entire silence to ASR.
                end = len(window) - max(0, silence - 3)
                pcm = b"".join(window[:end]) if voice >= _MIN_VOICE else b""
                self._queue_decode(epoch, token, pcm, final=True)
                if not commit and silence:
                    history.extend(window[-min(_PRE_ROLL, silence):])
            elif len(window) - silence > _MAX_UTTERANCE:
                # Refuse overlong speech rather than submitting a truncated instruction.
                with self._cv:
                    if self._epoch != epoch:
                        return False
                    self._active = self._partial = None
                    self._rearm = True
                if voice >= _MIN_VOICE:
                    self._event(epoch, "speech_discarded")
                self._event(epoch, "error", message="Audio utterance exceeded 30 seconds")
            else:
                if speaking and voice >= _MIN_VOICE and len(window) >= next_partial:
                    next_partial = len(window) + _PARTIAL_STEP
                    self._queue_decode(epoch, token, b"".join(window), final=False)
                return True
            window.clear()
            token = None
            voice = silence = 0
            next_partial = _FIRST_PARTIAL
            return True

        while True:
            with self._cv:
                self._cv.wait_for(lambda: self._closed or self._epoch != epoch or
                                  self._input or self._input_overflow)
                if self._closed:
                    return
                current = self._epoch
                overflow, self._input_overflow = self._input_overflow, False
                if self._input:
                    packet = self._input.popleft()
                    if packet is not None:
                        self._input_bytes -= len(packet)
                else:
                    packet = b""
            if current != epoch:
                epoch = current
                tail = b""
                history.clear()
                window.clear()
                token = None
                voice = silence = 0
                next_partial = _FIRST_PARTIAL
            if overflow:
                self._event(epoch, "speech_discarded", all=True)
                self._event(epoch, "error", message="Audio input queue overflow; dropped buffered audio")
            if packet is None:
                frame(tail[:len(tail) & ~1], commit=True)  # ignore an incomplete final sample
                tail = b""
            elif packet:
                data = tail + bytes(packet)
                full = len(data) // _FRAME_BYTES * _FRAME_BYTES
                for offset in range(0, full, _FRAME_BYTES):
                    if not frame(data[offset:offset + _FRAME_BYTES]):
                        break
                tail = data[full:]

    def _queue_decode(self, epoch: int, token: object, pcm: bytes, *, final: bool) -> None:
        overflow = False
        start_decoder = None
        with self._cv:
            if self._closed or self._epoch != epoch or self._active is not token:
                return
            if final:
                self._active = self._partial = None
                if not pcm:
                    return
                if len(self._finals) >= _MAX_FINALS:
                    overflow = True
                else:
                    self._finals.append((epoch, pcm))
            elif not self._finals:
                # Previews are replaceable. Complete utterances are FIFO and take precedence.
                self._partial = (epoch, token, pcm)
            if self._decoder is None:
                start_decoder = self._decoder = threading.Thread(target=self._decode, name="duplex-asr", daemon=True)
            self._cv.notify_all()
        if start_decoder is not None:
            start_decoder.start()
        if overflow:
            self._event(epoch, "speech_discarded")
            self._event(epoch, "error", message="Audio transcription queue is full; dropped utterance")

    def _decode(self) -> None:
        global _model
        while True:
            with self._cv:
                self._cv.wait_for(lambda: self._closed or self._finals or self._partial is not None)
                if self._closed:
                    return
                if self._finals:
                    epoch, pcm = self._finals.popleft()
                    token = None
                else:
                    epoch, token, pcm = self._partial
                    self._partial = None
            try:
                with _model_lock:
                    if not self._live(epoch, token):
                        continue
                    if _model is None:
                        appdata = Path(os.environ.get("APPDATA") or Path.home() / "AppData/Roaming")
                        _model = SenseVoice(appdata / MODEL_SUBDIR, self._threads)
                    if not self._live(epoch, token):
                        continue
                    text = _model.transcribe(pcm).strip()
            except Exception as exc:
                if token is None:
                    self._event(epoch, "speech_discarded")
                    self._event(epoch, "error", message=str(exc) or type(exc).__name__)
                continue
            if token is not None:
                if text:
                    self._event(epoch, "transcript", token=token, text=text, final=False)
            elif not text:
                self._event(epoch, "speech_discarded")
            elif self._event(epoch, "transcript", text=text, final=True):
                # Socket I/O above is outside the locks. The session lock makes
                # this epoch check and insertion atomic against stop/reset.
                try:
                    with self._submit_lock if self._submit_lock is not None else nullcontext():
                        if self._live(epoch):
                            self._submit(text)
                except Exception as exc:
                    self._event(epoch, "error", message=str(exc) or type(exc).__name__)

