"""Local Windows SAPI speech output for streaming duplex reply text."""

from __future__ import annotations

from collections import deque
from operator import index
from os import PathLike, fsdecode, fspath
import re
import threading


_ASYNC_TEXT = 1 | 16  # SVSFlagsAsync | SVSFIsNotXML
_PURGE_TEXT = _ASYNC_TEXT | 2  # SVSFPurgeBeforeSpeak
_CREATE_FOR_WRITE = 3  # SSFMCreateForWrite

# Include Chinese punctuation and common Western sentence boundaries. Don't
# split decimals; a chunk ending in a digit and a dot needs more context.
_STOPS = "。！？!?；;…\r\n."
_CLOSERS = "”’」』）】》〉\"')]"
_SENTENCE_END = re.compile(
    r"(?:[。！？!?；;…\r\n]|\.(?=\s|[." + re.escape(_CLOSERS) + r"])|(?<!\d)\.$)+"
    r"[" + re.escape(_CLOSERS) + r"]*"
)
_CONTROLS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")
_PROTOCOL = re.compile(r"<\|[A-Za-z0-9_.:-]{1,96}\|>")
_PROTOCOL_TAIL = re.compile(r"(?:<|<\|[A-Za-z0-9_.:-]{0,96}\|?)\Z")


def _select_voice(sapi, name):
    if name is None:
        # SAPI uses hexadecimal Windows language IDs. Prefer Mandarin voices
        # for mainland China, Singapore and Taiwan before other Chinese voices.
        for language in ("804", "1004", "404", "c04", "1404"):
            tokens = sapi.GetVoices(f"Language={language}")
            if tokens.Count:
                sapi.Voice = tokens.Item(0)
                return
        return  # No installed Chinese SAPI voice: leave the system default.

    name_key = name.casefold()
    tokens = sapi.GetVoices()
    matches = []
    for i in range(tokens.Count):
        token = tokens.Item(i)
        description = token.GetDescription().casefold()
        if name_key == description or name_key == token.Id.casefold():
            sapi.Voice = token
            return
        if name_key in description:
            matches.append(token)
    if len(matches) != 1:
        reason = "ambiguous" if matches else "not installed"
        raise ValueError(f"SAPI voice {name!r} is {reason}; use its full description or token ID")
    sapi.Voice = matches[0]


class Speaker:
    """Speak complete sentences on a worker using only installed SAPI voices.

    ``voice`` is a description (or unique substring) or a SAPI token ID. None
    prefers an installed Chinese voice, falling back to the system default.
    ``rate`` is the native SAPI integer rate (-10 to 10; 0 is normal).
    ``output_wav`` creates or replaces a WAV instead of using speaker output;
    call ``close()`` to finalize the file.
    """

    def __init__(self, voice: str | None = None, rate: int = 1, *,
                 output_wav: str | PathLike[str] | None = None):
        if voice is not None and (not isinstance(voice, str) or not voice.strip()):
            raise ValueError("voice must be a nonempty SAPI voice name or token ID")
        rate = index(rate)
        if not -10 <= rate <= 10:
            raise ValueError("SAPI rate must be between -10 and 10")
        path = fsdecode(fspath(output_wav)) if output_wav is not None else None

        self._cv = threading.Condition()
        self._sentences: deque[str] = deque()
        self._tail = self._protocol_tail = ""
        self._purge = self._purged = 0
        self._busy = self._ready = self._closing = self._stopped = False
        self._error: str | None = None
        self._thread = threading.Thread(
            target=self._run, args=(voice.strip() if voice else None, rate, path),
            name="duplex-sapi", daemon=True,
        )
        self._thread.start()
        try:
            with self._cv:
                self._cv.wait_for(lambda: self._ready or self._stopped)
                self._raise_error()
        except BaseException:
            self._shutdown()
            raise

    def _raise_error(self):
        if self._error is not None:
            raise RuntimeError(f"Windows SAPI speaker: {self._error}")

    def _check_open(self):
        self._raise_error()
        if self._closing or self._stopped:
            raise RuntimeError("speaker is closed")

    def _queue(self, text):
        text = text.strip()
        if text.strip(_STOPS + _CLOSERS + " \t"):
            self._sentences.append(text)

    def feed(self, text: str) -> None:
        """Queue completed sentences from a text delta, retaining the partial tail."""
        with self._cv:
            self._check_open()
            text = self._protocol_tail + _CONTROLS.sub("", text)
            # A model marker may span multiple deltas. Strip it before finding
            # sentence boundaries; neither text nor punctuation is XML-escaped.
            suffix = _PROTOCOL_TAIL.search(text)
            self._protocol_tail = suffix[0] if suffix else ""
            if suffix:
                text = text[:suffix.start()]
            text = self._tail + _PROTOCOL.sub("", text)
            start = 0
            for boundary in _SENTENCE_END.finditer(text):
                end = boundary.end()
                self._queue(text[start:end])
                start = end
            self._tail = text[start:]
            if self._sentences:
                self._cv.notify_all()

    def finish(self) -> None:
        """Queue an unfinished sentence at the end of this reply, without waiting."""
        with self._cv:
            self._check_open()
            self._queue(self._tail + ("<" if self._protocol_tail == "<" else ""))
            self._tail = self._protocol_tail = ""
            if self._sentences:
                self._cv.notify_all()

    def _discard(self):
        self._sentences.clear()
        self._tail = self._protocol_tail = ""

    def interrupt(self) -> None:
        """Discard buffered text and stop active speech without waiting for it to play."""
        with self._cv:
            self._raise_error()
            if self._closing or self._stopped:
                return
            self._discard()
            self._purge += 1
            request = self._purge
            self._cv.notify_all()
            self._cv.wait_for(lambda: self._purged >= request or self._stopped)
            self._raise_error()

    def wait(self, timeout: float | None = None) -> bool:
        """Return True when queued speech has drained, False on timeout in seconds.

        Unfinished text is not queued for playback until ``finish()`` is called.
        """
        with self._cv:
            drained = self._cv.wait_for(lambda: self._stopped or (
                not self._closing and not self._busy and not self._sentences
                and self._purge == self._purged
            ), timeout)
            self._raise_error()
            return drained

    def _shutdown(self):
        with self._cv:
            self._closing = True
            self._discard()
            self._cv.notify_all()
        self._thread.join()

    def close(self) -> None:
        """Cancel remaining speech, finalize WAV output if any, and join the worker."""
        self._shutdown()
        self._raise_error()

    def _run(self, name, rate, output_wav):
        com = None
        try:
            import pythoncom
            from win32com.client import Dispatch

            pythoncom.CoInitializeEx(pythoncom.COINIT_APARTMENTTHREADED)
            com = pythoncom
            sapi = Dispatch("SAPI.SpVoice")
            stream = None
            try:
                if output_wav is not None:
                    stream = Dispatch("SAPI.SpFileStream")
                    stream.Open(output_wav, _CREATE_FOR_WRITE, False)
                try:
                    if stream is not None:
                        sapi.AudioOutputStream = stream
                    _select_voice(sapi, name)
                    sapi.Rate = rate
                    with self._cv:
                        self._ready = True
                        self._cv.notify_all()
                    self._speak(sapi)
                finally:
                    if stream is not None:
                        stream.Close()
            finally:
                sapi = stream = None
        except Exception as exc:
            # Don't retain tracebacks that can keep worker-owned COM objects alive.
            with self._cv:
                self._error = str(exc)
        finally:
            try:
                if com is not None:
                    com.CoUninitialize()
            finally:
                with self._cv:
                    self._stopped = True
                    self._discard()
                    self._cv.notify_all()

    def _speak(self, sapi):
        while True:
            with self._cv:
                self._cv.wait_for(lambda: self._closing or self._busy or self._sentences
                                  or self._purge != self._purged)
                closing = self._closing
                request = self._purge if self._purge != self._purged else 0
                text = None
                if closing and not self._busy:
                    return
                if not closing and not request and not self._busy:
                    text = self._sentences.popleft()
                    self._busy = True

            # A purge always takes priority over the next sentence. No caller
            # thread enters COM or has to wait for the current sentence to end.
            if closing or request:
                sapi.Speak("", _PURGE_TEXT)
                sapi.WaitUntilDone(-1)
                if closing:
                    return
                with self._cv:
                    self._purged = request
                    self._busy = False
                    self._cv.notify_all()
            elif text is not None:
                sapi.Speak(text, _ASYNC_TEXT)
            elif sapi.WaitUntilDone(10):
                with self._cv:
                    self._busy = False
                    self._cv.notify_all()
