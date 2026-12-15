"""Measure DeepSeek vision -> streamed tool call. No desktop access."""
import argparse
import base64
import io
import json
import os
import secrets
import time

import requests
from PIL import Image

API = 'https://api.deepseek.com'
COLORS = ['red', 'blue', 'lime', 'yellow']


def run(session, size):
    expected = secrets.choice(COLORS)
    buf = io.BytesIO()
    Image.new('RGB', size, expected).save(buf, 'JPEG')
    url = 'data:image/jpeg;base64,' + base64.b64encode(buf.getvalue()).decode()
    payload = {
        'model': 'deepseek-flash', 'thinking': {'type': 'disabled'},
        'stream': True, 'stream_options': {'include_usage': True}, 'max_tokens': 96,
        'messages': [{'role': 'user', 'content': [
            {'type': 'text', 'text': 'Call report_color with the color of this image.'},
            {'type': 'image_url', 'image_url': {'url': url}}]}],
        'tools': [{'type': 'function', 'function': {
            'name': 'report_color', 'description': 'Report a solid color. Use lime for green.',
            'parameters': {'type': 'object', 'required': ['color'], 'properties': {
                'color': {'type': 'string', 'enum': COLORS}}}}}]
    }
    first = usage = finish = None
    name = args = ''
    start = time.perf_counter()
    with session.post(API + '/chat/completions', json=payload, stream=True, timeout=30) as res:
        res.raise_for_status()
        for line in res.iter_lines(chunk_size=1):
            if not line.startswith(b'data:'):
                continue
            data = line[5:].strip()
            if data == b'[DONE]':
                break
            chunk = json.loads(data)
            usage = chunk.get('usage') or usage
            for choice in chunk.get('choices', []):
                for call in choice['delta'].get('tool_calls') or []:
                    first = first or time.perf_counter()
                    fn = call.get('function') or {}
                    name += fn.get('name') or ''
                    args += fn.get('arguments') or ''
                if choice.get('finish_reason') == 'tool_calls':
                    finish = time.perf_counter()
    if not finish or not first or name != 'report_color':
        raise SystemExit('No complete report_color call received')
    actual = json.loads(args)['color']
    print(json.dumps(dict(expected=expected, actual=actual, match=actual == expected,
                          first_tool_ms=round((first-start)*1000), tool_done_ms=round((finish-start)*1000),
                          usage=usage)), flush=True)
    return actual == expected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=int, choices=range(1, 21), default=1)
    parser.add_argument('--hd', action='store_true', help='1280x720 instead of 640x360')
    parser.add_argument('--voice', action='store_true', help='also round-trip a synthetic phrase through TTS and ASR')
    opts = parser.parse_args()
    key = os.getenv('DEEPSEEK_API_KEY')
    if not key:
        raise SystemExit('Set DEEPSEEK_API_KEY first')
    with requests.Session() as session:
        session.headers['Authorization'] = 'Bearer ' + key
        hits = sum(run(session, (1280, 720) if opts.hd else (640, 360)) for _ in range(opts.runs))
        print(f'Correct: {hits}/{opts.runs}')
        if opts.voice:
            tts = session.post(API + '/v1/tools/tts', json={'text': '请告诉我画面是什么颜色。', 'format': 'wav'}, timeout=30)
            tts.raise_for_status()
            asr = session.post(API + '/v1/tools/asr', files={'file': ('question.wav', tts.content, 'audio/wav')}, timeout=30)
            asr.raise_for_status()
            print('ASR:', asr.json()['text'])


if __name__ == '__main__':
    main()
