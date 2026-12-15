"""Prepare local Unsloth Qwen4 weights and a serve.server config; never launch or fetch."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
TOOLS = ROOT / 'terminal' / 'tools'
DEFAULT = ROOT / 'models' / 'Qwen4-35B-A3B'


def run(tool, *args):
    # Separate processes release all GGUF memmaps before Windows renames the output.
    subprocess.run([sys.executable, '-X', 'utf8', str(TOOLS / tool), *map(str, args)],
                   cwd=TOOLS, env={**os.environ, 'PYTHONUTF8': '1'}, check=True)


def save(path, obj):
    tmp = path.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    tmp.replace(path)


def stamp(paths):
    result = {}
    for p in paths:
        st = p.stat()
        if not p.is_file() or not st.st_size:
            raise ValueError(f'Empty or invalid file: {p}')
        result[str(p)] = [st.st_size, st.st_mtime_ns]
    return result


def cached(marker, inputs, outputs):
    try:
        return json.loads(marker.read_text(encoding='utf-8')) == [stamp(inputs), stamp(outputs)]
    except (OSError, ValueError):
        return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-dir', type=Path, default=DEFAULT)
    parser.add_argument('--out', type=Path, help='default: MODEL_DIR/duplex')
    parser.add_argument('--build-dir', type=Path, default=ROOT / 'build-duplex')
    parser.add_argument('--reserve-mib', type=int, default=3072, help='GPU headroom for desktop and vision')
    parser.add_argument('--force', action='store_true', help='recreate prepared files even if unchanged')
    a = parser.parse_args()
    if a.reserve_mib <= 0:
        parser.error('--reserve-mib must be positive')
    model = a.model_dir.resolve()
    out = (a.out or model / 'duplex').resolve()
    build = a.build_dir.resolve()
    exe = build / 'bin/strata.exe'
    reader = build / 'vision/bin/strata-vision.exe'
    first, ple = [model / 'UD-IQ4_XS' / f'Qwen4-35B-A3B-UD-IQ4_XS-{i:05d}-of-00002.gguf' for i in (1, 2)]
    mmproj = model / 'mmproj-F16.gguf'
    hf = model / 'tokenizer.json'
    # The MTP sidecar is deliberately neither opened nor required.
    for p in (first, ple, mmproj, hf):
        if Path(str(p) + '.aria2').exists():
            raise ValueError(f'Download incomplete: {p}')
        stamp([p])
        if p.suffix == '.gguf':
            with p.open('rb') as f:
                if f.read(4) != b'GGUF':
                    raise ValueError(f'Not GGUF: {p}')
    # The CUDA build can run concurrently with the model conversion.
    out.mkdir(parents=True, exist_ok=True)
    trunk = out / 'trunk40.gguf'
    pack = out / 'pack-UD-IQ4_XS'
    profile = out / 'expert-profile.bin'
    tok = pack / 'tokenizer'
    split_inputs = [first, TOOLS / 'qwen4_split_gguf.py', TOOLS / 'strata_gguf.py']
    marker = out / 'trunk-source.json'
    if a.force or not cached(marker, split_inputs, [trunk]):
        with tempfile.TemporaryDirectory(dir=out) as work:
            tmp = Path(work) / trunk.name
            run('qwen4_split_gguf.py', '--gguf', first, '--out', tmp)
            stamp([tmp])
            tmp.replace(trunk)
        save(marker, [stamp(split_inputs), stamp([trunk])])
    else:
        print('Reusing', trunk)

    inputs = [trunk, TOOLS / 'iq_pack.py', TOOLS / 'strata_tokenizer.py']
    products = [pack / f for f in ('index.txt', 'dense.bin', 'native_experts.txt')]
    products += [tok / f for f in ('vocab.json', 'token_type.json', 'merges.txt', 'tokenizer.json')]
    marker = out / 'pack-source.json'
    if a.force or not cached(marker, inputs, products):
        with tempfile.TemporaryDirectory(dir=out) as work:
            staged = Path(work) / 'pack'
            run('iq_pack.py', '--gguf', trunk, '--out', staged, '--compat-bf16')
            stamp([staged / f.relative_to(pack) for f in products])
            if pack.exists():
                pack.replace(Path(work) / 'old-pack')
            staged.replace(pack)
        save(marker, [stamp(inputs), stamp(products)])
    else:
        print('Reusing', pack)

    # serve.server expects a directory of extracted files, not an HF JSON path.
    # Check the supplied BPE vocabulary against the native tokenizer including added IDs.
    supplied = json.loads(hf.read_text(encoding='utf-8-sig'))
    vocab = supplied.get('model', {}).get('vocab')
    if not isinstance(vocab, dict) or not vocab:
        raise ValueError(f'Expected a Hugging Face BPE tokenizer: {hf}')
    vocab.update({x['content']: x['id'] for x in supplied.get('added_tokens', [])})
    native = json.loads((tok / 'vocab.json').read_text(encoding='utf-8'))
    if any(native.get(word) != idx for word, idx in vocab.items()):
        raise ValueError(f'Tokenizer IDs disagree with GGUF: {hf}')
    if a.force or not profile.is_file() or profile.stat().st_size != 24 + 8 * 40 * 256:
        tmp = profile.with_suffix('.bin.tmp')
        run('qwen4_neutral_profile.py', tmp)
        tmp.replace(profile)

    # generate.cpp rejects native IQ packs with --spec < 2. Use the minimum
    # native window, no MTP/DFlash2 and no extended prompt-lookup windows.
    args = ['--pack', str(pack), '--native', str(trunk), '--native-dense-gguf', str(trunk),
            '--ple-gguf', str(ple), '--expert-profile', str(profile), '--expert-cache', 'auto',
            '--prefill', '4096', '--max-context', '32768', '--kv', 'fp16', '--spec', '2',
            '--lookup-max-t', '0', '--suffix-draft', '0', '--vram-reserve-mib', str(a.reserve_mib), '--vision']
    config = {'exe': str(exe), 'cwd': str(out), 'tokenizer': str(tok), 'backend': 'cuda',
              'arch': 'qwen4exp_q4_lite', 'model_name': 'qwen4-35b-a3b-ud-iq4_xs',
              'parallel': 1, 'drafting': 'off', 'mtp': False, 'args': args,
              'vision': {'exe': str(reader), 'model': str(trunk), 'mmproj': str(mmproj),
                         'gpu': True, 'elastic': False, 'max_tokens': 1024}}
    save(out / 'profile.json', config)
    print('Prepared:', out / 'profile.json')


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        sys.exit(f'prepare-duplex: {exc}')
