import argparse
import hashlib
import json
from pathlib import Path

import torch
from transformers import AutoModel


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('base', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--restore', action='store_true')
    args = parser.parse_args()
    if args.restore:
        compact = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
        for name, expected in compact['base_files'].items():
            if Path(name).name != name or digest(args.base / name) != expected:
                raise ValueError('Base file mismatch: ' + name)
        model = AutoModel.from_pretrained(args.base, local_files_only=True,
                                         trust_remote_code=False, add_pooling_layer=False).state_dict()
        for key, value in compact['model_delta'].items():
            if key not in model or model[key].shape != value.shape or model[key].dtype != value.dtype:
                raise ValueError('Invalid replacement tensor: ' + key)
            model[key] = value
        args.output.mkdir(parents=True, exist_ok=False)
        restored = dict(compact.get('training', {}), model=model)
        target = args.output / 'restored.pt'
        torch.save(restored, target)
        (args.output / 'current.json').write_text(json.dumps(
            {'file': target.name, 'sha256': digest(target), 'step': compact['step']}, indent=2) + '\n')
        print(json.dumps({'restored': str(target), 'contains_training_state': 'training' in compact}))
        return
    pointer = json.loads((args.checkpoint / 'current.json').read_text())
    source = args.checkpoint / pointer['file']
    if source.parent != args.checkpoint or digest(source) != pointer['sha256']:
        raise ValueError('Checkpoint path or checksum mismatch')
    base_files = {p.name: digest(p) for p in args.base.iterdir() if p.is_file()}
    state = torch.load(source, map_location='cpu', weights_only=False)
    base = AutoModel.from_pretrained(args.base, local_files_only=True,
                                     trust_remote_code=False, add_pooling_layer=False).state_dict()
    if set(base) != set(state['model']):
        raise ValueError('Base model keys differ')
    delta = {}
    for key, value in state['model'].items():
        if value.shape != base[key].shape or value.dtype != base[key].dtype:
            raise ValueError('Base tensor structure differs: ' + key)
        if not torch.equal(value, base[key]):
            delta[key] = value
    args.output.mkdir(parents=True, exist_ok=False)
    metadata = {'format': 'reviewmatch-base-replacement-v1', 'base_files': base_files,
                'source_sha256': pointer['sha256'], 'step': state['step']}
    weights = args.output / 'weights_delta.pt'
    resume = args.output / 'resume_delta.pt'
    torch.save(dict(metadata, model_delta=delta), weights)
    torch.save(dict(metadata, model_delta=delta,
                    training={k: v for k, v in state.items() if k != 'model'}), resume)
    for path in (weights, resume):
        compact = torch.load(path, map_location='cpu', weights_only=False)
        if compact['base_files'] != base_files:
            raise ValueError('Base binding mismatch')
        restored = dict(base)
        restored.update(compact['model_delta'])
        if any(not torch.equal(restored[k], v) for k, v in state['model'].items()):
            raise ValueError('Reconstructed model mismatch')
    result = dict(metadata, source_bytes=source.stat().st_size,
                  model_tensors=len(base), changed_tensors=len(delta),
                  reconstructed_model_exact=True,
                  artifacts={p.name: {'bytes': p.stat().st_size, 'sha256': digest(p)}
                             for p in (weights, resume)},
                  restore='Verify every base_files SHA256; load original base state; update with model_delta. For resume, insert restored model into training. Use original run source and binding.')
    (args.output / 'manifest.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: v for k, v in result.items() if k != 'base_files'}, indent=2))


if __name__ == '__main__':
    main()
