import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import time

SESSION = {}


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(data, indent=2, sort_keys=True) + '\n')
    temp.replace(path)


def array_sha(array):
    import numpy as np
    return hashlib.sha256(np.ascontiguousarray(array, dtype=np.int64).tobytes()).hexdigest()


def candidates(overlay, split):
    import numpy as np
    base, extra = overlay / 'ce_inputs_base', overlay / 'ce_inputs_extra'
    query = np.load(base / f'{split}_query_rows.npy', allow_pickle=False)
    if not np.array_equal(query, np.load(extra / f'{split}_query_rows.npy', allow_pickle=False)):
        raise ValueError('Candidate query orders differ')
    result = np.concatenate([np.load(base / f'{split}_candidate_rows.npy', allow_pickle=False),
                             np.load(extra / f'{split}_candidate_rows.npy', allow_pickle=False)[:, :50]], axis=1)
    if result.shape[1] != 150 or (np.diff(np.sort(result, axis=1), axis=1) <= 0).any():
        raise ValueError('Union must contain 150 distinct candidates per query')
    return query, result


def worker(args):
    import numpy as np
    import torch
    from transformers import AutoModel, AutoTokenizer
    from reviewmatch.artifacts import seed_everything, source_fingerprint
    from reviewmatch.cross_encoder import CrossEncoder, score_candidates
    from reviewmatch.neural import precision_name
    from reviewmatch.preparation import digest_object

    overlay, base, prior = Path(args.overlay), Path(args.base), Path(args.prior)
    if source_fingerprint()['sha256'] != SESSION['source_fingerprint_sha256']:
        raise ValueError('Scoring source differs from the completed seed-7 run')
    if not torch.cuda.is_available() or precision_name(torch.device('cuda')) != 'fp16':
        raise RuntimeError('This plan requires the same T4 fp16 scoring precision')
    seed_everything(7)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device('cuda')
    low, high = SESSION['parts'][args.worker]
    output = Path(args.work) / 'scores' / f'g{args.worker}'
    query, union = candidates(overlay, 'test')
    expected = SESSION['test_binding']
    if len(query) != expected['queries'] or array_sha(query) != expected['query_rows_sha256'] or array_sha(union) != expected['candidate_rows_sha256']:
        raise ValueError('Test rows differ from the locally verified U50 candidates')
    model_dir = overlay / 'model'
    sep = AutoTokenizer.from_pretrained(model_dir, local_files_only=True).sep_token_id
    encoder = AutoModel.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False,
                                       add_pooling_layer=True, attn_implementation='sdpa')
    model = CrossEncoder(encoder, 0.1)
    state = torch.load(args.checkpoint, map_location='cpu', weights_only=False, mmap=True)
    if state['step'] != 2000:
        raise ValueError('Checkpoint step differs')
    model.load_state_dict(state['model'])
    del state
    gc.collect()
    model.to(device)
    tokens = {key: np.load(base / 'tokens' / 'balanced256' / name, mmap_mode='r', allow_pickle=False)
              for key, name in [('query', 'queries.npy'), ('query_lengths', 'queries_lengths.npy'),
                                ('product', 'catalog.npy'), ('product_lengths', 'catalog_lengths.npy')]}
    layout = SESSION['layout']
    dev_query, dev_union = candidates(overlay, 'dev')
    selected = np.linspace(low, high - 1, 8, dtype=int)
    original = []
    for tag in ['base', 'extra']:
        folder = prior / 'runs' / f'kaggle_cm_l2_20261118_l7_{tag}' / 'results' / f'ce_l7_{tag}' / 'dev'
        if sha(folder / 'scores.npy') != read(folder / 'manifest.json')['scores_sha256']:
            raise ValueError('Reference DEV cache changed')
        original.append(np.load(folder / 'scores.npy', allow_pickle=False))
    expected_probe = np.concatenate([original[0], original[1][:, :50]], axis=1)[:4, selected]
    probe, _ = score_candidates(model, tokens, dev_query[:4], dev_union[:4, selected], layout, sep,
                                output / 'probe', f"{SESSION['checkpoint_sha256']}:probe:{args.worker}", device, 32, 4)
    probe_error = float(np.abs(probe - expected_probe).max())
    if not np.allclose(probe, expected_probe, atol=0.02, rtol=0.002):
        raise ValueError(f'DEV probe differs from cached scores: max absolute error {probe_error}')
    binding = {'checkpoint_sha256': SESSION['checkpoint_sha256'], 'token_cache_identity': SESSION['token_cache_identity'],
               'source_fingerprint_sha256': SESSION['source_fingerprint_sha256'], 'layout': layout,
               'columns': [low, high], 'query_rows_sha256': array_sha(query),
               'candidate_rows_sha256': array_sha(union[:, low:high]), 'full_candidate_rows_sha256': array_sha(union),
               'queries': len(query), 'probe_pairs': int(probe.size), 'probe_max_abs_error': probe_error,
               'training_updates': 0, 'device': torch.cuda.get_device_name()}
    write(output / 'input_binding.json', binding)
    identity = digest_object({k: v for k, v in binding.items() if not k.startswith('probe_')})

    def progress(done, total, rate):
        status = {'stage': 'score_test', 'queries_done': done, 'queries_total': total, 'pairs_per_second': rate,
                  'eta_seconds': (total - done) * (high - low) / rate if rate else None}
        write(output / 'status.json', status)
        print(json.dumps(status), flush=True)

    _, manifest = score_candidates(model, tokens, query, union[:, low:high], layout, sep, output / 'test',
                                    identity + ':test', device, 512, 256, args.stop_at, progress)
    write(output / 'status.json', {'stage': 'complete', 'pairs': manifest['pairs'], 'seconds': manifest['seconds']})


def resolve_overlay(input_root, scratch):
    manifest_file = next((p for p in input_root.rglob('ce_masking_overlay/OVERLAY.json')
                          if sha(p) == SESSION['overlay_manifest_sha256']), None)
    if manifest_file is None:
        archives = [p for p in input_root.rglob('reviewmatch_ce_masking_overlay.tar') if sha(p) == SESSION['overlay_sha256']]
        if len(archives) != 1:
            raise ValueError('Expected the verified seed-7 overlay directory or archive')
        with tarfile.open(archives[0]) as archive:
            members = archive.getmembers()
            paths = [Path(m.name) for m in members]
            if len(set(paths)) != len(paths) or any(p.is_absolute() or not p.parts or '..' in p.parts or p.parts[0] != 'ce_masking_overlay'
                    or not (m.isfile() or m.isdir()) for p, m in zip(paths, members)):
                raise ValueError('Unexpected overlay paths')
            archive.extractall(scratch, filter='data')
        manifest_file = scratch / 'ce_masking_overlay' / 'OVERLAY.json'
    if sha(manifest_file) != SESSION['overlay_manifest_sha256']:
        raise ValueError('Overlay manifest changed')
    overlay = manifest_file.parent
    files = read(manifest_file)['files']
    present = {p.relative_to(overlay).as_posix() for p in overlay.rglob('*') if p.is_file() and p != manifest_file}
    if present != set(files) or any(sha(overlay / name) != digest for name, digest in files.items()):
        raise ValueError('Overlay file changed')
    return overlay


def main(args):
    started = time.time()
    work, input_root = Path(args.work), Path(args.input_root)
    work.mkdir(parents=True, exist_ok=True)
    logs = work / 'logs'
    logs.mkdir(exist_ok=True)
    scratch = Path(args.scratch)
    scratch.mkdir(parents=True, exist_ok=True)
    overlay = resolve_overlay(input_root, scratch)
    bases = [p.parent for p in input_root.rglob('bundle/BUNDLE.json')
             if read(p.parent / 'tokens' / 'manifest.json')['cache_identity'] == SESSION['token_cache_identity']]
    priors = [p.parent for p in input_root.rglob('session_summary.json')
              if read(p).get('session') == 'l2-20261118' and read(p).get('checkpoints', {}).get('ce_lg_q256_seed7', {}).get('sha256') == SESSION['checkpoint_sha256']]
    if len(bases) != 1 or len(priors) != 1:
        raise ValueError('Expected the original token bundle and completed seed-7 output')
    base, prior = bases[0], priors[0]
    checkpoints = list(prior.glob('runs/kaggle_cm_l2_20261118_l7_train/results/ce_lg_q256_seed7/checkpoint/state_00002000_*.pt'))
    if len(checkpoints) != 1 or sha(checkpoints[0]) != SESSION['checkpoint_sha256']:
        raise ValueError('Final checkpoint missing or changed')
    dependencies = scratch / 'pydeps'
    install = subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-deps', '--target', str(dependencies),
                              '--disable-pip-version-check', '--quiet', 'transformers==4.51.3', 'tokenizers==0.21.4',
                              'huggingface-hub==0.36.2', 'safetensors==0.8.0'], capture_output=True, text=True)
    (logs / 'pip_install.log').write_text(install.stdout + install.stderr)
    install.check_returncode()
    project = overlay / 'final_project'
    env = {**os.environ, 'PYTHONPATH': f'{dependencies}:{project / "src"}', 'HF_HUB_OFFLINE': '1',
           'TRANSFORMERS_OFFLINE': '1', 'HF_HUB_DISABLE_IMPLICIT_TOKEN': '1', 'PYTHONHASHSEED': '7',
           'CUBLAS_WORKSPACE_CONFIG': ':4096:8', 'TOKENIZERS_PARALLELISM': 'false', 'OMP_NUM_THREADS': '2'}
    check = 'from reviewmatch.token_cache import verify_tokens,validate_model; from reviewmatch.aws_queue import preparation_binding; import sys; verify_tokens(sys.argv[1]); validate_model(sys.argv[2]); preparation_binding(sys.argv[3]); preparation_binding(sys.argv[4]); print("Verified token, model and prepared input hashes")'
    subprocess.run([sys.executable, '-c', check, str(base / 'tokens'), str(overlay / 'model'),
                    str(overlay / 'ce_inputs_base'), str(overlay / 'ce_inputs_extra')], env=env, cwd=project, check=True)
    write(work / 'plan.json', SESSION)
    running = []
    stop_at = started + SESSION['max_seconds'] - SESSION['reserve_seconds']
    try:
        for gpu in range(2):
            stream = (logs / f'g{gpu}.log').open('w')
            command = [sys.executable, str(Path(__file__).resolve()), '--worker', str(gpu), '--overlay', str(overlay),
                       '--base', str(base), '--prior', str(prior), '--checkpoint', str(checkpoints[0]), '--work', str(work), '--stop-at', str(stop_at)]
            process = subprocess.Popen(command, env={**env, 'CUDA_VISIBLE_DEVICES': str(gpu)}, cwd=project, stdout=stream, stderr=subprocess.STDOUT)
            running.append((process, stream))
        while any(p.poll() is None for p, _ in running):
            for gpu, (process, _) in enumerate(running):
                state = work / 'scores' / f'g{gpu}' / 'status.json'
                print(json.dumps({'gpu': gpu, 'status': read(state) if state.exists() else 'loading', 'exit': process.poll()}), flush=True)
            active = next((p for p, _ in running if p.poll() is None), None)
            if active:
                try:
                    active.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    pass
            if any(p.poll() not in (None, 0) for p, _ in running):
                for p, _ in running:
                    if p.poll() is None:
                        p.terminate()
                break
    finally:
        codes = [p.wait() for p, _ in running]
        for _, stream in running:
            stream.close()
        summary = {'complete': len(codes) == 2 and codes == [0, 0], 'exit_codes': codes,
                   'seconds': round(time.time() - started, 1), 'checkpoint_sha256': SESSION['checkpoint_sha256'],
                   'training_updates': 0, 'planned_test_pairs': 19858 * 150, 'probe_pairs': 64}
        write(work / 'session_summary.json', summary)
        output = work / 'large_seed7_test_results.tar.gz'
        with tarfile.open(output, 'w:gz') as archive:
            for name in ['scores', 'logs', 'plan.json', 'session_summary.json']:
                if (work / name).exists():
                    archive.add(work / name, arcname=name)
        (work / (output.name + '.sha256')).write_text(f'{sha(output)}  {output.name}\n')
        print(json.dumps(summary), flush=True)
    if not summary['complete']:
        raise SystemExit(1)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--worker', type=int, choices=[0, 1])
    parser.add_argument('--work', default='/kaggle/working')
    parser.add_argument('--input-root', default='/kaggle/input')
    parser.add_argument('--scratch', default='/tmp/large_seed7_test')
    for key in ['overlay', 'base', 'prior', 'checkpoint']:
        parser.add_argument('--' + key)
    parser.add_argument('--stop-at', type=float)
    args = parser.parse_args()
    (main if args.worker is None else worker)(args)
