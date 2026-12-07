import argparse
from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import time
from zoneinfo import ZoneInfo

import numpy as np

from kaggle_large_test_session import array_sha, read, sha, write

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
PRIMARY = Path('runs/ce_large_ensemble_s7_20261125/add_large_s7')
KAGGLE = ['uvx', '--python', '3.11', '--from', 'kaggle==2.2.5', '--with', 'six', 'kaggle']


def prepare(args):
    result = read(PRIMARY / 'summary.json')
    if result['id'] != 'add_large_s7' or not result['passes'] or result['paired_vs_u50']['resamples'] != 10000:
        raise ValueError('The preregistered seed-7 primary comparison must pass first')
    prior = read('dist/kaggle_cm_l2_20261118/receipt.json')
    done = read('runs/kaggle_cm_l2_20261118_retrieved/session_summary.json')
    for key in ['overlay_sha256', 'source_fingerprint_sha256']:
        if prior[key] != done[key]:
            raise ValueError('Recovered run differs from the packaged source')
    base, extra = Path('prepared/ce_20261106_d100'), Path('prepared/ce_20261107_bert_extra100')
    query = np.load(base / 'test_query_rows.npy', allow_pickle=False)
    if not np.array_equal(query, np.load(extra / 'test_query_rows.npy', allow_pickle=False)):
        raise ValueError('Test query rows differ')
    union = np.concatenate([np.load(base / 'test_candidate_rows.npy', allow_pickle=False),
                            np.load(extra / 'test_candidate_rows.npy', allow_pickle=False)[:, :50]], axis=1)
    if union.shape != (19858, 150) or (np.diff(np.sort(union, axis=1), axis=1) <= 0).any():
        raise ValueError('Test candidate coverage differs')
    training = read('configs/kaggle_ce_q256_large_seed7.json')
    plan = {key: prior[key] for key in ['overlay_sha256', 'overlay_manifest_sha256', 'source_fingerprint_sha256', 'token_cache_identity']}
    plan.update({'name': 'large-seed7-test-20261125', 'checkpoint_sha256': done['checkpoints']['ce_lg_q256_seed7']['sha256'],
                 'layout': training['input'], 'parts': [[0, 80], [80, 150]], 'max_seconds': 41400, 'reserve_seconds': 1800,
                 'test_binding': {'queries': len(query), 'query_rows_sha256': array_sha(query), 'candidate_rows_sha256': array_sha(union)},
                 'selection_summary_sha256': sha(PRIMARY / 'summary.json'), 'selection_dev_ranks_sha256': sha(PRIMARY / 'dev_ranks.npz'),
                 'primary': {'hits': result['dev']['hits_at_10'], 'reference_hits': result['u50_hits_at_10'], 'paired': result['paired_vs_u50']},
                 'budget': {'measured_base_pairs_per_second': 52.3, 'measured_extra_pairs_per_second': 43.6,
                            'estimated_seconds_by_gpu': [round(len(query) * 80 / 52.3), round(len(query) * 20 / 52.3 + len(query) * 50 / 43.6)],
                            'scope': '8-10 hours estimated from seed-7 DEV throughput; verify initial test throughput. No retraining.'}})
    output = Path(args.dist)
    output.mkdir(parents=True, exist_ok=False)
    kernel = output / 'kernel'
    kernel.mkdir()
    template = Path('operations/kaggle_large_test_session.py').read_text()
    if template.count('\nSESSION = {}\n') != 1:
        raise ValueError('Session template marker differs')
    source = template.replace('\nSESSION = {}\n', '\nSESSION = json.loads(' + repr(json.dumps(plan)) + ')\n')
    compile(source, 'kaggle_large_test_session.py', 'exec')
    (kernel / 'kaggle_large_test_session.py').write_text(source)
    metadata = {'id': 'min536/reviewmatch-large-seed7-test-20261125', 'title': 'reviewmatch-large-seed7-test-20261125',
                'code_file': 'kaggle_large_test_session.py', 'language': 'python', 'kernel_type': 'script',
                'is_private': True, 'enable_gpu': True, 'enable_internet': True, 'enable_tpu': False,
                'dataset_sources': [prior['base_dataset'], prior['overlay_dataset']],
                'kernel_sources': ['min536/reviewmatch-cm-l2-20261118'], 'competition_sources': [], 'model_sources': []}
    write(kernel / 'kernel-metadata.json', metadata)
    write(output / 'plan.json', plan)
    write(output / 'receipt.json', {'kernel': metadata['id'], 'code_sha256': sha(kernel / metadata['code_file']),
                                  'plan_sha256': sha(output / 'plan.json'), 'test_pairs': int(union.size),
                                  'training_updates': 0, 'probe_pairs': 64, 'new_dataset_uploads': 0})
    print(json.dumps({'kernel': metadata['id'], 'test_pairs': int(union.size), 'parts': plan['parts'], 'budget': plan['budget']}, indent=2))


def finish(args):
    import u50_feature_eval as evaluation
    import u50_score_upgrade as base
    from ce_ensemble_check import triple
    from reviewmatch.ce_fusion import STACK_FEATURES, ordered_ranks, union_features
    from reviewmatch.lexical_rerank import predict
    from reviewmatch.predictions import validate_prediction_file, write_predictions
    from reviewmatch.preparation import digest_object

    started = time.time()
    dist, retrieved = Path(args.dist), Path(args.retrieved)
    plan = read(dist / 'plan.json')
    summary = read(retrieved / 'session_summary.json')
    if read(retrieved / 'plan.json') != plan or not summary['complete'] or summary['exit_codes'] != [0, 0] or summary['training_updates'] != 0:
        raise ValueError('Test session incomplete or bound to another plan')
    if sha(PRIMARY / 'summary.json') != plan['selection_summary_sha256'] or sha(PRIMARY / 'dev_ranks.npz') != plan['selection_dev_ranks_sha256']:
        raise ValueError('DEV selection artifacts changed')
    context = evaluation.load_u50('../project_release', 'runs/bm25_baseline_20261028', 'experiments/u50_feature_eval.json')
    evaluation.reproduce(context)
    for path, expected in read(PRIMARY / 'summary.json')['inputs']['feature_files_sha256'].items():
        if sha(path) != expected:
            raise ValueError('Selected large DEV features changed')
    large_dev, names = evaluation.read_features('runs/ce_large_ensemble_s7_20261125/add_large_s7.npz', context)
    dev_features = np.concatenate([context['features'], large_dev], axis=2)
    dev_scores, models = base.fit_folds(context['method'], dev_features, context['labels'], context['fold_of'], STACK_FEATURES + tuple(names))
    dev_ranks, _ = ordered_ranks(dev_scores, context['candidates'], context['gold'], 151)
    with np.load(PRIMARY / 'dev_ranks.npz', allow_pickle=False) as original:
        if not np.array_equal(dev_ranks, original['add_large_s7']):
            raise ValueError('Refitted models do not reproduce all selected DEV ranks')
    bound = base.bind_inputs(context['plan'], context['dataset'])
    signals = base.load_split(bound, 'test', context['dataset'].test)
    cand, ce, rr, dense, position = base.build_candidates(signals, context['plan']['screen'])
    token_queries = np.load(bound['base'] / 'test_query_rows.npy', allow_pickle=False)
    if array_sha(cand) != plan['test_binding']['candidate_rows_sha256'] or array_sha(token_queries) != plan['test_binding']['query_rows_sha256']:
        raise ValueError('New test scores do not use the U50 query/candidate order')
    pieces = []
    for gpu, (low, high) in enumerate(plan['parts']):
        folder = retrieved / 'scores' / f'g{gpu}'
        binding = read(folder / 'input_binding.json')
        manifest = read(folder / 'test' / 'manifest.json')
        if (binding['checkpoint_sha256'] != plan['checkpoint_sha256'] or binding['columns'] != [low, high]
                or binding['candidate_rows_sha256'] != array_sha(cand[:, low:high]) or binding['queries'] != len(cand)
                or binding['query_rows_sha256'] != array_sha(token_queries) or binding['training_updates'] != 0
                or binding['source_fingerprint_sha256'] != plan['source_fingerprint_sha256'] or binding['layout'] != plan['layout']
                or binding['token_cache_identity'] != plan['token_cache_identity'] or not manifest['complete']
                or manifest['binding']['precision'] != 'fp16' or manifest['binding']['device'] != 'cuda'
                or manifest['binding']['identity'] != digest_object({k: v for k, v in binding.items() if not k.startswith('probe_')}) + ':test'
                or manifest['binding']['queries'] != len(cand) or manifest['binding']['depth'] != high - low
                or sha(folder / 'test' / 'scores.npy') != manifest['scores_sha256']):
            raise ValueError('Test score provenance differs')
        values = np.load(folder / 'test' / 'scores.npy', allow_pickle=False)
        if values.shape != (len(cand), high - low) or not np.isfinite(values).all():
            raise ValueError('Test score coverage differs')
        pieces.append(values)
    large = np.concatenate(pieces, axis=1)
    features = np.concatenate([union_features(ce, rr, dense, position), np.stack(triple(large), axis=2).astype(np.float32)], axis=2)
    scores = np.mean([predict(model, features) for model in models], axis=0)
    order = np.argsort(-scores, axis=1, kind='stable')[:, :10]
    top = np.take_along_axis(cand, order, axis=1)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    item_ids = bound['item_ids']
    csv = output / 'test_predictions.csv'
    write_predictions(csv, signals['query_ids'], [[item_ids[i] for i in row] for row in top], item_ids)
    checked = validate_prediction_file(csv, signals['query_ids'], item_ids)
    for fold, model in enumerate(models):
        model.save_model(str(output / f'ranker_fold_{fold}.txt'))
    record = {'candidate': 'U50 + large seed7 score/rank/gap', 'dev_hits_at_10': int((dev_ranks <= 10).sum()),
              'all_dev_ranks_reproduced': True, 'test_rows': len(cand), 'test_candidates': cand.shape[1],
              'test_csv_sha256': sha(csv), 'validation': checked, 'plan_sha256': sha(dist / 'plan.json'),
              'source_checkpoint_sha256': plan['checkpoint_sha256'], 'scoring_session': summary,
              'best_iterations': [int(m.best_iteration) for m in models], 'elapsed_seconds': round(time.time() - started, 1),
              'scope': 'Reused DEV selection, same 5 fold models averaged for test. CSV prepared only; no Kaggle submission or LLM API call.'}
    write(output / 'summary.json', record)
    print(json.dumps(record, indent=2))


def recover(args):
    dist = Path(args.dist)
    kernel = read(dist / 'receipt.json')['kernel']
    raw, retrieved = Path(args.raw), Path(args.retrieved)
    raw.mkdir(parents=True, exist_ok=True)
    subprocess.run(KAGGLE + ['kernels', 'output', kernel, '--file-pattern', r'(^|/)large_seed7_test_results\.tar\.gz(\.sha256)?$',
                            '--page-size', '200', '-p', str(raw), '--quiet'], check=True)
    archive = raw / 'large_seed7_test_results.tar.gz'
    expected = (raw / (archive.name + '.sha256')).read_text().split()[0]
    if sha(archive) != expected:
        raise ValueError('Result archive SHA mismatch')
    if not retrieved.exists():
        with tarfile.open(archive) as tar:
            members = tar.getmembers()
            paths = [Path(m.name) for m in members]
            if len(set(paths)) != len(paths) or any(p.is_absolute() or '..' in p.parts or not (m.isfile() or m.isdir())
                                                    or p.parts[0] not in {'scores', 'logs', 'plan.json', 'session_summary.json'}
                                                    for p, m in zip(paths, members)):
                raise ValueError('Unsafe result archive members')
            retrieved.mkdir(parents=True)
            tar.extractall(retrieved, filter='data')
    write(dist / 'recovery.json', {'archive': str(archive), 'sha256': expected, 'bytes': archive.stat().st_size,
                                 'checked_at_kst': datetime.now(ZoneInfo('Asia/Seoul')).isoformat()})
    finish(args)


def watch(args):
    dist = Path(args.dist)
    kernel = read(dist / 'receipt.json')['kernel']
    deadline = time.time() + 36 * 3600
    failures = 0
    output_failures = 0
    while time.time() < deadline:
        try:
            result = subprocess.run(KAGGLE + ['kernels', 'status', kernel], capture_output=True, text=True, timeout=60)
            status = result.stdout.strip()
            if result.returncode:
                raise RuntimeError('Kaggle status request failed')
            failures = 0
            write(dist / 'watch_status.json', {'checked_at_kst': datetime.now(ZoneInfo('Asia/Seoul')).isoformat(), 'status': status})
            if 'COMPLETE' in status:
                try:
                    recover(args)
                except (subprocess.CalledProcessError, FileNotFoundError) as error:
                    output_failures += 1
                    write(dist / 'watch_status.json', {'status': 'output_recovery_pending', 'attempts': output_failures,
                                                      'error': type(error).__name__})
                    if output_failures >= 3:
                        raise
                except Exception as error:
                    write(dist / 'watch_status.json', {'status': 'recovery_or_validation_failed', 'error': type(error).__name__})
                    raise
                else:
                    write(dist / 'watch_status.json', {'status': 'recovered_and_csv_ready', 'output': args.output})
                    return
            if 'ERROR' in status or 'CANCEL' in status:
                raise SystemExit('Kaggle run failed; do not retry or launch another GPU session automatically')
        except (subprocess.TimeoutExpired, RuntimeError) as error:
            failures += 1
            write(dist / 'watch_status.json', {'status': 'status_request_failed', 'attempts': failures, 'error': str(error)})
            if failures >= 12:
                raise
        time.sleep(300)
    raise SystemExit('Watcher deadline reached; no automatic GPU restart')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=['prepare', 'finish', 'recover', 'watch'])
    parser.add_argument('--dist', default='dist/kaggle_large_seed7_test_20261125')
    parser.add_argument('--raw', default='runs/kaggle_large_seed7_test_20261125_raw')
    parser.add_argument('--retrieved', default='runs/kaggle_large_seed7_test_20261125_retrieved')
    parser.add_argument('--output', default='runs/u50_large_seed7_test_20261125')
    args = parser.parse_args()
    if Path.cwd().resolve() != ROOT:
        parser.error('Run from the final_project root')
    {'prepare': prepare, 'finish': finish, 'recover': recover, 'watch': watch}[args.command](args)
