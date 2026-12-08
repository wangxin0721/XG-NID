"""Paired H2 one-step screen. The default action is the complete preflight."""
import argparse
import json
import platform
import subprocess
from pathlib import Path

import torch
import torch_geometric
from filelock import FileLock

import conditional_complement_training as training
import h2_window_joint_inputs as inp
from h2_window_joint_checks import preflight
from xgnid.h2_window_joint import WindowCorrection

screen, raw, require = inp.screen, inp.raw, inp.require
CODE = Path(__file__).resolve().parents[1]
NAME = 'h2_window_joint_v1'
ARMS = ('A1', 'A2')
NAMES = ('A0', *ARMS)
PAIRS = (('A2', 'A1'), ('A2', 'A0'), ('A1', 'A0'))
FOCUS = ('Benign', 'Spoofing', 'WebBased', 'Recon', 'BruteForce')
SETTINGS = {'seed': 42, 'sampling_seed': 42, 'batch_size': 512, 'eval_batch_size': 512,
            'epochs': 30, 'learning_rate': 1e-4, 'adam_betas': [0.9, 0.999], 'adam_eps': 1e-8,
            'weight_decay': 0., 'training_samples': 107621, 'validation_samples': 13446,
            'updates_per_arm': 6330, 'selection': 'full_validation_macro_f1_earliest_tie_including_epoch_zero'}


@torch.no_grad()
def evaluate(heads, cache, device, zero=False, keep_scores=False):
    rows = []
    for head in heads.values():
        head.eval()
    for start in range(0, len(cache.ids), 512):
        stop = min(start+512, len(cache.ids))
        x, labels = cache.batch(range(start, stop), device)
        scores = {'A0': x[0], **{n: m(*x) for n, m in heads.items()}}
        empty = x[-1] == 0
        for name, s in scores.items():
            require(bool(s.isfinite().all()) and torch.equal(s[empty], x[0][empty])
                    and (not zero or torch.equal(s, x[0])), 'Invalid score, fallback, or zero start: '+name)
        pred = {n: s.argmax(1).tolist() for n, s in scores.items()}
        lp = {n: s.log_softmax(1).gather(1, labels[:, None]).flatten().tolist() for n, s in scores.items()}
        originals = {n: s.tolist() for n, s in scores.items()} if keep_scores else {}
        for i, y in enumerate(labels.tolist()):
            row = {'sample_id': cache.ids[start+i], 'label': y, 'valid_windows': int(cache.lengths[start+i]),
                   'predictions': {n: v[i] for n, v in pred.items()}, 'true_log_probability': {n: v[i] for n, v in lp.items()}}
            if keep_scores:
                row['scores'] = {n: v[i] for n, v in originals.items()}
            rows.append(row)
    return rows


def results(rows, output, best):
    metrics = {n: screen.measurement(rows, n) for n in NAMES}
    groups = {'zero': [r for r in rows if r['valid_windows'] == 0],
              'one': [r for r in rows if r['valid_windows'] == 1],
              'multiple': [r for r in rows if r['valid_windows'] > 1]}
    stats = {}
    for a, b in PAIRS:
        name = a+'-'+b
        summary, changes = screen.compare(rows, a, b)
        stats[name] = {**summary, 'macro_f1_pp': 100*(metrics[a]['macro_f1']-metrics[b]['macro_f1']),
                       'by_window_count': {k: screen.compare(v, a, b)[0] for k, v in groups.items()}}
        raw.save_predictions(output/(name+'.changes.jsonl.gz'), changes)
    focus = {label: {n: metrics[n]['per_class'][label]['f1-score'] for n in NAMES} for label in FOCUS}
    directions = {}
    for a, b in (('Benign', 'Spoofing'), ('Spoofing', 'Benign'), ('WebBased', 'Recon'), ('Recon', 'WebBased')):
        i, j = (screen.metrics.LABELS.index(c) for c in (a, b))
        directions[a+' → '+b] = {n: metrics[n]['confusion_matrix'][i][j] for n in NAMES}
    passed = (stats['A2-A1']['macro_f1_pp'] >= .05 and stats['A2-A0']['macro_f1_pp'] > 0
              and all(100*(v['A2']-v['A0']) >= -.20 for v in focus.values()))
    summary = {'selected_epochs': best, 'selection': SETTINGS['selection'], 'validation': metrics,
               'paired': stats, 'focus_f1': focus, 'directional_errors': directions,
               'stratified_metrics': {k: {n: screen.metrics.metrics(v, n) for n in NAMES} for k, v in groups.items()},
               'recommend_replication_only': passed}
    lines = ['# H2 局部转移配对筛选', '', '仅推荐复核。' if passed else '未达到预注册条件，筛选收束。',
             '', '|组|最早最佳轮|全验证 Macro-F1 %|', '|---|---:|---:|']
    for n in NAMES:
        lines.append(f"|{n}|{best[n]}|{100*metrics[n]['macro_f1']:.9f}|")
    lines.extend(['', '|对照|差值（百分点）|修复|退步|错转错|', '|---|---:|---:|---:|---:|'])
    for n, v in stats.items():
        lines.append(f"|{n}|{v['macro_f1_pp']:+.6f}|{v['repair']}|{v['regression']}|{v['wrong_to_wrong']}|")
    lines.extend(['', '|重点类 F1 %|A0|A1|A2|', '|---|---:|---:|---:|'])
    for label, values in focus.items():
        lines.append('|'+label+'|'+'|'.join(f'{100*values[n]:.6f}' for n in NAMES)+'|')
    lines.extend(['', '|错分方向|A0|A1|A2|', '|---|---:|---:|---:|'])
    for direction, values in directions.items():
        lines.append('|'+direction+'|'+'|'.join(str(values[n]) for n in NAMES)+'|')
    lines.extend(['', '|窗数分层|样本|对照|修复|退步|', '|---|---:|---|---:|---:|'])
    for n, v in stats.items():
        for group, g in v['by_window_count'].items():
            lines.append(f"|{group}|{g['samples']}|{n}|{g['repair']}|{g['regression']}|")
    (output/'report.md').write_text('\n'.join(lines)+'\n', encoding='utf8')
    raw.write(output/'summary.json', summary)


def fit(output, heads, data, train, val, device, binding):
    def observe(models, epoch):
        rows = evaluate(models, val, device, zero=epoch == 0)
        folder = output/'epochs'
        folder.mkdir(exist_ok=True)
        raw.save_predictions(folder/f'{epoch:02d}.jsonl.gz', rows)
        return ({n: [r['predictions'][n] for r in rows] for n in ARMS},
                {n: screen.measurement(rows, n) for n in NAMES})

    state = training.fit(heads, train, SETTINGS, binding, device, output,
                         screen.loss_fn, optimizer_fn=screen.optimizer, evaluate_epoch=observe)
    history = state['history']
    require(state['updates'] == 6330 and [r['epoch'] for r in history] == list(range(31)), 'Incomplete screen')
    sampler = training.transaction.PairedSampler(len(train.ids), 512, 42)
    for row in history[1:]:
        sampler.start(row['epoch'])
        require(row['samples_per_arm'] == len(train.ids) and row['updates_per_arm'] == 211
                and row['order_sha256'] == sampler.order_sha256, 'Sampler receipt differs')
        sampler.cursor = sampler.size
    best = {'A0': 0}
    for n, head in heads.items():
        ck = torch.load(output/n/'best.pt', map_location=device, weights_only=True)
        best[n] = max(history, key=lambda r: r['validation'][n]['macro_f1'])['epoch']
        require(ck['binding'] == binding and ck['epoch'] == best[n], 'Selected checkpoint differs')
        head.load_state_dict(ck['state'])
    rows = evaluate(heads, val, device, keep_scores=True)
    require(all([r['predictions'][n] for r in rows] == state['best'][n]['predictions'] for n in ARMS),
            'Best checkpoint replay differs')
    raw.save_predictions(output/'selected_validation.jsonl.gz', rows)
    raw.write(output/'history.json', history)
    results(rows, output, best)
    raw.write(output/'final_verification.json', {'passed': True, 'best_replayed': best, 'updates_per_arm': 6330,
                                                'freeze_and_access': data.audit()})
    raw.write(output/'status.json', {'status': 'completed', 'test_access': False})
    inp.preflight.archive.seal(output)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--repo', type=Path, required=True, help='Original repository with immutable inputs and caches')
    cli.add_argument('--screen', action='store_true', help='Run the registered pair after all preflight checks')
    cli.add_argument('--data-root', type=Path, help='Use existing guarded raw extraction if the 1B cache is absent')
    args = cli.parse_args()
    repo = args.repo.resolve()
    output = CODE/'outputs'/NAME
    output.mkdir(parents=True, exist_ok=True)
    with FileLock(str(output.parent/(NAME+'.lock')), timeout=0):
        if (output/'artifact_manifest.json').is_file():
            inp.preflight.archive.verify_sealed(output)
            print('Verified completed archive:', output)
            return
        torch.set_num_threads(1)
        raw.seed_all(42)
        device = torch.device('cpu')
        data = inp.Inputs(repo, args.data_root, output)
        val, train = data.load('val'), data.load('train')
        heads = {n: WindowCorrection(n).to(device) for n in ARMS}
        binding = {'revision': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=CODE, text=True).strip(),
                   'source': data.sources, 'frozen_state': data.before, 'settings': SETTINGS,
                   'computer': platform.node(), 'python': platform.python_version(), 'torch': str(torch.__version__),
                   'pyg': torch_geometric.__version__, 'device': str(device)}
        inp.sources.immutable(output/'protocol_lock.json', binding)
        receipt = preflight(heads, data, train, val, SETTINGS, evaluate, device)
        receipt['independent_window_replay'] = data.verify_archived_windows(train)
        raw.write(output/'preflight.json', {**receipt, 'binding': binding})
        print('Full preflight passed:', output/'preflight.json', flush=True)
        if args.screen:
            fit(output, heads, data, train, val, device, binding)


if __name__ == '__main__':
    main()

