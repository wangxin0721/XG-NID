"""E5. Derive metrics strictly from the saved validation rows."""
import numpy as np

from dpti_replay import LABELS, check, metrics, compare

ARMS = ('E0', 'E1', 'E2', 'E3', 'E4', 'E4off')
PAIRS = [('E0','E1'), ('E0','E2'), ('E0','E3'), ('E2','E4'),
         ('E1','E4off'), ('E3','E4'), ('E3','E4off')]


def contrast(z, a, b):
    return (z['E0'] - z[a]) - (z['E3'] - z[b])


def describe(x):
    return dict(mean=float(x.mean()), mean_abs=float(np.abs(x).mean()),
                median=float(np.median(x)), p95_abs=float(np.quantile(np.abs(x), .95)))


def group(rows):
    if not rows:
        return dict(n=0)
    y = np.array([r['label'] for r in rows])
    z = {a: np.asarray([r['logp'][a] for r in rows], dtype=np.float64) for a in ARMS}
    correct = {a: (s.argmax(1) == y).astype(int) for a, s in z.items()}
    idx = np.arange(len(y))
    wrong = z['E0'].copy()
    wrong[idx, y] = -np.inf
    rival = wrong.argmax(1)
    pairs = {}
    for a, b in PAIRS:
        counts = compare(rows, a, b)
        counts.pop('same_swap')
        counts['net'] = counts['repairs'] - counts['regressions']
        counts['mean_margin_delta'] = float(((z[a][idx,y]-z[a][idx,rival])
                                             - (z[b][idx,y]-z[b][idx,rival])).mean())
        pairs[a+'-'+b] = counts
    joint = {}
    for name, a, b in [('misaligned','E2','E4'), ('disabled','E1','E4off')]:
        diff = contrast(z, a, b)
        delta = contrast(correct, a, b)
        joint[name] = dict(true_vs_fixed_rival=describe(diff[idx, y] - diff[idx, rival]),
                           web_minus_recon=describe(diff[:,1] - diff[:,3]),
                           net_correct_contrast=int(delta.sum()),
                           nonzero_correct_contrast=int(np.count_nonzero(delta)),
                           correct_contrast_histogram={str(i):int((delta == i).sum()) for i in range(-2,3)})
    signals = {k: describe(np.array([r[k] for r in rows])) for k in
               ['attention_l1','uniform_l1','query_shift_l2','packet_shift_l2','transition_shift_l2']}
    return dict(n=len(rows), ordered_errors=int((1-correct['E0']).sum()),
                identical_flow_vectors=sum(r['same_flow_vector'] for r in rows),
                signals=signals, comparisons=pairs, joint=joint,
                correct={a:int(v.sum()) for a,v in correct.items()})


def summarize(rows):
    ids = [r['sample_id'] for r in rows]
    check(len(rows) == len(set(ids)) == 13446, 'Validation IDs')
    for r in rows:
        p, z = r['pred'], r['logp']
        check(set(z) == set(p) == set(ARMS) and all(len(z[a]) == 8 and
              p[a] == z[a].index(max(z[a])) for a in ARMS), 'Decision mismatch')
        if not r['pair']:
            check(z['E0'] == z['E3'] and z['E1'] == z['E4off'] and z['E2'] == z['E4'],
                  'D4 fallback')
        if r['windows'] == 0:
            check(all(z[a] == z['E0'] for a in ARMS), 'Single node changed')
        if r['same_flow_vector']:
            check(z['E0'] == z['E2'] and z['E3'] == z['E4'], 'Equal input changed')
    scores = {a: metrics(rows, a) for a in ARMS}
    check(abs(scores['E0']['macro_f1']-.9791403291717622) < 1e-10
          and scores['E0']['errors'] == 210 and scores['E3']['errors'] == 240, 'Ordered/D4')
    common = [r for r in rows if r['pair'] and r['donor_id'] != r['sample_id']]
    subsets = {'full':rows, 'common':common,
               'fallback':[r for r in rows if not r['pair']],
               'active_B3':[r for r in rows if r['active']],
               'zero':[r for r in rows if not r['windows']],
               'one':[r for r in rows if r['windows'] == 1],
               'multiple':[r for r in rows if r['windows'] > 1]}
    groups = {name:group(sub) for name, sub in subsets.items()}
    check([(groups[k]['n'],groups[k]['ordered_errors']) for k in ('common','active_B3')] ==
          [(5734,90),(4705,83)], 'Coverage drift')
    check([groups[k]['n'] for k in ('zero','one','multiple')] == [1898,3211,8337], 'Window drift')
    for name, sub in subsets.items():
        if name in ('full', 'common'):
            groups[name]['by_true_class'] = {label:group([r for r in sub if r['label'] == i])
                                             for i,label in enumerate(LABELS)}
        groups[name]['ordered_directions'] = {
            LABELS[i]+'->'+LABELS[j]:group([r for r in sub if r['label']==i and r['pred']['E0']==j])
            for i,j in [(1,3),(3,1),(0,2),(2,0)]}
    return dict(n=len(rows), scores=scores, E5=groups, updates=0, test_reads=0,
                formal_predictions_changed=0, exploratory=True)


def report(s):
    lines = ['# Frozen Ordered · Flow query and two-step context replay', '',
             'Seed 42, epoch 191. Validation only. No training, deployment changes or test reads.',
             'E0 native, E1 mean, E2 mismatched query. E3, E4off and E4 respectively apply the same D4 swap.',
             'Matched donors preserve node count and D4 eligibility. The final Flow input always stays native.',
             '', '|Arm|Macro-F1 %|Errors|Web→Recon|Recon→Web|Benign→Spoof|Spoof→Benign|',
             '|---|---|---|---|---|---|---|']
    for a, m in s['scores'].items():
        lines.append('|{}|{:.6f}|{}|{}|{}|{}|{}|'.format(a,100*m['macro_f1'],m['errors'],
                                                            *m['web_recon'],*m['benign_spoof']))
    lines += ['', '## First arm relative to second', '',
              '|Set|N|Pair|Fixed|Broken|Wrong to wrong|Net|Mean margin change|',
              '|---|---|---|---|---|---|---|---|']
    for name, sub in s['E5'].items():
        for key, p in sub['comparisons'].items():
            lines.append('|{}|{}|{}|{}|{}|{}|{:+d}|{:+.7f}|'.format(
                name,sub['n'],key,p['repairs'],p['regressions'],p['wrong_switch'],p['net'],p['mean_margin_delta']))
    lines += ['', '## E5 · differences of differences', '',
              'Primary contrast (E0−E2)−(E3−E4) and secondary (E0−E1)−(E3−E4off).',
              'Margins use truth versus the strongest wrong E0 class for each flow. Common is the primary subset.',
              '', '|Subset|N|Ordered errors|Query|Mean|Mean absolute|Correct-count contrast|Nonzero rows|',
              '|---|---|---|---|---|---|---|---|']
    for name, sub in s['E5'].items():
        for mode, j in sub['joint'].items():
            m = j['true_vs_fixed_rival']
            lines.append('|{}|{}|{}|{}|{:+.8f}|{:.8f}|{:+d}|{}|'.format(name,sub['n'],sub['ordered_errors'],
                         mode,m['mean'],m['mean_abs'],j['net_correct_contrast'],j['nonzero_correct_contrast']))
    lines += ['', '## Directional coverage and sensitivity', '',
              '|Original error|Full|0 steps|1 step|2+ steps|D4|B3 norm > 1e-5|Fixed by E1|Fixed by E2|Fixed by E3|',
              '|---|---|---|---|---|---|---|---|---|---|']
    for i,j in [(1,3),(3,1),(0,2),(2,0)]:
        k = LABELS[i]+'->'+LABELS[j]
        g = s['E5']['full']['ordered_directions'][k]
        counts = [s['E5'][name]['ordered_directions'][k]['n'] for name in
                  ('full','zero','one','multiple','common','active_B3')]
        lines.append('|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|'.format(k, *counts,
                     *(g['correct'][a] for a in ['E1','E2','E3'])))
    lines += ['', '## Correct-count changes by true class on common support', '',
              '|Class|N|E0−E2|E3−E4|Difference|E0−E1|E3−E4off|Difference|',
              '|---|---|---|---|---|---|---|---|']
    for label, sub in s['E5']['common']['by_true_class'].items():
        if sub['n']:
            p = sub['comparisons']
            lines.append('|{}|{}|{:+d}|{:+d}|{:+d}|{:+d}|{:+d}|{:+d}|'.format(
                label,sub['n'],p['E0-E2']['net'],p['E3-E4']['net'],sub['joint']['misaligned']['net_correct_contrast'],
                p['E0-E1']['net'],p['E3-E4off']['net'],sub['joint']['disabled']['net_correct_contrast']))
    lines += ['', 'The active B3 subset is descriptive. No norm threshold controls forward computation.',
              'See summary.json for class, score, attention and representation changes.',
              'Query and transition inputs add before nonlinear D32 fusion. A response at the output can arise',
              'in the gate or classifier. It does not establish local conditional encoding or training benefit.',
              'The D4 swap and out-of-context queries can shift the input distribution. No promotion decision.']
    return '\n'.join(lines)+'\n'
