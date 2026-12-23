"""Recompute all descriptive Z tables from anonymous integer records, without torch."""
from collections import Counter, defaultdict
import gzip
import io
import json
import numpy as np

CLASSES = 'Benign WebBased Spoofing Recon Mirai Dos DDos BruteForce'.split()
COHORT = [19112, 4359, 13914, 18224, 19200, 11802, 19140, 1870]
META = ('part', 'label', 'group', 'n', 'filled', 'content_dirs', 'layout', 'clean', 'hist',
        'packet', 'protocol_key', 'flags_key', 'strict', 'novel')
COUNTS = ('dual', 'known', 'unknown', 'invalid_flags', 'opp_available', 'same_peers',
          'cut_step', 'cut_pair', 'legacy_contain_removed', 'h2', 'edge_value', 'fixed_query',
          'residual', 'scores', 'message_diff', 'mixed', 'remote_support', 'swap_support',
          'opp_values', 'opp_mask',
          'Z3_vs_Z2', 'Z4_vs_Z3', 'Z2_vs_local', 'Z1_vs_local', 'edge_Z1', 'edge_Z5')
MODES = ('Z1', 'local', 'Z2', 'Z3', 'Z4', 'Z5', 'direction_full', 'direction_u',
         'direction_raw', 'no_raw', 'no_u', 'adjacent', 'additive', 'rebuild', 'protocol', 'opposite', 'extra')
LIVE = ('Z1', 'local', 'Z2', 'Z3', 'Z4', 'Z5', 'adjacent', 'direction_full', 'protocol', 'opposite', 'extra')
COLUMNS = (*META, *COUNTS, *('message_'+k for k in MODES), *('vs_'+k for k in MODES if k != 'Z5'),
           *(p+k+'_'+s for k in LIVE for s in ('step', 'pair') for p in ('', 'vs_') if p+k != 'vs_Z5'),
           *(k+'_'+s for k in ('remote_Z2', 'remote_Z4', 'remote_Z5', 'swap_Z2', 'swap_Z4', 'swap_Z5')
             for s in ('first', 'step', 'pair', 'message_diff')))


def check(ok, message):
    if not ok:
        raise ValueError(message)


def pack(table):
    check(set(table) == set(COLUMNS) and len(set(COLUMNS)) == len(COLUMNS), 'Unexpected export columns')
    buf = io.BytesIO()
    with gzip.GzipFile(fileobj=buf, mode='wb', mtime=0, compresslevel=6) as f:
        f.write((','.join(COLUMNS)+'\n').encode())
        np.savetxt(f, np.column_stack([table[k] for k in COLUMNS]), fmt='%d', delimiter=',')
    return buf.getvalue()


def unpack(data):
    with gzip.GzipFile(fileobj=io.BytesIO(data)) as f:
        check(f.readline().decode().strip().split(',') == list(COLUMNS), 'Z header')
        a = np.loadtxt(f, delimiter=',', dtype=np.int64, ndmin=2)
    check(a.shape[1] == len(COLUMNS), 'Z width')
    return dict(zip(COLUMNS, a.T))


def ratio(num, den):
    return dict(hits=int(num), total=int(den), rate=float(num/den) if den else None)


def capacity(label, *keys):
    groups = defaultdict(Counter)
    for key, y in zip(zip(*keys), label):
        groups[key][int(y)] += 1
    return dict(rows=len(label), combinations=len(groups), mixed=sum(len(v)>1 for v in groups.values()),
                minority=sum(sum(v.values())-max(v.values()) for v in groups.values()),
                largest=sorted((sum(v.values()) for v in groups.values()), reverse=True)[:5])


def variation(block, feature, groups, labels):
    """At least one donor in a different group, differing field, optionally another label."""
    keys = list(zip(block, feature, groups, labels))
    def distinct(rows):
        # Inclusion-exclusion across group and extra field, within an exact observation.
        total = Counter(r[0] for r in rows)
        fx = Counter((b, x) for b, x, *_ in rows)
        gx = Counter((b, g) for b, _, g, _ in rows)
        both = Counter((b, x, g) for b, x, g, _ in rows)
        return np.array([total[b]-fx[b,x]-gx[b,g]+both[b,x,g] for b,x,g,_ in rows], dtype=np.int64)
    any_label = distinct(keys)
    same = distinct([((b,y), x, g, y) for b,x,g,y in keys])
    return any_label > 0, any_label > same


def validate(t):
    n, y, p = t['n'], t['label'], t['part']
    check(set(t) == set(COLUMNS) and len(n) == 107621 and all(
        v.shape == n.shape and v.dtype.kind in 'iu' and (v >= 0).all() for v in t.values()), 'Export domain')
    check((n >= 1).all() and (n <= 20).all() and n.sum() == 1170720 and
          [int((n == i).sum()) for i in (1, 2)] == [15191, 26028] and
          np.bincount(y).tolist() == COHORT and np.bincount(p).tolist() == [64658, 21323, 21640] and
          len(set(t['group'])) == len(set(zip(t['group'], p))) == 107575, 'Train binding')
    check((t['filled'] <= n).all() and n.sum()-t['filled'].sum() == 568466 and
          (t['novel'] <= t['strict']).all() and (t['strict'] <= ((p == 2) & (t['filled'] > 0))).all()
          and (t['known']+t['unknown'] <= 1).all() and (t['content_dirs'] <= 2).all()
          and np.array_equal(t['remote_support'], n >= 6) and (t['swap_support'] <= (n >= 6)).all()
          and (t['dual'] <= 1).all(), 'Payload, direction or eligibility')
    single = n == 1
    for k in COLUMNS[len(META):]:
        if k in ('dual','known','unknown','invalid_flags','remote_support','swap_support','residual',
                 'fixed_query','scores'):
            den = 1
        elif k.startswith(('remote_', 'swap_')):
            den = t[k.split('_')[0]+'_support']
        elif k.endswith('_step') or k in ('edge_value','message_diff'):
            den = n-1
        elif k.endswith('_pair'):
            den = (n-2).clip(min=0)
        else:
            den = n
        check((t[k] <= den).all(), 'Invalid panel denominator '+k)
        if k not in ('known','unknown','invalid_flags','legacy_contain_removed'):
            check(not t[k][single].any(), 'Single-packet drift '+k)
    check(not t['swap_Z2_pair'].any() and not t['swap_Z4_pair'].any()
          and not t['vs_rebuild'].any() and not t['vs_adjacent'][n == 2].any()
          and not t['vs_Z4'][t['dual'] == 0].any(), 'Control equivalence')


def short_collision(t):
    n, y = t['n'], t['label']
    c = (t['part'] == 2) & (n == 2)
    recon = c & (y == 3)
    null = recon & (t['filled'] == 0)
    wr = c & np.isin(y, [1, 3]) & (t['filled'] > 0)
    def cell(mask):
        a, b, h = (t[k][mask] for k in ('layout', 'clean', 'hist'))
        return dict(layout=capacity(y[mask], a), clean=capacity(y[mask], a, b),
                    content=capacity(y[mask], a, b, h))
    return dict(recon=int(recon.sum()), empty=cell(null), wr=cell(wr),
                strict=cell(wr & t['strict'].astype(bool)), novel=cell(wr & t['novel'].astype(bool)))


def candidates(t):
    n = t['n']
    result = {}
    for k, allowed in [('protocol', (t['known'] == 1) & (n > 1)),
                       ('flags', (t['opp_available'] > 0) & (t['invalid_flags'] == 0))]:
        v, mixed = np.zeros(len(n), bool), np.zeros(len(n), bool)
        for part in range(3):
            take = allowed & (t['part'] == part)
            a, b = variation(t['packet'][take], t[k+'_key'][take], t['group'][take], t['label'][take])
            v[take], mixed[take] = a, b
        enabled = t['vs_protocol' if k == 'protocol' else 'opp_values'] > 0
        result.update({k+'_available': allowed, k+'_varies': v, k+'_mixed': mixed,
                       k+'_responsive': v & enabled})
    return result


def panels(t):
    n, p, filled = t['n'], t['part'], t['filled']
    dual = t['dual'].astype(bool)
    lens = {'one':n == 1, 'two':n == 2, 'three_to_five':(n >= 3)&(n <= 5), 'six_plus':n >= 6}
    directions = {'one_way':~dual, 'two_way':dual}
    payload = {'empty':filled == 0, 'partial':(filled > 0)&(filled < n), 'all_filled':filled == n}
    labels = {v:t['label'] == i for i,v in enumerate(CLASSES)}
    masks = {'all':n > 0, 'A':p == 0, 'B':p == 1, 'C':p == 2, **labels, **lens, **payload, **directions,
             'both_payload':t['content_dirs'] == 2, 'C_strict':t['strict'] == 1, 'C_novel':t['novel'] == 1}
    masks.update({'n='+str(i):n == i for i in range(1, 21)})
    masks.update({k+'/'+s:v&m for k,v in labels.items() for s,m in lens.items()})
    masks.update({l+'/'+k+'/'+d:a&b&v for l,a in lens.items() for k,b in payload.items()
                  for d,v in directions.items()})
    return masks


def summarize(t, mechanics):
    validate(t)
    supports = candidates(t)
    def panel(mask):
        n = t['n'][mask]
        num = len(n)
        covered = int((n > 1).sum())
        step, pair = (n-1).sum(), (n-2).clip(min=0).sum()
        def hits(k):
            return t[k][mask].sum()
        def distinct(k):
            return int(len(np.unique(t[k][mask])))
        return dict(flows=num, structure=ratio(covered, num), continuous=ratio((n >= 3).sum(), num),
                    packets=int(n.sum()), eligible_packets=int(n.sum()-(n == 1).sum()),
                    changed_flows=ratio((t['message_Z5'][mask] > 0).sum(), covered),
                    changed_packets=ratio(hits('message_Z5'), n.sum()-(n == 1).sum()),
                    h2=ratio(hits('h2'), n.sum()-(n == 1).sum()), step=ratio(hits('Z5_step'), step),
                    pair=ratio(hits('Z5_pair'), pair), direction=ratio(hits('vs_Z4'), n.sum()-(n == 1).sum()),
                    neighbor=ratio(hits('vs_adjacent'), n.sum()-(n == 1).sum()),
                    repeated_layout=ratio(num-distinct('layout'), num), repeated_packet=ratio(num-distinct('packet'), num),
                    remote=ratio(hits('remote_Z5_pair'), hits('remote_support')),
                    swap=ratio(hits('swap_Z5_pair'), hits('swap_support')),
                    extra={k:ratio(v[mask].sum(), num) for k,v in supports.items()})
    breakdown = {k:panel(v) for k,v in panels(t).items()}
    total = {k:int(v.sum()) for k,v in t.items() if k not in META}
    check(total['known']+total['unknown'] <= len(t['n']), 'Invalid protocol')
    gates = dict(remote=total['remote_Z5_pair'] > 0, direction=total['swap_Z5_pair'] > 0,
                 continuity=total['Z5_pair'] > 0, nonlinear=total['mixed'] > 0,
                 gradients=mechanics['real']['paths_live'] and mechanics['synthetic']['paths_live'])
    short = short_collision(t)
    ref = dict(recon=2674, empty=2242, largest=[1421,821], wr=630, minority=[196,196,21])
    seen = dict(recon=short['recon'], empty=short['empty']['content']['rows'],
                largest=short['empty']['content']['largest'], wr=short['wr']['layout']['rows'],
                minority=[short['wr'][k]['minority'] for k in ('layout','clean','content')])
    return dict(class_order=CLASSES, panels=breakdown, counts=total, collisions=short,
                historical_collision_check=dict(expected=ref, observed=seen, agrees=ref == seen),
                protocol_invalid=len(t['n'])-total['known']-total['unknown'], gates=gates,
                discuss_early_training=all(gates.values()), automatic_training=False,
                utilization='untested', classification_gain='untested')


def cell(r):
    return '—' if r['rate'] is None else f"{r['hits']}/{r['total']} ({100*r['rate']:.2f}%)"


def report(s, m):
    total, panels = s['counts'], s['panels']
    gates, real = s['gates'], m['real']
    lines = ['# Z0–Z6 方向感知逐包留一消息预检', '',
        '只读固定训练图。C 是反复使用的训练子集。未更新权重，未读取验证或测试样本。无分类收益估计。', '',
        ('结构证据足以讨论共同早期训练。' if s['discuss_early_training'] else '部分结构证据不足，先复核缺失项。')
        +'任何结果均不自动晋级。实际利用与分类改善尚未检验。', '',
        '通过项为 '+('、'.join(k for k,v in gates.items() if v) or '无')+'。未通过项为 '+
        ('、'.join(k for k,v in gates.items() if not v) or '无')+'。', '',
        '## 覆盖、有效变化与重复', '',
        '结构按流计算。消息在非单包流中统计，转移以实际有效步和连续两步为分母。重复指超出首个相同观测的流占比。空分母显示 —。', '',
        '|子集|流数|有同流报文|有连续两步|消息变化流|一步变化|两步变化|Packet 重复|',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for k, v in panels.items():
        if '/' not in k and not k.startswith('n='):
            lines.append('|'+k+'|'+str(v['flows'])+'|'+'|'.join(cell(v[j]) for j in
                ('structure','continuous','changed_flows','step','pair','repeated_packet'))+'|')
    lines += ['', '## 共享权重与非零响应', '',
              '每格分别计变化包、一步和两步。后三列是相对 Z5 的变化。Z6 复用 Z5 节点。', '',
              '|模式|消息|一步|两步|消息差异|一步差异|两步差异|非零梯度参数/登记参数|',
              '|---|---:|---:|---:|---:|---:|---:|---:|']
    for k in MODES:
        g = real['modes'][k]
        fields = ['message_'+k, k+'_step', k+'_pair', 'vs_'+k, 'vs_'+k+'_step', 'vs_'+k+'_pair']
        lines.append('|'+k+'|'+'|'.join(str(total.get(j,'—')) for j in fields)+
                     f"|{g['nonzero']}/{g['total']}|")
    a = panels['all']
    lines += ['', '## 归因限制', '',
        f"旧正向 contain 扰动最大 H2 变化 {m['maxima']['contain_h2']:.5g}，两层注意力均为 1。"
        f"逐包删除最大误差 {m['maxima']['deletion']:.5g}。整数统计精确相等。"
        f"Z1 边干预变化 {total['edge_Z1']} 包，Z5 为 {total['edge_Z5']} 包。", '',
        f"Z3 对 Z2 改变 {total['Z3_vs_Z2']} 包，Z4 对 Z3 改变 {total['Z4_vs_Z3']} 包。"
        f"固定查询后 Ordered 残差变化 {total['fixed_query']} 流。"
        f"切断旧 Packet 编码器两层 contain 后，两步仍有 {total['cut_pair']} 处变化。"
        '原路径仍可能回送自身。单向与 Z4 等价，双包与邻接等价，两个加性字段均可由 Packet 重建。', '',
        '远端改变后的首个两步响应为 '+ '，'.join(k+' '+cell(ratio(total['remote_'+k+'_pair'],
            total['remote_support'])) for k in ('Z2','Z4','Z5'))+'。固定全流汇总换方向后 Z5 为 '+cell(a['swap'])+
        '。线性差会消去公共项，含自身的分方向全局网络也能重构扣除。随机初始化的响应不证明新信息或训练效果。', '',
        f"协议未知 {total['unknown']} 流，非法 {s['protocol_invalid']} 流，对侧候选标志范围异常 {total['invalid_flags']} 流。"
        f"仅打开可用位改变 {total['opp_mask']} 包，再打开比例改变 {total['opp_values']} 包。"
        '同一 A/B/C 区内固定 Packet 布局及有效前缀，再要求跨组字段可变。标志响应固定可用位。异类支持是对照机会，不能解释为收益。', '',
        '|候选|可用|跨组可变|可变且开关响应|异类可变|', '|---|---:|---:|---:|---:|']
    for k in ('protocol','flags'):
        lines.append('|'+k+'|'+'|'.join(cell(a['extra'][k+'_'+j]) for j in
                     ('available','varies','responsive','mixed'))+'|')
    r = s['collisions']
    lines += ['',f"C 双包 Recon 共 {r['recon']} 条，空载荷 {r['empty']['layout']['rows']} 条。"
              f"空载荷布局加干净 Flow 和内容共 {r['empty']['content']['combinations']} 组。", '',
              '|C 双包有载荷 WebBased/Recon|流数|布局少数数|再加干净 Flow|再加载荷组成|',
              '|---|---:|---:|---:|---:|']
    for key in ('wr','strict','novel'):
        lines.append('|'+key+'|'+str(r[key]['layout']['rows'])+'|'+'|'.join(
            str(r[key][j]['minority']) for j in ('layout','clean','content'))+'|')
    lines += ['', ('复现登记碰撞计数。' if s['historical_collision_check']['agrees'] else
               '与登记碰撞计数有出入，请查 summary.json 的 historical_collision_check 和字段口径。')+
              '碰撞只度量样本内等价类。协议字段及对侧标志的业务解释仍受历史列溯源限制。', '',
              '## 资源和审计', '',
              '分方向归约随包数线性增长。每包新增 2256 次线性层乘加（含两个共享槽）和掩码前缀扫描。'
              '计数不含非线性、索引和审计分支。实测耗时见 timing.json。零输出旁路、梯度明细、BN、最大变化和入度见 mechanics.json。'
              '匿名计数见 evidence.csv.gz，各分母、交叉子集和零支持见 summary.json。'
              '计算审计见 audit.json。完成第二次原图重算并通过最终 GitHub 读回后才认可发布收据。', '']
    return '\n'.join(lines)
