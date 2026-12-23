"""Reproduce local synthetic and locked training-cache checks. No raw graphs or publisher."""
import argparse
from pathlib import Path
import torch

import directional_loo_preflight as run


def local(repo):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    rows, frozen, _, heads, _ = run.inp.load(repo)
    folds = run.partitions(rows)
    source = run.snapshot(repo, 'origin', run.inp.REV, 'conditional_complement_v1/source_checkpoints/seed42',
                          ['base_C.pt'])
    base, head = run.backbone(source.data('base_C.pt')), heads['pair_true']
    n, meta = frozen['lengths'], frozen['transitions'][:,64:71].contiguous()
    digest = run.sha(meta.numpy().tobytes())
    run.check(digest == run.cache()['metadata_sha256'], 'Metadata drift')
    recon = torch.tensor([y == 3 for _,_,y in rows])
    support = dict(train_rows=len(rows), groups=len(set(g for _,g,_ in rows)),
                   folds=torch.bincount(folds).tolist(), metadata_sha256=digest,
                   windows=torch.bincount(n.clamp_max(2)).tolist(), steps=int(n.sum()),
                   continuous=int(meta[:,6].sum()), recon=torch.bincount(n[recon].clamp_max(2)).tolist(),
                   recon_two_C=int(((n == 1) & recon & (folds == 4)).sum()))
    m = run.synthetic(base, head, run.DirectionalLOO(False).eval())
    g, total = m['synthetic'], m['synthetic_counts']
    run.check(g['paths_live'] and g['zero_exact'] and g['matches_original'] and
              total['remote_Z5_pair'] > 0 and total['swap_Z5_pair'] > 0, 'Synthetic response')
    summary = dict(scope='synthetic and archived train metadata only', raw_training_graphs=0,
                   protocol=run.LOCK, prior_source=run.BASE, input_hashes=run.inp.SHA,
                   seed=42, epoch=191, torch=str(torch.__version__), pyg=str(run.torch_geometric.__version__),
                   cache=support, **m, **run.ZERO)
    report = ['# Z0–Z6 本地检查', '',
        '范围为固定训练缓存与合成图。未读取服务器原图、验证或测试样本。未更新模型。'
        '本目录不充当服务器结果或最终 GitHub 收据。', '',
        f"锁定 seed42 第 191 轮。核对 {len(rows):,} 条训练记录，{support['groups']:,} 组。"
        f"有效一步 {support['steps']:,} 条，共享中间节点的连续两步 {support['continuous']:,} 条。"
        f"无窗、单窗、多窗分别为 {support['windows']}，Recon 为 {support['recon']}。", '',
        '## 受控干预', '',
        f"1 至 20 包的直接删除重算共 {m['deletion630']['perturbations']} 次，"
        f"学习汇总最大误差 {m['deletion630']['max_error']:.4g}，计数和 IP 字节精确一致。"
        '两层正向 contain 的注意力范围都是 [1,1]，边属性梯度为零。', '',
        '|条件|Z2|Z4|Z5|', '|---|---:|---:|---:|',
        '|远端改动后首个两步变化|'+'|'.join(str(total['remote_'+k+'_pair'])+'/'+str(total['remote_support'])
             for k in ('Z2','Z4','Z5'))+'|',
        '|固定总量交换远端方向后首个两步变化|'+'|'.join(str(total['swap_'+k+'_pair'])+'/'+str(total['swap_support'])
             for k in ('Z2','Z4','Z5'))+'|', '',
        '分母来自合成图。只改变远端报文也会触发普通全流条件编码。固定总量的干预才能排除本轮未分组全流对照。'
        '两包的方向留一与同权邻接版本重合，单向流与 Z4 重合。保留原始 H2 时不能主张全网无自身回流。', '',
        f"新增网络 {g['modes']['Z5']['total']} 个参数。零初始化时融合分数平方均值有 "
        f"{g['modes']['zero']['nonzero']} 个非零标量梯度，全部在输出投影。"
        f"固定非零探针为 {g['modes']['Z5']['nonzero']} 个。BN 和冻结参数未变。", '',
        '只验证结构响应和梯度可达。实际利用、独有信息、分类收益与真实开销仍待分别检查。', '']
    files = {'summary.json':run.dump(summary), 'report.md':'\n'.join(report).encode()}
    paths = ['src/xgnid/directional_loo.py', 'scripts/directional_loo_checks.py',
             'scripts/directional_loo_observe.py', 'scripts/directional_loo_preflight.py',
             'scripts/directional_loo_stats.py', 'scripts/check_directional_loo.py']
    files['audit.json'] = run.dump(dict(scope='local', passed=True, server_verified=False,
        protocol=run.LOCK, sha256={k:run.sha(v) for k,v in files.items()},
        source_lf_sha256={k:run.sha((run.DOCS.parent/k).read_bytes().replace(b'\r\n',b'\n')) for k in paths},
        **run.ZERO))
    return files


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('repo', type=Path)
    p.add_argument('out', type=Path)
    args = p.parse_args()
    files = local(args.repo.resolve())
    args.out.mkdir(exist_ok=False, parents=True)
    for name, data in files.items():
        run.write_atomic(args.out/name, data)
    print(files['report.md'].decode())
