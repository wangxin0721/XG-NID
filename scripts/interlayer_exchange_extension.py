"""Bind the 200-epoch budget review to the audited epoch-50 transaction."""
import json
from pathlib import Path
import subprocess

import torch

import flow_packet_node_training as training
import fixed_transition_archive as archive
import prepare_conditional_complement as sources
from xgnid.interlayer_exchange import ARMS


OUTPUT = 'interlayer_exchange_200_v1'
CONFIG = Path(__file__).resolve().parents[1]/'configs'/(OUTPUT+'.json')
raw, require = sources.raw, sources.require
transaction = training.transaction
REGISTRATION_HASH_KEYS = {'protocol_sha256','screen_protocol_sha256'}


def settings_for_review(base, review):
    require(review['parent_epoch']==base['epochs']==50 and review['parent_updates_per_arm']==base['updates_per_arm']==10550
            and review['cumulative_epochs']==200 and review['cumulative_updates_per_arm']==42200
            and review['cumulative_total_updates']==168800 and review['additional_total_updates']==126600
            and review['minimum_gain_pp']==.10 and review['test_access'] is False,
            'The registered additional-budget review changed')
    return {**base, 'epochs':review['cumulative_epochs'], 'updates_per_arm':review['cumulative_updates_per_arm'],
            'total_updates':review['cumulative_total_updates'], 'minimum_gain_pp':review['minimum_gain_pp']}


def read_parent(repo, remote, review, base, include_observations=False):
    """Read the exact parent publication and verify only the required artifact set."""
    env = archive.lfs_environment(repo)
    result, receipt = review['parent_result_commit'], review['parent_receipt_commit']
    missing = [commit for commit in (result,receipt) if subprocess.run(
        ['git','cat-file','-e',commit+'^{commit}'],cwd=repo,env=env,capture_output=True).returncode]
    if missing:
        subprocess.run(['git','fetch','--no-tags','--depth=1',remote,*missing],cwd=repo,env=env,check=True)
    prefix = 'outputs/'+review['parent_output']
    def git_read(commit, name):
        return subprocess.check_output(['git','show',commit+':'+name],cwd=repo,env=env)
    audit = json.loads(git_read(receipt,prefix+'/publication/github_audit.json'))
    require(audit['passed'] and audit['completed_screen_audited'] and audit['result_commit']==result
            and audit['updates_per_arm']==review['parent_updates_per_arm'] and audit['test_access'] is False
            and all(not row['promote'] for row in audit['decision']['candidates'].values()),
            'Parent audit does not establish the completed, non-promoted screen')
    publication = json.loads(git_read(result,'outputs-manifest.json'))
    files = publication['files']
    key_prefix = review['parent_output']+'/'
    names = ['config.json','protocol_lock.json','provenance.json','recovery.pt','history.json',
             'summary.json','trainable_parameters.json','final_verification.json']
    names.extend(n+'/last.pt' for n in ARMS)
    if include_observations:
        names.extend(['structural_preflight.json','preflight.json','zero_initialization_scores.json'])
        names.extend(n+'/epoch0.pt' for n in ARMS)
        names.extend(f'observations/epoch_{epoch}/{name}' for epoch in range(review['parent_epoch']+1)
                     for name in ('validation.jsonl.gz','fixed_train.jsonl.gz','Ordered.json'))
    items = {name:files[key_prefix+name] for name in names}
    require(items['recovery.pt']['sha256']==review['parent_recovery_sha256']
            and not any(v.get('kind')=='symlink' for v in items.values()),'Parent artifact identity changed')
    spec = {'source_result_commit':result,'source_directory':prefix,'inputs':items}
    parent = archive.open_archive(repo,spec,True)
    protocol, final = parent.json('protocol_lock.json'), parent.json('final_verification.json')
    require(base==parent.json('config.json')==protocol['settings'] and protocol['code_commit']==review['parent_code_commit']
            and final['passed'] and final['selected_raw_replay'] and final['test_graph_loads']==0
            and final['updates_per_arm']==review['parent_updates_per_arm']
            and parent.json('summary.json')['decision']==audit['decision'],'Parent config or completion receipt differs')
    return parent


def check_boundary(state, base, live_binding):
    frozen_binding = {k:v for k,v in state['binding'].items() if k not in REGISTRATION_HASH_KEYS}
    live_source = {k:v for k,v in live_binding.items() if k not in REGISTRATION_HASH_KEYS}
    require(frozen_binding==live_source,'Resume environment, source graph or cohort differs from epoch 50')
    require(state['schema']=='xgnid.node-transaction.v1' and state['settings']==base
            and state['completed_epoch']==base['epochs'] and state['updates']==base['updates_per_arm']
            and state['epoch_updates']==0 and state['epoch_samples']==base['training_samples']
            and tuple(state['models'])==tuple(state['optimizers'])==tuple(state['best'])==ARMS,
            'Parent recovery is not a completed, paired epoch boundary')
    sampler = transaction.PairedSampler(base['training_samples'],base['batch_size'],base['sampling_seed'])
    sampler.load_state_dict(state['sampler'])
    reconstructed = transaction.PairedSampler(sampler.size,sampler.batch_size,sampler.seed)
    for epoch in range(1,base['epochs']+1):
        reconstructed.start(epoch)
        reconstructed.cursor = reconstructed.size
    require(sampler.epoch==base['epochs'] and sampler.cursor==sampler.size and sampler.order==reconstructed.order
            and torch.equal(sampler.generator.get_state(),reconstructed.generator.get_state()),
            'Parent sampler cursor, order or generator state differs')
    for optim in state['optimizers'].values():
        require(optim['state'] and all(int(x['step'])==state['updates'] for x in optim['state'].values())
                and all((group['lr'],tuple(group['betas']),group['eps'],group['weight_decay'])==
                        (base['learning_rate'],tuple(base['adam_betas']),base['adam_eps'],base['weight_decay'])
                        for group in optim['param_groups']),'Parent Adam step or hyperparameters differ')
    require(set(state['rng'])=={'python','numpy','cpu','cuda'},'Missing parent RNG state')


def resume_receipt(state, review):
    return {'passed':True,'parent_result_commit':review['parent_result_commit'],
            'parent_receipt_commit':review['parent_receipt_commit'],'parent_recovery_sha256':review['parent_recovery_sha256'],
            'start_completed_epoch':state['completed_epoch'],'start_updates_per_arm':state['updates'],
            'next_epoch':state['completed_epoch']+1,'parent_history_sha256':archive.canonical_sha(state['history']),
            'parent_sampler_order_sha256':state['sampler']['order_sha256'],
            'restored':['last_weights','Adam','Python/NumPy/CPU/CUDA RNG','sampler generator/order/cursor','best checkpoints','epoch ledger'],
            'training_partitions':['train','val'],'prior_screen_promoted':False}


def load_boundary(parent, review, base, live_binding, trainable, verify_budget):
    state = parent.tensor('recovery.pt')
    check_boundary(state,base,live_binding)
    verify_budget(state,base)
    require(state['history']==parent.json('history.json') and state['binding']==parent.json('provenance.json')
            and trainable==parent.json('trainable_parameters.json'),'Parent history, provenance or parameter scope differs')
    for name in ARMS:
        last = parent.tensor(name+'/last.pt')
        require(last['epoch']==review['parent_epoch'] and last['updates']==state['updates']
                and last['binding']==state['binding'] and last['state'].keys()==state['models'][name].keys()
                and all(torch.equal(value,state['models'][name][key]) for key,value in last['state'].items()),
                'Recovery weights differ from the last checkpoint: '+name)
    return state


def install_boundary(state, output, settings, binding, review):
    """Create a new transaction, preserving all mutable state from the parent."""
    receipt = resume_receipt(state,review)
    sources.immutable(output/'budget_review_resume.json',receipt)
    path = output/'recovery.pt'
    if path.exists():
        current = torch.load(path,map_location='cpu',weights_only=True)
        require(current['binding']==binding and current['settings']==settings and current['updates']>=state['updates']
                and current['completed_epoch']>=state['completed_epoch']
                and current['history'][:len(state['history'])]==state['history'],'Current recovery breaks the parent lineage')
        return
    require(not (output/'history.json').exists() and not (output/'training_progress.json').exists(),
            'Review progress exists without its recovery checkpoint')
    transaction.atomic_save(path,{**state,'settings':settings,'binding':binding})
