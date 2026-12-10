"""Locked v2 pair input audit and the live Packet training objective."""
from collections import Counter
import gzip
import hashlib
import json
import subprocess

import torch
from torch.nn import functional as F
from torch_geometric.data import Batch

import flow_pair_preflight as pairing
import flow_packet_node_training as training
from xgnid.flow_packet_node_modulation import FlowPacketNodeClassifier
from xgnid.packet_pooling import ordered_mean_pool

V2 = '0e1436a28a3c5b2bb1dd7574b5dd8c96779a3fac'
FOLDER = 'flow_pair_preflight_v2'
AUDIT_SHA = '86ea33644621b2c58bd64d78079d7d4de8c820fb'
LABELS = pairing.LABELS
DIRECTIONS = ('WebBased -> Recon', 'Recon -> WebBased')
COUNTS = dict(zip(DIRECTIONS, (4359, 18224)))
CAPS = dict(zip(DIRECTIONS, (3, 6)))
ARMS = ('P0', 'C', 'H')
SETTINGS = dict(epochs=20, batch_size=512, eval_batch_size=16, sampling_seed=42,
                workers=0, packet_lr=1e-6, triplet_weight=.25, temperature=.2)
require = pairing.require


def load_pairs(repo):
    def blob(name):
        return subprocess.check_output(['git','-C',str(repo),'show',f'{V2}:outputs/{FOLDER}/{name}'])
    audit_bytes = blob('audit.json')
    require(subprocess.check_output(['git','-C',str(repo),'rev-parse',
                                    f'{V2}:outputs/{FOLDER}/audit.json'],text=True).strip()==AUDIT_SHA,
            'Unexpected v2 audit blob')
    audit = json.loads(audit_bytes)
    require(audit['passed'] and audit['feasibility'] and audit['paired_anchors']==audit['same_v1_shared_positives']==22583
            and not any(audit[k] for k in ('model_updates','validation_reads','test_reads')), 'Invalid v2 audit')
    payloads = {name:blob(name) for name in audit['files_sha256']}
    require({name:hashlib.sha256(b).hexdigest() for name,b in payloads.items()}==audit['files_sha256'],
            'v2 artifact SHA-256 differs')
    summary = json.loads(payloads['summary.json'])
    pairs = [json.loads(r) for r in gzip.decompress(payloads['pairs.jsonl.gz']).splitlines()]
    reuse = [json.loads(r) for r in gzip.decompress(payloads['reuse.jsonl.gz']).splitlines()]
    ids,labels,groups,windows,_,_,inputs = pairing.load(repo)
    require(inputs==audit['inputs']==summary['source_sha256'] and len(pairs)==22583, 'Pair input provenance differs')
    pairing.audit_export(pairs,reuse)
    by_id = {name:i for i,name in enumerate(ids)}
    by_anchor = {r['anchor']:r for r in pairs}
    target_ids = {sid for sid,y in zip(ids,labels) if LABELS[y] in ('WebBased','Recon')}
    require(set(by_anchor)=={r['sample_id'] for r in reuse}==target_ids and len(reuse)==len(target_ids),
            'Training anchors or reuse rows differ')
    for row in reuse:
        require(LABELS[labels[by_id[row['sample_id']]]]==row['label'], 'Reuse label differs')
    for r in pairs:
        a,h,c,p = [by_id[r[k]] for k in ('anchor','H','C','positive')]
        start,end = r['direction'].split(' -> ')
        require(LABELS[labels[a]]==LABELS[labels[p]]==start and LABELS[labels[h]]==LABELS[labels[c]]==end
                and [str(groups[i]) for i in (a,h,c,p)]==r['groups']
                and [int(windows[i]) for i in (a,h,c)]==r['windows']
                and sum(windows[h]>=b for b in (1,2,4,8))==sum(windows[c]>=b for b in (1,2,4,8)),
                'Triplet classes, groups or windows differ from training input')
    for direction in DIRECTIONS:
        rows = [r for r in pairs if r['direction']==direction]
        members = [Counter(r[arm] for r in rows) for arm in ('H','C')]
        require(len(rows)==COUNTS[direction] and members[0]==members[1] and len(members[0])>=1453
                and max(members[0].values())<=CAPS[direction], 'Pair counts, marginals or reuse cap differ')
    cohort = [(sid,int(y),str(g)) for sid,y,g in zip(ids,labels,groups)]
    receipt = {'commit':V2, 'audit_sha256':hashlib.sha256(audit_bytes).hexdigest(),
               'file_sha256':audit['files_sha256'], 'train_identity_sha256':summary['train_identity_sha256'],
               'train_samples':len(cohort),'anchors':len(by_anchor),'direction_counts':COUNTS,
               'max_allowed_partner_reuse':CAPS,'anchor_positive_multiset_window_and_group_checks':True}
    return by_anchor,cohort,receipt


class PacketModel(FlowPacketNodeClassifier):
    def __init__(self, source, ordered):
        super().__init__(source, ordered, 'S0')
        for layer in self.packet_relations():
            layer.requires_grad_(True)

    def train(self, mode=True):
        return super().train(False)

    def packet_vectors(self, batch, links=None):
        if links is None:
            nodes = self.packet_encoder(batch)['packet']
            return ordered_mean_pool(nodes, batch['packet'].batch, batch.num_graphs)
        captured = []
        hook = self.packet_encoder.register_forward_hook(lambda _mod, _args, out: captured.append(out['packet']))
        try:
            scores = self(batch, links)
        finally:
            hook.remove()
        require(len(captured)==1, 'Expected one live Packet H2 output')
        return scores, ordered_mean_pool(captured[0], batch['packet'].batch, batch.num_graphs)


def optimizer(model, settings):
    params = [p for layer in model.packet_relations() for p in layer.parameters()]
    require(len(set(map(id,params)))==len(params) and set(map(id,params))==
            {id(p) for p in model.parameters() if p.requires_grad}, 'Unexpected trainable Packet scope')
    return torch.optim.Adam(params, lr=settings['packet_lr'], betas=(.9,.999), eps=1e-8, weight_decay=0.)


def triplets(arm, ids, pairs):
    return [(sid, pairs[sid]['positive'], pairs[sid][arm], pairs[sid]['direction'])
            for sid in ids if sid in pairs]


def pair_values(model, vectors, main_ids, triples, load_training_graph, device):
    main_set = set(main_ids)
    extras = list(dict.fromkeys(sid for row in triples for sid in row[:3] if sid not in main_set))
    ids = [*main_ids,*extras]
    if extras:
        batch = Batch.from_data_list([load_training_graph(sid) for sid in extras])
        require(list(batch.sample_id)==extras, 'Additional Packet graph order differs')
        vectors = torch.cat((vectors, model.packet_vectors(batch.to(device))), dim=0)
    index = {sid:i for i,sid in enumerate(ids)}
    take = torch.tensor([[index[sid] for sid in row[:3]] for row in triples], device=device)
    normalized = F.normalize(vectors, dim=-1)
    anchor, positive, negative = normalized[take].unbind(dim=1)
    return F.softplus(((anchor*negative).sum(-1)-(anchor*positive).sum(-1))/SETTINGS['temperature'])


def objective(arm, model, batch, links, pairs, load_training_graph, device):
    triples = triplets(arm, batch.sample_id, pairs) if arm!='P0' else []
    if triples:
        scores,vectors = model.packet_vectors(batch,links)
        values = pair_values(model,vectors,list(batch.sample_id),triples,load_training_graph,device)
    else:
        scores = model(batch,links)
        values = None
    nll = F.nll_loss(scores,batch.y.view(-1))
    components = {'nll':(float(nll.detach())*batch.num_graphs,batch.num_graphs)}
    if arm!='P0':
        for direction in DIRECTIONS:
            indices = [i for i,row in enumerate(triples) if row[3]==direction]
            total = float(values.detach()[indices].double().sum()) if indices else 0.
            components[direction] = (total,len(indices))
    return nll if values is None else nll+SETTINGS['triplet_weight']*values.mean(),components
