"""Verify observer equivalence, train-only statistics, matching and recovery."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch_geometric.data import Batch

import ordered_error_overlap as overlap
import representation_diagnosis as diagnosis
import run_representation_diagnosis as runner
import launch_representation_diagnosis as launcher
from audit_packet_temporal_specialization import locked_reference_state
from test_packet_transition_readout import fixture
from test_flow_query_joint_packet2 import TinyGraphs
from xgnid.joint_transition_fusion import JointTransitionFusion
from xgnid.packet_temporal_specialization import PacketTemporalClassifier


class Checks(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.settings = json.loads((runner.CODE/'configs/representation_diagnosis_v1.json').read_text())
        self.source,self.graphs = fixture()
        ordered = JointTransitionFusion(self.source.fusion,'joint_ordered',42).requires_grad_(False).eval()
        with torch.no_grad():
            ordered.readout.output.weight.normal_(0,.01)
            self.source.cross_layer.weight[:,:64].normal_(0,.01)
        self.model = PacketTemporalClassifier(self.source,ordered,'P0').requires_grad_(False).eval()

    def test_hooks_preserve_exact_forward_bn_and_sample_boundaries(self):
        batch = Batch.from_data_list(self.graphs)
        layout = runner.temporal.topology(batch,torch.device('cpu'))
        before = runner.raw.state_digest(self.model.state_dict())
        with torch.no_grad():
            expected = self.model(batch,layout)
        actual,records = diagnosis.capture(self.model,batch,layout)
        torch.testing.assert_close(actual,expected,rtol=0,atol=0)
        self.assertEqual(len(records),len(self.graphs))
        for r,g in zip(records,self.graphs):
            self.assertEqual(r['sample_id'],g.sample_id)
            self.assertEqual(r['features']['h1.packet'].shape,(g['packet'].num_nodes,64))
            self.assertEqual(r['features']['h2.flow'].shape,(g['flow'].num_nodes,64))
            self.assertEqual(r['features']['prefusion'].shape,(1,64))
        self.assertEqual(before,runner.raw.state_digest(self.model.state_dict()))
        self.assertTrue(all(p.grad is None and not p.requires_grad for p in self.model.parameters()))
        self.assertTrue(all(not m.training for m in self.model.modules()))

    def test_standardization_is_independent_of_queries(self):
        train = [{'sample_id':'train'+str(i),'label':i%8,
                  'features':{k:torch.tensor([[float(i),float(i%2)]]) for k in diagnosis.STAGES}} for i in range(32)]
        q = [{'sample_id':'query','label':0,'features':{k:torch.zeros(1,2) for k in diagnosis.STAGES}}]
        settings = {**self.settings,'neighbors':[1,3],'primary_neighbors':3}
        first,scale = diagnosis.neighbors(train,q,settings)
        q[0]['features'] = {k:torch.full((1,2),1e5) for k in diagnosis.STAGES}
        second,after = diagnosis.neighbors(train,q,settings)
        self.assertEqual(scale,after)
        self.assertEqual(scale['input.flow']['mean'],[15.5,.5])
        for stage in diagnosis.STAGES:
            self.assertTrue(all(n['sample_id'].startswith('train') for n in
                                first['query']['stages'][stage]['all_nearest'][0]['neighbors']))

    def test_actual_archived_focus_matching_preserves_72_labels_unique_controls(self):
        aligned,report,metrics = overlap.load_inputs(runner.CODE,'origin')
        pairs = diagnosis.pair_cases(aligned)
        self.assertEqual(len(pairs),72)
        self.assertEqual(len({p['control_id'] for p in pairs}),72)
        by_id = {r['sample_id']:r for r in aligned}
        for p in pairs:
            a,b = by_id[p['error_id']],by_id[p['control_id']]
            self.assertEqual(a['label'],b['label'])
            self.assertTrue(all(v==b['label'] for v in b['predictions'].values()))
        self.assertEqual(pairs,diagnosis.pair_cases(list(reversed(aligned))))

    def test_decision_distinguishes_encoding_from_inconclusive(self):
        pairs = [{'error_id':'e'+str(i),'control_id':'c'+str(i)} for i in range(72)]
        evidence = {sid:{'stages':{k:{'binary':{'9':.7}} for k in diagnosis.STAGES}} for p in pairs for sid in p.values()}
        profiles = {sid:{'packet_count':2,'payload_all_zero_nodes':0} for sid in evidence}
        self.assertEqual(diagnosis.location(evidence,pairs,profiles,self.settings)['evidence_strength'],'inconclusive')
        for p in pairs:
            evidence[p['error_id']]['stages']['h2.packet']['binary']['9'] = .3
        self.assertEqual(diagnosis.location(evidence,pairs,profiles,self.settings)['priority'],'between_graph_layers')
        for p in pairs:
            profiles[p['error_id']]['payload_all_zero_nodes']=2
        self.assertEqual(diagnosis.location(evidence,pairs,profiles,self.settings)['priority'],'input_audit')

    def test_complete_shard_resumes_without_graph_loading_and_checks_prediction(self):
        data = TinyGraphs(self.graphs)
        rows = [{'sample_id':g.sample_id,'label':int(g.y),'partition':'val'} for g in self.graphs]
        config = {'eval_batch_size':4,'workers':0}
        selected = {r['sample_id'] for r in rows}
        with tempfile.TemporaryDirectory(dir=runner.CODE/'tmp') as temp:
            output = Path(temp)
            result = runner.extract(data,rows,'val',selected,self.model,torch.device('cpu'),config,output,{'code':'test'})
            gold = {r['sample_id']:r['prediction'] for r in result[2]}
            with patch.object(data,'load',side_effect=AssertionError('Reloaded completed graph shard')):
                second = runner.extract(data,rows,'val',selected,self.model,torch.device('cpu'),config,output,{'code':'test'},gold)
            self.assertEqual(second[1:],result[1:])
            gold[rows[0]['sample_id']] = (gold[rows[0]['sample_id']]+1)%8
            with self.assertRaisesRegex(ValueError,'Cached Ordered replay differs'):
                runner.extract(data,rows,'val',selected,self.model,torch.device('cpu'),config,output,{'code':'test'},gold)

    def test_learned_archived_ordered_observer_equivalence_when_source_cache_present(self):
        root = runner.CODE/'tmp/packet-temporal-source-lock-check'
        if not (root/'sources/source_lock.json').is_file():
            self.skipTest('Locked source cache unavailable; synthetic graph check still runs')
        class Local:
            def data(self,name):
                return (root/name).read_bytes()
            def json(self,name):
                return json.loads(self.data(name))
        original = locked_reference_state(Local())
        self.model.load_state_dict(original,strict=True)
        batch = Batch.from_data_list(self.graphs)
        layout = runner.temporal.topology(batch,torch.device('cpu'))
        with torch.no_grad():
            expected = self.model(batch,layout)
        actual,_ = diagnosis.capture(self.model,batch,layout)
        torch.testing.assert_close(actual,expected,rtol=0,atol=0)
        self.assertEqual(runner.raw.state_digest(original),runner.raw.state_digest(self.model.state_dict()))

    def test_launcher_audits_after_upload_and_propagates_audit_failure(self):
        for audit_fails in (False,True):
            with self.subTest(audit_fails=audit_fails), tempfile.TemporaryDirectory(dir=runner.CODE/'tmp') as temp:
                args = SimpleNamespace(repo=Path(temp),data_root=None,publish_remote='origin')
                child = SimpleNamespace(wait=lambda:0,poll=lambda:0)
                with patch.object(launcher.subprocess,'Popen',return_value=child), \
                     patch.object(launcher,'lfs_environment',return_value={'PATH':''}), \
                     patch.object(launcher,'publish_snapshot',return_value='f'*40) as publish, \
                     patch.object(launcher.subprocess,'run',side_effect=RuntimeError('audit failure') if audit_fails else None) as audit:
                    status = launcher.launch(args)
                self.assertEqual(status,int(audit_fails))
                self.assertEqual(publish.call_count,1 if audit_fails else 2)
                self.assertIn('audit_representation_diagnosis.py',str(audit.call_args[0][0]))
                self.assertIn('f'*40,audit.call_args[0][0])

    def test_publish_only_retries_failed_snapshot_and_audits_successful_commit(self):
        with tempfile.TemporaryDirectory(dir=runner.CODE/'tmp') as temp:
            repo = Path(temp)
            output = repo/'outputs'/launcher.OUTPUT
            output.mkdir(parents=True)
            runner.raw.write(output/'status.json',{'status':'completed'})
            runner.raw.write(output/'final_verification.json',{'passed':True})
            args = SimpleNamespace(repo=repo,data_root=None,publish_remote='origin',publish_only=True)
            calls = []
            def run(command, **kwargs):
                calls.append(command)
                if len(calls) == 1:
                    kwargs['stdout'].write(b'first upload failed\n')
                    return SimpleNamespace(returncode=1)
                if 'audit_representation_diagnosis.py' in Path(command[2]).name:
                    self.assertIn('f'*40,command)
                    return SimpleNamespace(returncode=0)
                kwargs['stdout'].write(json.dumps({'status':'uploaded','commit':'f'*40}).encode()+b'\n')
                return SimpleNamespace(returncode=0)
            with patch.object(launcher.subprocess,'Popen',side_effect=AssertionError('Reran diagnosis')), \
                 patch.object(launcher,'lfs_environment',return_value={'PATH':''}), \
                 patch.object(launcher.subprocess,'run',side_effect=run):
                self.assertEqual(launcher.launch(args),0)
            self.assertEqual(len(calls),4)
            self.assertEqual(runner.raw.read(repo/'tmp'/(launcher.OUTPUT+'.launcher_exit.json'))['exit_code'],0)

    def test_analysis_round_trip_from_tensor_cache_writes_finite_json_and_protocol(self):
        batch = Batch.from_data_list(self.graphs)
        layout = runner.temporal.topology(batch,torch.device('cpu'))
        _,originals = diagnosis.capture(self.model,batch,layout)
        train = [{**r,'sample_id':'train'+r['sample_id']} for r in originals]
        queries,pairs,profiles = [],[],[]
        for i in range(72):
            label = 0 if i%2==0 else 2
            ids = ['error'+str(i),'control'+str(i)]
            for sid in ids:
                r = originals[label]
                queries.append({**r,'sample_id':sid})
            pairs.append({'error_id':ids[0],'control_id':ids[1],'label':label,'matching_distance':[0,0,0],
                          'exact_packet_and_longest_segment':True})
        monitor = [{**r,'sample_id':'monitor'+r['sample_id']} for r in originals]
        queries.extend(monitor)
        for r in train+queries:
            profiles.append({'sample_id':r['sample_id'],'flow':{'nodes':1},'packet_count':len(r['features']['input.packet']),
                             'payload_all_zero_nodes':None})
        cache = {'train':train,'queries':queries,'pairs':pairs,'input_profiles':profiles,
                 'monitor_ids':[r['sample_id'] for r in monitor]}
        settings = {**self.settings,'reference_per_class':1,'neighbors':[1,3],'primary_neighbors':3}
        with tempfile.TemporaryDirectory(dir=runner.CODE/'tmp') as temp:
            output = Path(temp)
            runner.temporal.training.transaction.atomic_save(output/'cache.pt',cache)
            loaded = torch.load(output/'cache.pt',map_location='cpu',weights_only=True)
            with patch.object(torch.optim,'Adam',side_effect=AssertionError('Unexpected optimizer')):
                runner.save_analysis(output,loaded,settings)
            summary = json.loads((output/'summary.json').read_text(encoding='utf8'))
            self.assertEqual(summary['matched_pairs'],72)
            self.assertEqual(summary['new_optimizer_updates'],0)
            self.assertEqual(len(summary['all_classes_monitor']),8)
            self.assertTrue((output/'report.md').is_file())
            protocol = json.loads((output/'next_50_epoch_protocol.json').read_text(encoding='utf8'))
            self.assertFalse(protocol['automatic_training'])
            self.assertEqual(protocol['diagnostic_summary_sha256'],runner.raw.sha(output/'summary.json'))


if __name__=='__main__':
    unittest.main()
