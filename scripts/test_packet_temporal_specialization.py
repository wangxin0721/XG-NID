"""Synthetic-graph tests for real segments, causal neighbors, matched controls and recovery."""
from collections import namedtuple
from contextlib import redirect_stdout
from copy import deepcopy
import gzip
import hashlib
import io
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F
from torch_geometric.data import Batch
from torch_geometric.data.data import BaseData

import packet_temporal_experiment as exp
import run_packet_temporal_specialization as run
import audit_packet_temporal_specialization as auditor
import launch_packet_temporal_specialization as launcher
import restart_packet_temporal_preflight as restart
from test_packet_transition_readout import fixture
from test_flow_query_joint_packet2 import TinyGraphs
from xgnid.joint_transition_fusion import JointTransitionFusion
from xgnid.model import FLOW_TO_PACKET, PACKET_TO_FLOW, PACKET_TO_PACKET
from xgnid.packet_temporal_layout import layout_from_segments
from xgnid.packet_temporal_specialization import PacketTemporalBlock, PacketTemporalClassifier


def tiny_topology(lengths, sample_id='layout'):
    layout = layout_from_segments(sample_id,lengths)
    return exp.TemporalTopology(None,tuple(torch.from_numpy(x) for x in layout['ordered']),
        tuple(torch.from_numpy(x) for x in layout['shuffled']),tuple(torch.from_numpy(x) for x in layout['masks']),
        torch.from_numpy(layout['eligible']),[layout['coverage']])


def assert_tree(test, left, right):
    if isinstance(left,torch.Tensor):
        torch.testing.assert_close(left,right,rtol=0,atol=0)
    elif isinstance(left,dict):
        test.assertEqual(left.keys(),right.keys())
        for k in left:
            assert_tree(test,left[k],right[k])
    elif isinstance(left,(tuple,list)):
        test.assertEqual(type(left),type(right)); test.assertEqual(len(left),len(right))
        for a,b in zip(left,right):
            assert_tree(test,a,b)
    else:
        test.assertEqual(left,right)


class LayoutChecks(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)

    def test_causal_shuffle_preserves_count_identity_segment_and_is_nontrivial(self):
        lengths=[1,2,3,7]
        result=layout_from_segments('sample',lengths)
        starts=np.repeat(np.cumsum([0]+lengths[:-1]),lengths)
        stops=np.repeat(np.cumsum(lengths),lengths)
        target=np.arange(sum(lengths))
        for true,random,mask in zip(result['ordered'],result['shuffled'],result['masks']):
            np.testing.assert_array_equal(true[:,2],target)
            np.testing.assert_array_equal(random[:,2],target)
            self.assertTrue(bool(((random>=starts[:,None])&(random<stops[:,None])).all()))
            self.assertTrue(bool((random[:,:2][mask[:,:2]]<np.broadcast_to(target[:,None],random[:,:2].shape)[mask[:,:2]]).all()))
            for i in target:
                past=random[i,:2][mask[i,:2]]
                self.assertEqual(len(set(past.tolist())),len(past))
            np.testing.assert_array_equal((true!=random)&~mask,np.zeros_like(mask))
        cov=result['coverage']
        self.assertEqual(cov['valid_links'],9)
        self.assertEqual(cov['true_two_step_contexts'],6)
        self.assertEqual(cov['shuffled_nodes'],6)
        self.assertEqual(cov['unshufflable_context_nodes'],3)
        self.assertEqual(cov['singleton_segments'],1)
        self.assertEqual(cov['length2_unshufflable_segments'],1)

    def test_short_segments_have_no_false_shuffle_and_no_context_identity(self):
        topology=tiny_topology([1,2,1,2])
        self.assertEqual(topology.coverage[0]['shuffled_nodes'],0)
        for a,b in zip(topology.ordered,topology.shuffled):
            torch.testing.assert_close(a,b,rtol=0,atol=0)
        for mode in exp.ARMS:
            block=PacketTemporalBlock(mode)
            with torch.no_grad():
                block.output.weight.normal_(0,.1); block.output.bias.fill_(.3)
            nodes=torch.randn(6,64)
            out=block(nodes,topology)
            torch.testing.assert_close(out[~topology.eligible],nodes[~topology.eligible],rtol=0,atol=0)

    def test_layout_uses_local_seed_and_does_not_change_global_rng(self):
        np.random.seed(95)
        before=np.random.get_state()
        a=layout_from_segments('same',[10,4])
        after=np.random.get_state()
        self.assertEqual(before[0],after[0]); np.testing.assert_array_equal(before[1],after[1]); self.assertEqual(before[2:],after[2:])
        np.random.rand(50)
        self.assertEqual(a['coverage'],layout_from_segments('same',[10,4])['coverage'])
        self.assertNotEqual(a['coverage']['mapping_sha256'],layout_from_segments('different',[10,4])['coverage']['mapping_sha256'])

    def test_ordered_gather_is_equivalent_to_two_left_padded_convolutions(self):
        lengths=[1,2,3,8]
        top=tiny_topology(lengths)
        block=PacketTemporalBlock('P2').double()
        with torch.no_grad():
            block.output.weight.normal_(0,.1); block.output.bias.normal_(0,.1)
        nodes=torch.randn(sum(lengths),64,dtype=torch.double)
        expected=[]; offset=0
        for length in lengths:
            part=nodes[offset:offset+length]
            x=part.t().unsqueeze(0)
            h=F.relu(block.first(F.pad(x,(2,0))))
            h=F.relu(block.second(F.pad(h,(4,0))))
            delta=block.output(h.squeeze(0).t())
            delta=delta*(torch.arange(length)>0)[:,None]
            expected.append(part+delta)
            offset+=length
        torch.testing.assert_close(block(nodes,top),torch.cat(expected),rtol=1e-12,atol=1e-12)

    def test_future_and_other_segments_do_not_change_temporal_output(self):
        top=tiny_topology([6,5])
        nodes=torch.randn(11,64)
        for mode in ('P2','P3'):
            block=PacketTemporalBlock(mode)
            with torch.no_grad():
                block.output.weight.normal_(0,.1)
            out=block(nodes,top)
            changed=nodes.clone(); changed[4:]+=100
            torch.testing.assert_close(out[:4],block(changed,top)[:4],rtol=0,atol=0)
            changed=nodes.clone(); changed[:6]-=100
            torch.testing.assert_close(out[6:],block(changed,top)[6:],rtol=0,atol=0)

    def test_pointwise_control_ignores_neighbors_and_all_parameters_are_effective(self):
        top=tiny_topology([12])
        block=PacketTemporalBlock('P1')
        with torch.no_grad():
            block.output.weight.normal_(0,.1)
            block.first.bias.fill_(1.); block.second.bias.fill_(1.)
        nodes=torch.randn(12,64)*.01
        out=block(nodes,top)
        changed=nodes.clone(); changed[8:]+=100
        torch.testing.assert_close(out[:8],block(changed,top)[:8],rtol=0,atol=0)
        out[1:].square().sum().backward()
        self.assertEqual(sum(p.numel() for p in block.parameters()),4960)
        self.assertTrue(all(p.grad is not None and bool(p.grad.ne(0).any()) for p in block.parameters()))

    def test_common_initial_tensors_and_identity(self):
        top=tiny_topology([7,2])
        nodes=torch.randn(9,64)
        blocks={n:PacketTemporalBlock(n) for n in exp.ARMS}
        for block in blocks.values():
            self.assertEqual(sum(p.numel() for p in block.parameters()),4960)
            assert_tree(self,blocks['P1'].state_dict(),block.state_dict())
            torch.testing.assert_close(block(nodes,top),nodes,rtol=0,atol=0)

    def test_shuffled_sources_change_learned_output_and_P2_has_seven_node_receptive_field(self):
        top=tiny_topology([12])
        p2,p3=PacketTemporalBlock('P2'),PacketTemporalBlock('P3')
        with torch.no_grad():
            p2.output.weight.normal_(0,.1)
        p3.load_state_dict(p2.state_dict())
        nodes=torch.randn(12,64)
        self.assertFalse(torch.allclose(p2(nodes,top)[2:],p3(nodes,top)[2:],rtol=1e-8,atol=1e-8))
        changed=nodes.clone();changed[:5]+=100
        torch.testing.assert_close(p2(nodes,top)[11],p2(changed,top)[11],rtol=0,atol=0)


class GraphChecks(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        self.device=torch.device('cpu')
        self.source,original=fixture()
        self.graphs={}
        self.rows={}
        for part in ('train','val'):
            graphs=[]
            for label,count in enumerate((1,2,3,4,5,7,9,10)):
                graph=original[label].clone()
                graph.sample_id=part+'-'+str(label)
                graph['flow'].x=torch.randn(1,82)
                graph['packet'].x=torch.randn(count,1500)
                contain=torch.stack((torch.zeros(count,dtype=torch.long),torch.arange(count)))
                attrs=torch.zeros(count,4); attrs[:,0]=torch.arange(count)%2; attrs[:,3]=torch.arange(count)*10
                graph[FLOW_TO_PACKET].edge_index=contain; graph[FLOW_TO_PACKET].edge_attr=attrs
                graph[PACKET_TO_FLOW].edge_index=contain.flip(0); graph[PACKET_TO_FLOW].edge_attr=attrs
                src=torch.arange(max(count-1,0)); dst=src+1
                links=torch.stack((torch.cat((src,dst)),torch.cat((dst,src))))
                graph[PACKET_TO_PACKET].edge_index=links
                graph[PACKET_TO_PACKET].edge_attr=torch.ones(links.shape[1],1)
                graph.y=torch.tensor([label])
                graphs.append(graph)
            self.graphs[part]=graphs
            self.rows[part]=[{'sample_id':g.sample_id,'label':int(g.y),'partition':part} for g in graphs]
        self.data=TinyGraphs(self.graphs['train']+self.graphs['val'])
        run.parent.frozen.independent.freeze_c(self.source)
        self.ordered=JointTransitionFusion(self.source.fusion,'joint_ordered',42).requires_grad_(False).eval()
        with torch.no_grad():
            self.source.cross_layer.weight[:,:64].normal_(0,.01)
            self.source.packet_pool.query.weight.normal_(0,.01)
            self.ordered.readout.output.weight.normal_(0,.01)
        self.settings={**run.raw.read(run.CONFIG),'workers':0,'eval_batch_size':4,'batch_size':8,
                       'training_samples':8,'validation_samples':8,'diagnostic_samples_per_class':1,
                       'updates_per_epoch':1,'updates_per_arm':50,'total_updates':150}

    def models(self):
        return exp.make_models(self.source,self.ordered,self.settings,self.device)

    def test_initialization_equality_is_checked_before_device_transfer(self):
        comparisons, transfers = [], []
        equal = torch.equal

        def compare(left, right):
            self.assertFalse(transfers, 'Initialization compared after model transfer')
            self.assertEqual(left.device.type, 'cpu')
            self.assertEqual(left.device, right.device)
            comparisons.append(equal(left, right))
            return comparisons[-1]

        def transfer(model, device):
            self.assertEqual(device.type, 'cuda')
            transfers.append(model.arm)
            return model

        with patch.object(exp.torch, 'equal', compare), patch.object(PacketTemporalClassifier, 'to', transfer):
            exp.make_models(self.source, self.ordered, self.settings, torch.device('cuda'))
        self.assertTrue(comparisons and all(comparisons))
        self.assertCountEqual(transfers, ('P0', *exp.ARMS))

    def test_real_missing_links_split_segments_and_two_links_do_not_imply_continuity(self):
        graph=self.graphs['train'][3].clone()  # Four packets.
        edges=graph[PACKET_TO_PACKET].edge_index
        keep=~((edges[0]==1)&(edges[1]==2))
        graph[PACKET_TO_PACKET].edge_index=edges[:,keep]
        graph[PACKET_TO_PACKET].edge_attr=graph[PACKET_TO_PACKET].edge_attr[keep]
        top=exp.topology(Batch.from_data_list([graph,self.graphs['train'][1]]),self.device)
        self.assertEqual(top.coverage[0]['segment_lengths'],[2,2])
        self.assertEqual(top.coverage[0]['valid_links'],2)
        self.assertEqual(top.coverage[0]['true_two_step_contexts'],0)
        self.assertEqual(top.coverage[0]['shuffled_nodes'],0)
        graph=self.graphs['train'][7].clone()
        edges=graph[PACKET_TO_PACKET].edge_index
        keep=~(((edges[0]==2)&(edges[1]==3))|((edges[0]==6)&(edges[1]==7)))
        graph[PACKET_TO_PACKET].edge_index=edges[:,keep]
        graph[PACKET_TO_PACKET].edge_attr=graph[PACKET_TO_PACKET].edge_attr[keep]
        self.assertEqual(exp.topology(Batch.from_data_list([graph]),self.device).coverage[0]['segment_lengths'],[3,4,3])

    def test_coverage_mapping_is_independent_of_batch_order_and_offset(self):
        a=exp.topology(Batch.from_data_list(self.graphs['train']),self.device)
        b=exp.topology(Batch.from_data_list(list(reversed(self.graphs['train']))),self.device)
        self.assertEqual({r['sample_id']:r for r in a.coverage},{r['sample_id']:r for r in b.coverage})

    def test_invalid_metadata_and_duplicate_links_break_the_chain(self):
        graph=self.graphs['train'][4].clone()
        edges=graph[PACKET_TO_PACKET].edge_index
        repeated=edges[:,(edges[0]==1)&(edges[1]==2)]
        graph[PACKET_TO_PACKET].edge_index=torch.cat((edges,repeated),1)
        graph[PACKET_TO_PACKET].edge_attr=torch.ones(graph[PACKET_TO_PACKET].edge_index.shape[1],1)
        self.assertEqual(exp.topology(Batch.from_data_list([graph]),self.device).coverage[0]['segment_lengths'],[2,3])
        graph=self.graphs['train'][4].clone()
        graph[FLOW_TO_PACKET].edge_attr[2,0]=9
        self.assertEqual(exp.topology(Batch.from_data_list([graph]),self.device).coverage[0]['segment_lengths'],[2,1,2])

    def test_epoch0_matches_learned_Ordered_and_graph_is_unchanged(self):
        batch=Batch.from_data_list(self.graphs['train'])
        edge_copy={r:(batch[r].edge_index.clone(),batch[r].edge_attr.clone()) for r in (FLOW_TO_PACKET,PACKET_TO_FLOW,PACKET_TO_PACKET)}
        links=exp.topology(batch,self.device)
        features,_=run.parent.frozen.encode(self.source,batch,self.device)
        models,reference=self.models()
        expected=self.ordered(features)[0]
        for m in (reference,*models.values()):
            torch.testing.assert_close(m(batch,links),expected,rtol=0,atol=0)
        for r,(indices,attrs) in edge_copy.items():
            torch.testing.assert_close(batch[r].edge_index,indices,rtol=0,atol=0)
            torch.testing.assert_close(batch[r].edge_attr,attrs,rtol=0,atol=0)
        self.assertTrue(all(not p.requires_grad for p in reference.parameters()))

    def test_gradient_probe_freezes_originals_and_keeps_frozen_GNN_path(self):
        models,reference=self.models()
        before={n:run.raw.state_digest(m.state_dict()) for n,m in models.items()}
        with tempfile.TemporaryDirectory(dir=run.raw.ROOT/'tmp') as tmp:
            exp.gradient_probe(models,reference,self.data,self.rows['train'],self.settings,self.device,Path(tmp))
            receipt=run.raw.read(Path(tmp)/'gradient_probe.json')
            self.assertTrue(receipt['passed'])
            for arm in exp.ARMS:
                self.assertGreater(receipt['arms'][arm]['steps'][1]['gradient_norms']['first.weight'],0)
        self.assertEqual(before,{n:run.raw.state_digest(m.state_dict()) for n,m in models.items()})

    def test_CPU_chronology_precedes_device_transfer(self):
        transferred=set(); move=BaseData.to; chronological=exp.training.transaction.original.chronological_edges
        def mark(batch,*args,**kwargs):
            transferred.add(id(batch)); return move(batch,*args,**kwargs)
        def guard(batch):
            if id(batch) in transferred: raise TypeError('CPU chronology after device transfer')
            return chronological(batch)
        with tempfile.TemporaryDirectory(dir=run.raw.ROOT/'tmp') as tmp,patch.object(BaseData,'to',mark), \
             patch.object(exp.training.transaction.original,'chronological_edges',guard):
            models,reference=self.models()
            exp.gradient_probe(models,reference,self.data,self.rows['train'],self.settings,self.device,Path(tmp))

    @unittest.skipUnless(torch.cuda.is_available(),'CUDA unavailable locally')
    def test_actual_CUDA_probe(self):
        device=torch.device('cuda:0')
        models,reference=exp.make_models(self.source.to(device),self.ordered.to(device),self.settings,device)
        with tempfile.TemporaryDirectory(dir=run.raw.ROOT/'tmp') as tmp:
            exp.gradient_probe(models,reference,self.data,self.rows['train'],self.settings,device,Path(tmp))

    def test_protocol_budget_gate_and_class_protection(self):
        settings=run.raw.read(run.CONFIG)
        run.validate_settings(settings)
        self.assertEqual(settings['total_updates'],3*211*50)
        with self.assertRaises(ValueError): run.validate_settings({**settings,'epochs':200})
        best={n:{'macro_f1':.9,'per_class':{c:{'f1-score':.9} for c in settings['focus_classes']}}
              for n in ('P0',*exp.ARMS)}
        self.assertFalse(exp.decision(best,settings)['passed'])
        best['P2']['macro_f1']=.9006
        self.assertTrue(exp.decision(best,settings,50)['passed'])
        self.assertFalse(exp.decision(best,settings,100)['passed'])
        best['P2']['macro_f1']=.9012; best['P3']['macro_f1']=.9006
        self.assertTrue(exp.decision(best,settings,100)['passed'])
        best['P2']['per_class']['WebBased']['f1-score']=.896
        self.assertFalse(exp.decision(best,settings,50)['passed'])

    def test_partial_batch_rolls_back_and_resumes_exact_models_Adam_layout_rng(self):
        models,reference=self.models()
        settings={**self.settings,'epochs':2,'batch_size':3}
        initial={n:run.training.transaction.cpu_state(m) for n,m in models.items()}
        def measure(current,epoch):
            records=[]
            batch=Batch.from_data_list(self.graphs['val'])
            links=exp.topology(batch,self.device)
            with torch.no_grad():
                outputs={n:m.eval()(batch,links) for n,m in current.items()}
            for i,row in enumerate(self.rows['val']):
                records.append({'sample_id':row['sample_id'],'label':row['label'],
                                'predictions':{n:s.argmax(-1).tolist()[i] for n,s in outputs.items()}})
            return records,{n:run.training.metrics.metrics(records,n) for n in current}
        with tempfile.TemporaryDirectory(dir=run.raw.ROOT/'tmp') as tmp,redirect_stdout(io.StringIO()):
            root=Path(tmp)
            kwargs={'optimizer_fn':exp.optimizer,'evaluate_fn':measure,'topology_fn':exp.topology}
            run.raw.seed_all(73)
            full=run.training.fit(deepcopy(models),self.data,self.rows,settings,{},self.device,root/'full',**kwargs)
            run.raw.seed_all(73)
            run.training.fit(deepcopy(models),self.data,self.rows,settings,{},self.device,root/'resume',stop_after_updates=1,**kwargs)
            def fail(name,step):
                if name=='P2' and step==2: raise RuntimeError('half batch')
            with self.assertRaisesRegex(RuntimeError,'half batch'):
                run.training.fit(deepcopy(models),self.data,self.rows,settings,{},self.device,root/'resume',fault=fail,**kwargs)
            self.assertEqual(torch.load(root/'resume/recovery.pt',weights_only=True)['updates'],1)
            torch.rand(30); np.random.rand(30)
            resumed=run.training.fit(deepcopy(models),self.data,self.rows,settings,{},self.device,root/'resume',**kwargs)
            for key in ('models','optimizers','rng','sampler','history','loss_sums','best'):
                assert_tree(self,full[key],resumed[key])

    def test_full_50_epoch_synthetic_pipeline_and_independent_archive_checks(self):
        batch=Batch.from_data_list(self.graphs['val'])
        features,_=run.parent.frozen.encode(self.source,batch,self.device)
        gold=[{'sample_id':r['sample_id'],'label':r['label'],'prediction':p}
              for r,p in zip(self.rows['val'],self.ordered(features)[0].argmax(-1).tolist())]
        class SourceInputs:
            def rows(self,name): return gold
        references={'joint_ordered':self.ordered}
        before=run.parent.sources.locked.frozen_digests(self.source,references)
        manifest={'seeds':{'42':{'models':{'joint_ordered':{'validation_predictions_path':'gold'}}}}}
        reference_state=run.training.transaction.cpu_state(self.models()[1])
        with tempfile.TemporaryDirectory(dir=run.raw.ROOT/'tmp') as tmp,redirect_stdout(io.StringIO()):
            root=Path(tmp)
            protocol={'settings':self.settings,'test_access':False,'code_commit':'synthetic-run',
                      'validation_cohort_sha256':run.archive.canonical_sha([(r['sample_id'],r['label']) for r in gold])}
            def lock(*args):
                run.raw.write(root/'config.json',self.settings);run.raw.write(root/'protocol_lock.json',protocol)
                return self.settings,protocol,{}, {},SourceInputs(),manifest
            context=(root,self.source,references,self.data,self.rows,self.device,{}, {},{},before,{'test':0})
            with patch.object(run,'lock',lock),patch.object(run.parent.sources,'context',return_value=context):
                run.run(root,None,root)
                run.archive.verify_sealed(root)
                run.run(root,None,root)
            class Inputs:
                def json(self,name): return run.raw.read(root/name)
                def rows(self,name): return exp.read_rows(root/name)
                def tensor(self,name): return torch.load(root/name,map_location='cpu',weights_only=True)
            inputs=Inputs()
            with patch.object(run,'validate_settings'),patch.object(auditor,'locked_reference_state',return_value=reference_state):
                result=auditor.verify(inputs)
                self.assertTrue(result['passed'] and result['epoch0_best_last_weights_reloaded_and_originals_match_locked_source'])
                summary=run.raw.read(root/'summary.json')
                self.assertEqual(summary['models']['P2']['updates'],50)
                self.assertEqual(len(run.raw.read(root/'history.json')),51)
                for name in exp.ARMS:
                    self.assertTrue(all(v['absolute_l2']==0 for k,v in summary['models'][name]['last_validation']['parameter_delta'].items() if k!='adjustment'))
                bad=inputs.tensor('P3/last.pt')
                bad['state']['fusion.flow_projection.weight'][0,0]+=1
                torch.save(bad,root/'P3/last.pt')
                with self.assertRaisesRegex(ValueError,'Original parameters/BN'):
                    auditor.verify_weights(inputs,summary,self.settings)
            cov=inputs.rows('coverage/val.jsonl.gz');cov[0]['shuffled_nodes']+=1
            with self.assertRaisesRegex(ValueError,'Coverage/permutation'):
                auditor.verify_coverage(cov,self.settings)
            history=run.raw.read(root/'history.json');history[1]['validation']['P2']['nll']+=.1
            run.raw.write(root/'history.json',history)
            with patch.object(run,'validate_settings'),self.assertRaisesRegex(ValueError,'NLL'):
                auditor.verify(inputs)

    def test_launcher_keeps_failure_and_uploads_only_new_directory(self):
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory(dir=run.raw.ROOT/'tmp') as tmp:
            args=SimpleNamespace(repo=Path(tmp),resume='auto',data_root=None,lock_only=False,coverage_only=False,probe_only=False,publish_remote=None)
            child=SimpleNamespace(wait=lambda:7,poll=lambda:7)
            with patch.object(launcher,'lfs_environment',return_value={'PATH':''}),patch.object(launcher.subprocess,'Popen',return_value=child), \
                 patch.object(launcher.publisher,'publish_results',return_value=[0,0]) as publish, \
                 patch.object(launcher,'uploaded_commit',return_value='a'*40):
                self.assertEqual(launcher.launch(args),7)
                self.assertEqual(publish.call_args.kwargs['output_name'],run.OUTPUT)

    def write_failed_coverage(self, output):
        (output/'sources/seed42').mkdir(parents=True)
        (output/'publication').mkdir()
        source_protocol = {'code_commit': restart.FAILED_COMMIT}
        names = ('src/xgnid/packet_temporal_layout.py', 'scripts/run_packet_transition_readout.py',
                 'scripts/audit_packet_transitions.py', 'scripts/packet_temporal_experiment.py')
        hashes = {name: hashlib.sha256(subprocess.check_output(
            ['git', 'show', restart.FAILED_COMMIT+':'+name], cwd=run.raw.ROOT)).hexdigest() for name in names}
        protocol = {'code_commit': restart.FAILED_COMMIT, 'settings': self.settings,
                    'source_protocol_sha256': run.archive.canonical_sha(source_protocol),
                    'source_files_canonical_sha256': hashes}
        source_binding = {'protocol_sha256': protocol['source_protocol_sha256'], 'graph_root': 'locked_graphs',
                          'sample_identity_sha256': {part: run.archive.canonical_sha(
                              [(r['sample_id'], r['label']) for r in rows]) for part, rows in self.rows.items()}}
        binding = {**source_binding, 'temporal_protocol_sha256': run.archive.canonical_sha(protocol)}
        run.raw.write(output/'sources/protocol_lock.json', source_protocol)
        run.raw.write(output/'sources/seed42/provenance.json', source_binding)
        run.raw.write(output/'provenance.json', binding)
        run.raw.write(output/'protocol_lock.json', protocol)
        run.raw.write(output/'status.json', {'status': 'coverage', 'test_evaluated': False})
        run.raw.write(output/'publication/training_exit.json', {'exit_code': 1})
        run.raw.write(output/'failure.json', {'exception': 'cuda:0 and cpu at wrapper_CUDA__equal',
                                             'traceback': 'in make_models', 'test_evaluated': False})
        for part, rows in self.rows.items():
            exp.coverage_split(self.data, rows, self.settings, output, binding)
        return binding

    def test_failed_cuda_attempt_reuses_both_coverage_files_and_restart_is_idempotent(self):
        with tempfile.TemporaryDirectory(dir=run.raw.ROOT/'tmp') as tmp, redirect_stdout(io.StringIO()):
            output = Path(tmp)
            old = self.write_failed_coverage(output)
            originals = {name: (output/name).read_bytes() for name in restart.SAVED_PATHS}
            digests = {part: run.raw.sha(output/'coverage'/(part+'.jsonl.gz')) for part in ('train', 'val')}
            revision = 'a'*40
            previous = restart.prepare_restart(output, self.settings, revision)
            self.assertEqual(previous, old)
            backup = output/'previous_attempts'/restart.FAILED_COMMIT[:12]
            for name, payload in originals.items():
                self.assertEqual((backup/name).read_bytes(), payload)
            self.assertTrue(all(not (output/name).exists() for name in restart.REPLACED_PATHS))
            run.raw.write(output/'protocol_lock.json', {'code_commit': revision})
            new = {**old, 'protocol_sha256': 'new-source', 'temporal_protocol_sha256': 'new-temporal'}
            with patch.object(exp, 'DataLoader', side_effect=AssertionError('Cached graphs must not be rescanned')):
                for part, rows in self.rows.items():
                    records = exp.coverage_split(self.data, rows, self.settings, output, new, previous)
                    self.assertEqual(len(records), len(rows))
                    self.assertEqual(run.raw.sha(output/'coverage'/(part+'.jsonl.gz')), digests[part])
                    self.assertEqual(run.raw.read(output/'coverage'/(part+'_receipt.json'))['binding']['source'], new)
                    self.assertEqual(exp.coverage_split(self.data, rows, self.settings, output, new, previous), records)
            (output/'recovery.pt').write_bytes(b'new revision has training progress')
            self.assertEqual(restart.prepare_restart(output, self.settings, revision), old)
            self.assertEqual(run.raw.read(output/'protocol_lock.json')['code_commit'], revision)
            self.assertEqual((output/'recovery.pt').read_bytes(), b'new revision has training progress')

    def test_restart_rejects_training_progress_and_tampered_coverage(self):
        for changed in ('recovery.pt', 'coverage/val.jsonl.gz'):
            with self.subTest(changed=changed), tempfile.TemporaryDirectory(dir=run.raw.ROOT/'tmp') as tmp, redirect_stdout(io.StringIO()):
                output = Path(tmp)
                self.write_failed_coverage(output)
                (output/changed).write_bytes(b'changed')
                with self.assertRaisesRegex(ValueError, 'progress exists|receipt or payload differs'):
                    restart.prepare_restart(output, self.settings, 'a'*40)
                self.assertEqual(run.raw.read(output/'protocol_lock.json')['code_commit'], restart.FAILED_COMMIT)


if __name__ == '__main__':
    unittest.main()
