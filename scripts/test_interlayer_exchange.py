"""Exercise Ordered equivalence, empty inputs and actual paired updates on CPU."""
import json
from pathlib import Path
import tempfile
import unittest

import torch
from torch_geometric.data import Batch

import run_interlayer_exchange as run
from audit_interlayer_exchange import verify_metric, verify_records
from audit_packet_temporal_specialization import locked_reference_state
from test_flow_query_joint_packet2 import TinyGraphs
from test_packet_transition_readout import fixture
from xgnid.joint_transition_fusion import JointTransitionFusion


class Checks(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.device = torch.device('cpu')
        self.settings = run.raw.read(run.CONFIG)
        self.source, self.graphs = fixture()
        self.ordered = JointTransitionFusion(self.source.fusion,'joint_ordered',42).requires_grad_(False).eval()
        root = run.CODE/'tmp/packet-temporal-source-lock-check'
        if (root/'sources/source_lock.json').exists():
            class Inputs:
                def data(self,name):
                    return (root/name).read_bytes()
                def json(self,name):
                    return json.loads(self.data(name))
            original = locked_reference_state(Inputs())
            base_names = ('flow_encoder','packet_encoder','cross_layer','packet_pool')
            base = {k:v for k,v in original.items() if k.split('.')[0] in base_names}
            self.source.load_state_dict({**self.source.state_dict(),**base})
            for name in ('fusion','readout'):
                getattr(self.ordered,name).load_state_dict({k.split('.',1)[1]:v for k,v in original.items()
                                                          if k.startswith(name+'.')})
            self.source_state = run.raw.state_digest(original)
        else:
            self.source_state = None
        self.models,self.reference,self.trainable = run.make_models(self.source,self.ordered,self.device,self.settings)

    def test_zero_forward_and_empty_graph(self):
        run.validate_settings(self.settings)
        if self.source_state:
            self.assertEqual(run.raw.state_digest(self.reference.state_dict()),self.source_state)
        self.assertTrue(run.check_exchange_boundaries(self.device)['sample_isolation'])
        empty = self.graphs[0].clone()
        empty['packet'].x = empty['packet'].x[:0]
        for edge in empty.edge_types:
            empty[edge].edge_index = empty[edge].edge_index[:,:0]
            empty[edge].edge_attr = empty[edge].edge_attr[:0]
        with torch.no_grad():
            for graphs in ([empty], [empty,*self.graphs], self.graphs):
                batch = Batch.from_data_list(graphs)
                links = run.training.topology(batch,self.device)
                gold = self.reference(batch,links)
                self.assertTrue(torch.isfinite(gold).all().item())
                for name,model in self.models.items():
                    torch.testing.assert_close(model(batch,links),gold,rtol=0,atol=0,msg=name)

    def test_layer_position_and_gradients(self):
        batch = Batch.from_data_list(self.graphs)
        links = run.training.topology(batch,self.device)
        arrivals = {}
        for name in ('C0','C2','C3'):
            model = self.models[name]
            if model.exchange is not None:
                with torch.no_grad():
                    for output in (model.exchange.flow_output,model.exchange.packet_output):
                        output.weight.fill_(.08)
                        output.bias.fill_(.04)
            arrival = {}
            handles = []
            for branch in ('flow','packet'):
                enc = getattr(model,branch+'_encoder')
                handles.append(enc.convs2.register_forward_pre_hook(
                    lambda m,args,key=branch:arrival.__setitem__(key,args[0][key].detach().clone())))
            loss = torch.nn.functional.nll_loss(model(batch,links),batch.y.flatten())
            loss.backward()
            for h in handles:
                h.remove()
            arrivals[name] = arrival
            if name != 'C0':
                self.assertGreater(float(model.exchange.condition.weight.grad.norm()),0.)
                self.assertGreater(float(model.exchange.value.weight.grad.norm()),0.)
            self.assertTrue(all(p.grad is None for p in model.parameters() if not p.requires_grad))
        for key in ('flow','packet'):
            torch.testing.assert_close(arrivals['C0'][key],arrivals['C2'][key],rtol=0,atol=0)
            self.assertFalse(torch.equal(arrivals['C0'][key],arrivals['C3'][key]))

        rows, graphs = [], []
        for i in range(6):
            for source_graph in self.graphs:
                g = source_graph.clone()
                g.sample_id = f'{i}:{source_graph.sample_id}'
                rows.append({'sample_id':g.sample_id,'label':int(g.y),'partition':'train'})
                graphs.append(g)
        models,reference,_ = run.make_models(self.source,self.ordered,self.device,self.settings)
        receipt = run.gradient_probe(models,reference,TinyGraphs(graphs),rows,self.device)
        self.assertTrue(all(r['bitwise_equal'] for r in receipt['source_score_comparison']['arms'].values()))
        self.assertEqual(receipt['optimizer_updates'],0)

    def test_fp32_score_comparison_accepts_roundoff_and_rejects_material_difference(self):
        original = torch.tensor([[-.02,-3.9]])
        near = torch.nextafter(original,torch.zeros_like(original))
        check = run.probe_score_comparison(near,original)
        self.assertTrue(check['passed'])
        self.assertFalse(check['bitwise_equal'])
        self.assertEqual(check['argmax_differences'],0)
        self.assertFalse(run.probe_score_comparison(near+.001,original)['passed'])
        self.assertFalse(run.probe_score_comparison(torch.full_like(original,float('nan')),original)['passed'])

    def test_four_arm_transaction_and_resume(self):
        settings = {**self.settings,'epochs':1,'batch_size':4,'workers':0,'eval_batch_size':4}
        data = TinyGraphs(self.graphs)
        rows = {part:[{'sample_id':g.sample_id,'label':int(g.y),'partition':part} for g in self.graphs]
                for part in ('train','val')}
        binding = {'test_fixture':True}
        fixed = {n:run.training.frozen_digest(m) for n,m in self.models.items()}
        initial = {n:run.transaction.cpu_state(m) for n,m in self.models.items()}
        with tempfile.TemporaryDirectory(dir=run.CODE/'tmp') as tmp:
            output = Path(tmp)
            def observe(models,epoch):
                return run.diagnostic.observe(models,self.reference,initial,data,rows,rows['train'],
                                              settings,self.device,output,epoch)
            first = run.training.fit(self.models,data,rows,settings,binding,self.device,output,
                                     optimizer_fn=run.optimizer,evaluate_fn=observe,stop_after_updates=1)
            self.assertEqual(first['updates'],1)
            models,_,_ = run.make_models(self.source,self.ordered,self.device,self.settings)
            result = run.training.fit(models,data,rows,settings,binding,self.device,output,
                                      optimizer_fn=run.optimizer,evaluate_fn=observe)
            self.assertEqual(result['updates'],2)
            self.assertEqual([r['epoch'] for r in result['history']],[0,1])
            self.assertTrue(all(run.training.frozen_digest(m)==fixed[n] for n,m in models.items()))
            self.assertTrue(all((output/n/'best.pt').is_file() for n in models))
            for opt in result['optimizers'].values():
                self.assertTrue(all(int(v['step'])==2 for v in opt['state'].values()))
            val_file = output/'observations/epoch_1/validation.jsonl.gz'
            records = run.overlap.gzip.decompress(val_file.read_bytes()).splitlines()
            records = [json.loads(line) for line in records]
            verify_records(records,[(r['sample_id'],r['label']) for r in rows['val']])
            for arm in run.ARMS:
                verify_metric(run.diagnostic.record_metrics(records,arm),result['history'][-1]['validation'][arm])
            summary = run.summarize(records,{}, {},settings,{'P1':97.951719,'T0':97.940761})
            self.assertFalse(summary['decision']['candidates']['C3']['promote'])

    def test_review_boundary_preserves_resume_trajectory_and_parent_history(self):
        data = TinyGraphs(self.graphs)
        rows = {part:[{'sample_id':g.sample_id,'label':int(g.y),'partition':part} for g in self.graphs]
                for part in ('train','val')}
        base = {**self.settings,'epochs':1,'training_samples':8,'updates_per_arm':2,'batch_size':4,'workers':0}
        extended = {**base,'epochs':2,'updates_per_arm':4}
        old_binding = {'source':'fixture','protocol_sha256':'old'}
        new_binding = {'source':'fixture','protocol_sha256':'review'}
        review = run.raw.read(run.extension.CONFIG)
        with tempfile.TemporaryDirectory(dir=run.CODE/'tmp') as tmp:
            root = Path(tmp)
            original = run.training.fit(self.models,data,rows,base,old_binding,self.device,root/'parent',
                                        optimizer_fn=run.optimizer)
            # Read the persisted snapshot to avoid aliasing in-memory optimizer states.
            parent_file = root/'parent/recovery.pt'
            parent_sha256 = run.raw.sha(parent_file)
            parent = torch.load(parent_file,map_location='cpu',weights_only=True)
            run.extension.check_boundary(parent,base,new_binding)
            with self.assertRaisesRegex(ValueError,'cohort differs'):
                run.extension.check_boundary(parent,base,{**new_binding,'source':'different'})
            resumed = root/'review'
            resumed.mkdir()
            run.extension.install_boundary(parent,resumed,extended,new_binding,review)
            models,_,_ = run.make_models(self.source,self.ordered,self.device,self.settings)
            final = run.training.fit(models,data,rows,extended,new_binding,self.device,resumed,optimizer_fn=run.optimizer)
            uninterrupted,_,_ = run.make_models(self.source,self.ordered,self.device,self.settings)
            direct = run.training.fit(uninterrupted,data,rows,extended,new_binding,self.device,root/'direct',optimizer_fn=run.optimizer)
            self.assertEqual(final['history'][:2],original['history'])
            self.assertEqual(final['updates'],4)
            self.assertEqual(final['history'][-1]['order_sha256'],direct['history'][-1]['order_sha256'])
            self.assertEqual(final['history'][-1]['train_nll'],direct['history'][-1]['train_nll'])
            for name in run.ARMS:
                self.assertEqual(run.raw.state_digest(final['models'][name]),run.raw.state_digest(direct['models'][name]))
                self.assertEqual(final['best'][name]['epoch'],direct['best'][name]['epoch'])
            self.assertEqual(run.raw.sha(parent_file),parent_sha256)


if __name__=='__main__':
    unittest.main()
