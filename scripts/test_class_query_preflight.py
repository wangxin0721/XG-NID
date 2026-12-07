"""Probe real-field extraction, valid windows and label-free Q-arm boundaries."""
import unittest

import torch
from torch import nn
from torch_geometric.data import Batch

import run_class_query_preflight as run
from test_packet_transition_readout import fixture
from xgnid.class_query_preflight import ARMS, validate_transitions, window_tokens
from xgnid.joint_transition_fusion import JointTransitionFusion
from xgnid.model import PACKET_TO_PACKET
from xgnid.packet_temporal_specialization import PacketTemporalClassifier


class Checks(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.cpu = torch.device('cpu')

    def test_raw_fields_and_unchanged_forward(self):
        source,graphs = fixture()
        graphs[1][PACKET_TO_PACKET].edge_attr.fill_(0.)
        batch = Batch.from_data_list(graphs)
        readout = JointTransitionFusion(source.fusion,'joint_ordered',42).eval()
        model = PacketTemporalClassifier(source,readout,'P0').requires_grad_(False).eval()
        teacher = nn.Linear(32,8).requires_grad_(False).eval()
        before = run.raw.state_digest(model.state_dict())
        ordered,flow,candidates,nodes,layout = run.extract_batch(batch,model,teacher,self.cpu)
        profiles = run.profiles_from_layout(layout)
        self.assertEqual(profiles[0]['one_step'],0)
        self.assertEqual(profiles[1]['one_step'],2)
        self.assertEqual(profiles[1]['two_step'],1)
        self.assertEqual(profiles[1]['unknown_metadata_counts']['time'],2)
        self.assertEqual(profiles[1]['unknown_metadata_counts']['source_payload'],1)
        self.assertEqual(layout.values[0,0].item(),0)
        self.assertFalse(layout.known[0,0].item())
        tok,_,_ = window_tokens(nodes,layout)
        self.assertEqual(tok[0,68].item(),0)
        self.assertEqual(tok[0,71].item(),0)
        result = run.check_zero(run.make_arms(self.cpu),ordered,flow,candidates,nodes,layout,supplement=True)
        self.assertEqual(result,dict.fromkeys(ARMS,ordered.argmax(1).tolist()))
        self.assertEqual(run.raw.state_digest(model.state_dict()),before)

    def test_gap_and_sample_boundaries(self):
        layout = run.archived_layout(([2,2],[3],[1]))
        groups = validate_transitions(layout)
        self.assertEqual(layout.two_left.tolist(),[2])
        self.assertEqual(groups.tolist(),[0,0,1,1])
        with self.assertRaisesRegex(ValueError,'gap or a sample'):
            validate_transitions(layout._replace(two_left=torch.tensor([0,2])))
        with self.assertRaisesRegex(ValueError,'crosses a sample'):
            validate_transitions(layout._replace(src=torch.tensor([0,3,4,5]),dst=torch.tensor([1,4,5,6])))

    def test_only_q2_retrieval_depends_on_classes_and_all_arms_bypass_empty(self):
        models = run.make_arms(self.cpu)
        layout = run.archived_layout(([4],[1],[]))
        g = torch.Generator().manual_seed(710)
        nodes = torch.randn(5,64,generator=g)
        token,groups,lengths = window_tokens(nodes,layout)
        candidates = torch.tensor([[0,2],[1,3],[6,7]])
        different = torch.tensor([[4,6],[0,3],[6,7]])
        for arm in ('Q1','Q2'):
            m = models[arm]
            _,original = m.retrieve(candidates,token,groups,lengths)
            _,edited = m.retrieve(different,token,groups,lengths)
            self.assertEqual(torch.equal(original,edited),arm=='Q1')
        ordered = torch.randn(3,8,generator=g)
        flow = torch.randn(3,8,generator=g)
        for m in models.values():
            # A nonzero head must still preserve scores for samples with no usable edge.
            with torch.no_grad():
                m.correction[-1].bias.fill_(.5)
                result = m(ordered,flow,candidates,token,groups,lengths,layout.lengths>0)
            torch.testing.assert_close(result[1:],ordered[1:],rtol=0,atol=0)
            self.assertFalse(torch.equal(result[0],ordered[0]))


if __name__=='__main__':
    unittest.main()
