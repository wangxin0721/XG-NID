"""Check packed sample isolation and a real three-arm resume on a tiny CPU cohort."""
from pathlib import Path
import tempfile
import unittest

import torch

import run_class_query_screen as run
from class_query_screen_cache import PackedCache
from xgnid.class_query_preflight import ARMS, TOKEN_WIDTH


class Checks(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.device = torch.device('cpu')
        self.settings = {**run.raw.read(run.CONFIG), 'epochs':2,'training_samples':9,'batch_size':4,'eval_batch_size':4,
                         'updates_per_epoch':2,'updates_per_arm':4,'total_updates':12}
        g = torch.Generator().manual_seed(29)
        n = 9
        self.cache = PackedCache({'ids':[str(i) for i in range(n)],'labels':torch.arange(n)%8,
            'lengths':torch.tensor([0,3,1,0,4,1,3,1,2]),'ordered':torch.randn(n,8,generator=g).log_softmax(1),
            'flow':torch.randn(n,8,generator=g),'candidates':torch.tensor([[0,2]]*n),
            'tokens':torch.randn(15,TOKEN_WIDTH,generator=g)})

    def test_packing_reorders_without_sharing_tokens(self):
        inputs,labels = self.cache.batch([4,0,2,4],self.device)
        ordered,flow,candidates,tokens,groups,lengths,valid = inputs
        self.assertEqual(labels.tolist(),[4,0,2,4])
        self.assertEqual(lengths.tolist(),[4,0,1,4])
        self.assertEqual(groups.tolist(),[0,0,0,0,2,3,3,3,3])
        torch.testing.assert_close(tokens,torch.cat((self.cache.tokens[4:8],self.cache.tokens[3:4],self.cache.tokens[4:8])))
        self.assertEqual(valid.tolist(),[True,False,True,True])

    def test_three_arms_resumed_training_and_window_reporting(self):
        models = run.make_models(self.settings,self.device)
        initial = {n:run.raw.state_digest(m.state_dict()) for n,m in models.items()}
        gold = self.cache.ordered.clone()
        with tempfile.TemporaryDirectory(dir=run.CODE/'tmp') as temp:
            output = Path(temp)
            def observe(arms,epoch):
                rows = run.evaluate(arms,self.cache,self.settings,self.device,zero=epoch==0)
                return {n:[r['predictions'][n] for r in rows] for n in ARMS},{n:run.measurement(rows,n) for n in run.NAMES}

            options = {'optimizer_fn':run.optimizer,'evaluate_epoch':observe}
            binding = {'fixture':True}
            run.training.fit(models,self.cache,self.settings,binding,self.device,output,run.loss_fn,
                             stop_after_updates=1,**options)
            models = run.make_models(self.settings,self.device)
            state = run.training.fit(models,self.cache,self.settings,binding,self.device,output,run.loss_fn,**options)
            run.verify_budget(state,self.settings)
            self.assertEqual(state['updates'],4)
            for n in ARMS:
                self.assertNotEqual(run.raw.state_digest(state['models'][n]),initial[n])
                models[n].load_state_dict(state['best'][n]['state'])
            rows = run.evaluate(models,self.cache,self.settings,self.device)
            for row in rows:
                if row['valid_windows']==0:
                    self.assertEqual(len(set(row['predictions'].values())),1)
            p1 = {'per_class':run.measurement(rows,'Ordered')['per_class'],'macro_f1':.98,'epoch':49}
            summary = run.summarize(rows,{'Ordered':0,**{n:state['best'][n]['epoch'] for n in ARMS}},
                                    {'fixture_cohort':{'0','4'}},p1,self.settings)
            self.assertEqual({k:v['samples'] for k,v in summary['comparisons']['Q2-Q1']['by_window_count'].items()},
                             {'zero':2,'one':3,'multiple':4})
            torch.testing.assert_close(self.cache.ordered,gold,rtol=0,atol=0)


if __name__=='__main__':
    unittest.main()
