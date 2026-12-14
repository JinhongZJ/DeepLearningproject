"""Small tests of the report methods, without downloading HGB or full training."""
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from order_project.data.synthetic import make_common_state_toy
from order_project.data.io import load_response_npz, save_npz, validate_responses
from order_project.representations import make_features
from order_project.experiment import run_architecture_suite
from order_project.models.budget import BudgetOrderClassifier, copy_matched_initialization
from order_project.graph.selection import rank_pairs, select_budget
from order_project.graph.operators import row_normalize
from order_project.training.loop import standardize
from order_project.evaluation.metrics import classification_metrics


class CourseProjectTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.config = json.loads((ROOT / 'configs/smoke.json').read_text())
        cls.data = make_common_state_toy(cls.config, 0)

    def test_representation_shapes(self):
        f = make_features(self.data, 0)
        self.assertEqual(len(f), 7)
        self.assertEqual(f['additive'].shape, (120, 36))
        self.assertEqual(f['nested'].shape, (120, 72))
        np.testing.assert_array_equal(f['nested'], f['stc'])

    def test_npz_roundtrip_and_split_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'toy.npz'
            save_npz(path, self.data)
            reloaded = load_response_npz(path)
            np.testing.assert_array_equal(reloaded['Y'], self.data['Y'])
        bad = {**self.data, 'val_idx': self.data['train_idx'][:3]}
        with self.assertRaises(ValueError):
            validate_responses(bad)

    def test_train_only_standardization(self):
        train = np.asarray([[0., 2.], [2., 2.]])
        val = np.asarray([[100., 200.]])
        a, b = standardize(train, val)
        np.testing.assert_allclose(a[:,0].mean(), 0.)
        np.testing.assert_allclose(b, [[99.,198.]])

    def test_multiclass_and_multilabel_metrics(self):
        self.assertEqual(classification_metrics(torch.tensor([[5.,-5.],[-5.,5.]]),
                                               torch.tensor([0,1]))['macro_f1'], 1.)
        self.assertEqual(classification_metrics(torch.tensor([[5.,-5.],[-5.,5.]]),
                                               torch.tensor([[1.,0.],[0.,1.]]))['macro_f1'], 1.)

    def test_sparse_budget_model_and_matched_initialization(self):
        shifts = [row_normalize(torch.rand(8,8)).to_sparse() for _ in range(3)]
        x = torch.rand(8,4)
        ranked, scores = rank_pairs(shifts, x)
        self.assertEqual(len(scores), 3)
        full = BudgetOrderClassifier(4,5,2,3,ranked)
        budget = BudgetOrderClassifier(4,5,2,3,select_budget(ranked,1))
        copy_matched_initialization(budget,full)
        self.assertEqual(full.filter.ordered_terms,6)
        self.assertEqual(budget.filter.ordered_terms,4)
        self.assertEqual(tuple(budget(x,shifts).shape),(8,2))
        budget(x,shifts).sum().backward()
        self.assertIsNotNone(budget.filter.symmetric_weight.grad)

    def test_toy_training_determinism(self):
        first = run_architecture_suite(self.data,self.config,0)
        second = run_architecture_suite(self.data,self.config,0)
        self.assertEqual(first,second)
        self.assertEqual(len(first),7)

    def test_historical_results(self):
        spec = importlib.util.spec_from_file_location('validate_archive',ROOT/'scripts/validate_archive.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.assertEqual(module.verify(ROOT/'results/history')['status'],'passed')


if __name__ == '__main__':
    unittest.main()
