from copy import deepcopy
import json
from pathlib import Path
import random
import tempfile
import unittest

import torch

from circformer.config import DEFAULT_VOCABULARY, read_config, training_plan
from circformer.data import file_sha, pack, validate_record
from circformer.engine import evaluate, train
from circformer.firewall import audit, sequence_digest
from circformer.gates import rotation_gate
from circformer.losses import mask_tokens, rpf_bags, task_loss
from circformer.metrics import join_predictions, paired_intervals, report
from circformer.model import ModelConfig
from circformer.rotation import rotate_row
from circformer.tasks import CircFormer, observed_orfs


torch.set_num_threads(1)
FIXTURE = read_config(Path(__file__).resolve().parents[1] / 'configs/fixture.yaml')


def record(key, sequence, task='reporter', split='train', **fields):
    source = 'nonpathogenic_reporter' if task == 'reporter' else 'endogenous_eukaryotic'
    return dict(id=key, source_id='synthetic-fixture', scope=source, sequence_rna=sequence, task=task, split=split,
                group_id=key, exclude_viral_ires=True, unresolved_plasmid_mapping=False, topology='circular', bsj0=0,
                structure_edges=[], structure_mode='circular_bpp', **fields)


def write_rows(path, records):
    path.write_text(''.join(json.dumps(row) + '\n' for row in records))


class PipelineTest(unittest.TestCase):
    def test_rotation_gate(self):
        with tempfile.TemporaryDirectory() as root:
            result = rotation_gate(FIXTURE, Path(root) / 'rotation.json')
        self.assertEqual(result['status'], 'passed')
        self.assertEqual(result['peak_iou'], 1.)

    def test_observed_bsj_is_distinct_from_storage_cut(self):
        row = record('circle', 'CCCUAAAUGGCC')
        row['bsj0'] = 2
        before = observed_orfs(row['sequence_rna'], True, row['bsj0'])
        changed = rotate_row(row, 3)
        after = observed_orfs(changed['sequence_rna'], True, changed['bsj0'])
        self.assertTrue(before[0].crosses_bsj)
        self.assertEqual(before[0].extent, after[0].extent)
        self.assertEqual((before[0].start + 3) % 12, after[0].start)

    def test_firewall_rotations(self):
        generator = random.Random(42)
        for length in range(1, 50):
            seq = ''.join(generator.choices('ACGU', k=length))
            naive = min(seq[i:] + seq[:i] for i in range(length))
            self.assertEqual(sequence_digest(seq, True), sequence_digest(naive, False))
        rows = [record('test', 'AACCCGU', split='test'), record('leak', 'GU AACCC'.replace(' ', '')),
                record('ok', 'AACCGGU')]
        with tempfile.TemporaryDirectory() as root:
            receipt = self.audit_fixture(Path(root), rows)
            result = json.loads(receipt.read_text())
        self.assertEqual(result['train_allowed_ids'], ['ok'])
        self.assertEqual(result['excluded_by_reason'], {'sequence_hash': 1})

    @staticmethod
    def audit_fixture(root, records):
        dataset = root / 'dataset.jsonl'
        write_rows(dataset, records)
        seeds = root / 'seeds.tsv'
        seeds.write_text('record_id\thost_gene_id\ttranscript_id\torf_id\n')
        hits = root / 'hits.tsv'
        hits.write_text('query\ttarget\tidentity\tcoverage\n')
        search = root / 'search.json'
        search.write_text(json.dumps(dict(input_sha256=file_sha(dataset), hits_sha256=file_sha(hits))))
        receipt = root / 'audit.json'
        audit(dataset, seeds, hits, receipt, search, fixture=True)
        return receipt

    def test_packed_isolation_and_mlm(self):
        model = CircFormer(ModelConfig(**FIXTURE['model'])).eval()
        records = [record('a', 'AGCGUU'), record('b', 'GAUCCUA')]
        records[1]['topology'] = 'linear'
        batch = pack(records, DEFAULT_VOCABULARY)
        combined = model(batch, False, 'mlm')['mlm'][:6]
        separate = model(pack(records[:1], DEFAULT_VOCABULARY), False, 'mlm')['mlm']
        torch.testing.assert_close(combined, separate)
        batch.tokens, labels = mask_tokens(batch, records, DEFAULT_VOCABULARY['MASK'], torch.Generator().manual_seed(42))
        self.assertEqual(int((labels != -100).sum()), 2)
        loss = task_loss(model(batch, False, 'mlm'), records, batch, 'mlm', {}, labels)
        self.assertTrue(loss.isfinite())
        loss.backward()

    def test_site_and_rpf_supervision(self):
        model = CircFormer(ModelConfig(**FIXTURE['model']))
        r = record('sites', 'UAAUGCAUUAG', 'sites', position_labels=[0, 0, 1] + [-100] * 8,
                   coding_labels=[1] + [None] * 10)
        batch = pack([r], DEFAULT_VOCABULARY)
        task_loss(model(batch, False, 'sites'), [r], batch, 'sites', {}).backward()
        row = record('rpf', 'CCCUAAAUGGCC', 'rpf', rpf_detection=1)
        batch = pack([row], DEFAULT_VOCABULARY)
        result = model(batch, False, 'rpf')
        self.assertEqual(len(rpf_bags(result, [row], batch, True, .5)), 1)
        task_loss(result, [row], batch, 'rpf', {}).backward()
        row['rpf_detection'] = None
        self.assertIsNone(task_loss(result, [row], batch, 'rpf', {}))
        row['rpf_detection'] = 0
        with self.assertRaises(ValueError):
            validate_record(row)

    def test_training_scoring_and_grouped_report(self):
        fixture = deepcopy(FIXTURE)
        fixture['training']['max_steps'] = 1
        generator = random.Random(45)
        records = []
        for i in range(12):
            seq = ''.join(generator.choices('ACGU', k=45 + i))
            records.append(record(str(i), seq, split='test' if i >= 6 else 'train',
                               circ_class=i % 2, linear_class=(i + 1) % 2,
                               circ_value=float(i) / 12, linear_value=float(12 - i) / 12,
                               paired_normalization_id='synthetic-scale'))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            receipt = self.audit_fixture(root, records)
            dataset_path = root / 'dataset.jsonl'
            state = train(fixture, dataset_path, receipt, root / 'run', fixture=True)
            self.assertEqual(state['steps_per_rank'], 1)
            prediction_path = root / 'predictions.jsonl'
            self.assertEqual(evaluate(root / 'run/checkpoint.pt', dataset_path, receipt,
                                      'test', prediction_path, fixture=True)['rows'], 6)
            evaluation = report(dataset_path, prediction_path, root / 'report.json', baseline=prediction_path, samples=12)
            self.assertEqual(evaluation['overall']['circ_class']['n'], 6)
            self.assertEqual(evaluation['paired_group_bootstrap']['circ_class.auroc']['high'], 0.)
            fold = join_predictions(dataset_path, prediction_path)
            with self.assertRaises(ValueError):
                paired_intervals(fold, fold[1:], samples=1)

    def test_matrix(self):
        matrix = read_config(Path(__file__).resolve().parents[1] / 'configs/experiment_matrix.yaml')
        ids = [r['id'] for r in matrix['arms']]
        self.assertEqual(len(set(ids)), len(ids))
        self.assertEqual(len(training_plan(matrix)), len(ids) * 3)
        self.assertTrue(all(arm['id'].startswith('M2-') for arm in training_plan(matrix, 'M2')))
