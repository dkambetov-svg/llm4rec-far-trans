"""Synthetic saved-run analysis; no model, downloads, or real user records."""
from collections import Counter
import contextlib
import csv
import io
import json
import math
import os
from pathlib import Path
import tempfile
import unittest

try:
    from . import analyze
except ImportError:
    import analyze


USERS = ('USER01_PRIVATE_SUFFIX', 'USER02_PRIVATE_SUFFIX', 'USER03_PRIVATE_SUFFIX')
ASSETS = [f'ASSET_PRIVATE_{i:02d}' for i in range(12)]
FOREIGN = 'FOREIGN_PRIVATE_ASSET'
BASELINES = ('popularity', 'cbf', 'latest_buy', 'latest_buy_or_sell',
             'candidate_order_first10')
ARMS = {'mixed': ('hw3_mixed', 'llmrank', 'mixed'),
        'split': ('hw3_split', 'llmrank_split', 'split_semantic'),
        'neutral': ('hw3_split_neutral', 'llmrank_split_neutral', 'split_neutral')}


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding='utf-8')


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(''.join(json.dumps(row) + '\n' for row in rows), encoding='utf-8')


def fixture(root):
    """3 users, 2 nonempty, 1 outside-candidates fallback across all three arms."""
    baseline = ASSETS[:10]
    swapped = [ASSETS[1], ASSETS[0], *ASSETS[2:10]]
    miss = ASSETS[1:11]
    rankings = {'mixed': (baseline, miss, baseline),
                'split': (swapped, baseline, baseline),
                'neutral': (baseline, swapped, baseline)}
    source_data = {'history': {USERS[0]: Counter({ASSETS[1]: 2}),
                               USERS[1]: Counter({FOREIGN: 1}), USERS[2]: Counter()},
                   'truth': {USERS[0]: {ASSETS[0]}, USERS[1]: {ASSETS[0]}, USERS[2]: set()},
                   'eligible_assets': set(ASSETS) | {FOREIGN}}
    for arm, (directory, method, prep) in ARMS.items():
        folder = root / 'outputs' / directory
        folder.mkdir(parents=True)
        per_user, predictions, responses, failures = [], [], [], []
        for index, uid in enumerate(USERS):
            for name in (*BASELINES, method):
                ranking = baseline if name in BASELINES else rankings[arm][index]
                relevant = source_data['truth'][uid]
                score = sum(1 / math.log2(rank + 1) for rank, asset in enumerate(ranking, 1)
                            if asset in relevant)
                per_user.append({'user_id': uid, 'method': name,
                                 'relevant_count': len(relevant), 'ndcg_at_10': score})
                predictions.extend({'method': name, 'user_id': uid, 'rank': rank, 'ISIN': asset}
                                   for rank, asset in enumerate(ranking, 1))
            fallback = arm == 'split' and index == 1
            response = {'user_id': uid,
                        'raw_response': json.dumps([*baseline[:9], FOREIGN] if fallback
                                                   else rankings[arm][index]),
                        'parse_repaired': False, 'fallback': fallback,
                        'error': 'ValueError: ISIN outside candidate set' if fallback else None}
            responses.append(response)
            if fallback:
                failures.append(dict(response))
        metrics = {}
        for name in (*BASELINES, method):
            rows = [r for r in per_user if r['method'] == name]
            metrics[name] = {'users': 3, 'nonempty_truth_users': 2, 'empty_truth_users': 1,
                             'ndcg_at_10': sum(r['ndcg_at_10'] for r in rows) / 3,
                             'ndcg_at_10_nonempty': sum(r['ndcg_at_10'] for r in rows) / 2}
        manifest = {'cutoff': '2021-06-01', 'end_exclusive': '2021-07-01',
                    'users': list(USERS), 'repeat_allowed': True, 'candidate_count': len(ASSETS),
                    'data_sha256': {name: '0' * 64 for name in
                                    ('transactions.csv', 'asset_information.csv',
                                     'customer_information.csv', 'close_prices.csv')},
                    'method': method, 'failures': failures,
                    'runtime': {'raw_invalid_count': len(failures), 'parse_repair_count': 0,
                                'new_calls': 2, 'cache_hits': 1}}
        write_json(folder / 'metrics.json', metrics)
        write_json(folder / 'per_user.json', per_user)
        write_json(folder / 'run_manifest.json', manifest)
        write_json(folder / 'run_timing.json', {'wall_seconds': 10.5, 'exit_code': 0})
        write_jsonl(folder / 'final_responses.jsonl', responses)
        write_jsonl(folder / 'generations.jsonl', [
            {'cache_hit': False, 'response': {'seconds': 2.5}},
            {'cache_hit': False, 'response': {'seconds': 3.5}},
            {'cache_hit': True, 'response': {'seconds': 999.0}},
        ])
        with (folder / 'predictions.csv').open('w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=('method', 'user_id', 'rank', 'ISIN'))
            writer.writeheader()
            writer.writerows(predictions)
        write_jsonl(root / 'outputs/hw3/prepare' / prep / 'ranker_prompts.jsonl', [
            {'user_id': uid, 'stage': 'prepare_only_no_inference',
             'prompt': 'Passive synthetic input\n' + json.dumps({
                 'candidate_assets': [{'ISIN': asset} for asset in ASSETS]})}
            for uid in USERS])
    return source_data


class AnalyzeSyntheticTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.source = fixture(self.root)

    def report(self):
        return analyze.analyze(self.root, source_data=self.source)

    def test_paired_differences_and_hit_ranks(self):
        report = self.report()
        paired = report['paired']['split_minus_mixed']
        discount = 1 / math.log2(3)
        self.assertAlmostEqual(paired['all']['mean_difference'], discount / 3)
        self.assertAlmostEqual(paired['nonempty']['mean_difference'], discount / 2)
        self.assertEqual((paired['all']['positive'], paired['all']['zero'], paired['all']['negative']),
                         (1, 1, 1))
        self.assertEqual((paired['nonempty']['positive'], paired['nonempty']['zero'],
                          paired['nonempty']['negative']), (1, 0, 1))
        ablation = report['paired']['neutral_minus_split']
        self.assertAlmostEqual(ablation['all']['mean_difference'], 0)
        self.assertEqual((ablation['all']['positive'], ablation['all']['zero'],
                          ablation['all']['negative']), (1, 1, 1))
        changed = {r['user']: r for r in paired['changed_nonempty']}
        self.assertEqual(changed['USER01']['hit_ranks'],
                         {'mixed': [1], 'split': [2], 'neutral': [1]})
        self.assertEqual(changed['USER02']['hit_ranks'],
                         {'mixed': [], 'split': [1], 'neutral': [2]})

    def test_error_breakdown_and_historical_foreign_assets(self):
        report = self.report()
        split = report['invalid']['split']
        self.assertEqual(split['errors'], {'outside_candidates': 1, 'duplicates': 0,
                                          'wrong_length': 0, 'no_json': 0, 'other': 0})
        self.assertEqual(split['raw_invalid_count'], 1)
        self.assertEqual(split['parse_repair_count'], 0)
        self.assertEqual(split['fallback_count'], 1)
        self.assertEqual(split['nonempty_fallback_count'], 1)
        self.assertEqual(split['outside_candidate_history']['foreign_isins'], 1)
        self.assertEqual(split['outside_candidate_history']['historical_foreign_isins'], 1)
        self.assertEqual(split['outside_candidate_history']['fraction'], 1.0)
        self.assertEqual(report['invalid_all_three'], 0)
        for arm in ('mixed', 'neutral'):
            self.assertEqual(report['invalid'][arm]['fallback_count'], 0)

    def test_coverage_time_and_privacy(self):
        report = self.report()
        coverage = report['coverage']['split']
        self.assertAlmostEqual(coverage['same_candidate_top10_fraction'], 2 / 3)
        self.assertEqual(coverage['valid_users'], 2)
        self.assertAlmostEqual(coverage['valid_same_candidate_top10_fraction'], 0.5)
        self.assertEqual(report['timing']['split']['generation_seconds'], 6.0)
        self.assertEqual(report['timing']['split']['new_call_count'], 2)
        self.assertEqual(report['timing']['split']['cache_hits'], 1)
        self.assertEqual(report['timing']['split']['wall_seconds'], 10.5)
        output = json.dumps(report)
        for private in (*USERS, *ASSETS, FOREIGN, 'ValueError: ISIN'):
            self.assertNotIn(private, output)
        self.assertEqual(len(report['summary']), 8)

    def test_all_error_categories(self):
        cases = {'ValueError: Duplicate ISINs': 'duplicates',
                 'ValueError: Expected exactly ten string ISINs': 'wrong_length',
                 'ValueError: No JSON array found': 'no_json',
                 'ValueError: Malformed JSON array': 'no_json',
                 'RuntimeError: synthetic backend failure': 'other'}
        folder = self.root / 'outputs/hw3_split'
        path = folder / 'final_responses.jsonl'
        original = [json.loads(line) for line in path.read_text().splitlines()]
        manifest_path = folder / 'run_manifest.json'
        manifest = json.loads(manifest_path.read_text())
        for error, category in cases.items():
            with self.subTest(category=category, error=error):
                original[1]['error'] = error
                manifest['failures'][0]['error'] = error
                write_jsonl(path, original)
                write_json(manifest_path, manifest)
                counts = self.report()['invalid']['split']['errors']
                self.assertEqual(counts[category], 1)
                self.assertEqual(sum(counts.values()), 1)

    def test_missing_source_data_is_not_fabricated(self):
        report = analyze.analyze(self.root)
        self.assertIsNone(report['invalid']['split']['outside_candidate_history']['fraction'])
        for row in report['paired']['split_minus_mixed']['changed_nonempty']:
            self.assertTrue(all(value is None for value in row['hit_ranks'].values()))

    def test_sparse_verified_history_means_zero_buys(self):
        del self.source['history'][USERS[1]]
        result = self.report()['invalid']['split']['outside_candidate_history']
        self.assertEqual(result['foreign_isins'], 1)
        self.assertEqual(result['historical_foreign_isins'], 0)
        self.assertEqual(result['fraction'], 0.0)

    def test_analysis_leaves_input_files_unchanged(self):
        before = {path.relative_to(self.root): path.read_bytes()
                  for path in self.root.rglob('*') if path.is_file()}
        self.report()
        after = {path.relative_to(self.root): path.read_bytes()
                 for path in self.root.rglob('*') if path.is_file()}
        self.assertEqual(before, after)

    def test_cli_writes_both_private_safe_reports_and_reference_counts(self):
        # A separate output folder is intentional: input archives remain read-only.
        with tempfile.TemporaryDirectory() as output:
            code = analyze.main([str(self.root), '--data-dir', str(self.root / 'missing_data'),
                                 '--output-dir', output])
            self.assertEqual(code, 0)
            serialized = (Path(output) / 'analysis.json').read_text()
            markdown = (Path(output) / 'analysis.md').read_text()
            report = json.loads(serialized)
            table1 = {row['method']: row for row in report['ruslan_comparison']['table1']}
            self.assertEqual(table1['mixed']['measured']['fallback_count'], 0)
            self.assertEqual(table1['split']['measured']['fallback_count'], 1)
            self.assertEqual(table1['mixed']['expected']['fallback_count'], 22)
            self.assertEqual(table1['split']['expected']['fallback_count'], 33)
            self.assertFalse(table1['split']['matches']['fallback_count'])
            self.assertIn('0.3333', markdown)
            self.assertIn('llmrank_split_neutral', markdown)
            for private in (*USERS, *ASSETS, FOREIGN, 'ValueError: ISIN'):
                self.assertNotIn(private, serialized + markdown)

    def test_report_symlinks_cannot_overwrite_archive(self):
        target = self.root / 'outputs/hw3_mixed/metrics.json'
        original = target.read_bytes()
        with tempfile.TemporaryDirectory() as output:
            for name in ('analysis.json', 'analysis.md'):
                with self.subTest(name=name):
                    link = Path(output) / name
                    link.symlink_to(target)
                    with contextlib.redirect_stderr(io.StringIO()):
                        code = analyze.main([str(self.root), '--data-dir', str(self.root / 'missing_data'),
                                             '--output-dir', output])
                    self.assertEqual(code, 1)
                    self.assertEqual(target.read_bytes(), original)
                    link.unlink()

    def test_report_hardlinks_do_not_mutate_archive(self):
        target = self.root / 'outputs/hw3_mixed/metrics.json'
        original = target.read_bytes()
        with tempfile.TemporaryDirectory() as output:
            os.link(target, Path(output) / 'analysis.json')
            self.assertEqual(analyze.main([str(self.root), '--data-dir', str(self.root / 'missing_data'),
                                           '--output-dir', output]), 0)
            self.assertEqual(target.read_bytes(), original)

    def test_rejects_baseline_drift(self):
        path = self.root / 'outputs/hw3_split/predictions.csv'
        text = path.read_text()
        path.write_text(text.replace(f'popularity,{USERS[0]},1,{ASSETS[0]}',
                                     f'popularity,{USERS[0]},1,{ASSETS[11]}'))
        with self.assertRaises(ValueError):
            self.report()


if __name__ == '__main__':
    unittest.main()
