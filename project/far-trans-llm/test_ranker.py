"""CPU-only contract tests with fake generators; these are not model experiments."""
from collections import Counter
import contextlib
import copy
import csv
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import ranker


IDS = [f'0000000000{i:02d}' for i in range(12)]


def fixture():
    assets = {i: {'assetName': 'Passive asset text', 'timestamp': '2021-01-01',
                  'sector': 'unknown'} for i in IDS}
    context = {'user_id': 'u', 'cutoff': '2021-06-01',
               'candidate_assets': [{'id': i} for i in IDS],
               'eligible_asset_ids': IDS + ['DO_NOT_LEAK_ELIGIBLE'],
               'profile': {'timestamp': '2021-01-01',
                           'riskLevel': {'value': 'Predicted_Low', 'status': 'estimated'}}}
    return assets, context


class FakeGenerator:
    metadata = {'backend': 'fake_test_not_model', 'new_calls': 0}

    def __init__(self, response):
        self.response = response
        self.prompts = []
        self.max_new_tokens = []

    def generate(self, prompt, max_new_tokens):
        self.prompts.append(prompt)
        self.max_new_tokens.append(max_new_tokens)
        return {'text': self.response, 'input_tokens': 1, 'output_tokens': 1, 'seconds': 0}


class FakeStarter:
    @staticmethod
    def validate_ranking(ranking, allowed):
        if len(ranking) != 10 or len(set(ranking)) != 10 or not set(ranking) <= set(allowed):
            raise ValueError('invalid ranking')


class PromptTests(unittest.TestCase):
    def setUp(self):
        self.assets, self.context = fixture()

    def payload(self, events=(), **kwargs):
        return ranker.prompt_payload(self.context, self.assets, {IDS[0]: 3}, events, **kwargs)

    def test_chronology_and_most_recent(self):
        events = [('2021-05-20', IDS[1], 'Buy'), ('2021-01-01', IDS[0], 'Buy'),
                  ('2021-05-20', IDS[0], 'Buy')]
        p = self.payload(events)
        self.assertEqual([e['ISIN'] for e in p['recent_buy_events_oldest_to_newest']],
                         [IDS[0], IDS[0], IDS[1]])
        self.assertEqual(p['most_recent_buy'], {'date': '2021-05-20', 'ISIN': IDS[1]})
        self.assertIn('intraday order is unknown', p['chronology_note'])

    def test_recent_15_retains_repeated_events(self):
        events = [(f'2021-05-{i:02}', IDS[0], 'Buy') for i in range(1, 21)]
        p = self.payload(list(reversed(events)))
        self.assertEqual(len(p['recent_buy_events_oldest_to_newest']), 15)
        self.assertEqual(p['recent_buy_events_oldest_to_newest'][0]['date'], '2021-05-06')
        self.assertEqual(p['buy_history_counts'][0]['buy_count'], 3)

    def test_future_and_sell_excluded(self):
        p = self.payload([('2021-06-01', IDS[0], 'Buy'), ('2021-07-01', IDS[1], 'Buy'),
                          ('2021-05-31', IDS[2], 'Sell')])
        self.assertEqual(p['recent_buy_events_oldest_to_newest'], [])
        self.assertEqual(p['most_recent_buy'], 'unknown')

    def test_shuffle_membership_and_determinism(self):
        original = self.payload()['candidate_assets']
        a = self.payload(shuffle_seed=42)['candidate_assets']
        b = self.payload(shuffle_seed=42)['candidate_assets']
        self.assertEqual(a, b)
        self.assertEqual({r['ISIN'] for r in a}, {r['ISIN'] for r in original})
        self.assertNotEqual(a, original)
        self.assertEqual(ranker.candidate_ids(self.context), IDS)

    def test_prompt_only_selected_facts_and_original_string_ids(self):
        self.context.update(truth='SECRET_TRUTH', extraneous='SECRET_CONTEXT')
        before = copy.deepcopy(self.context)
        prompt = ranker.build_prompt(self.context, self.assets, {}, ())
        self.assertNotIn('SECRET', prompt)
        self.assertNotIn('DO_NOT_LEAK_ELIGIBLE', prompt)
        self.assertIn(json.dumps(IDS[0]), prompt)
        self.assertNotIn('A001', prompt)
        self.assertIn('estimated', prompt)
        self.assertIn('unknown', prompt)
        self.assertEqual(self.context, before)

    def test_future_metadata_profile_hidden(self):
        self.assets[IDS[0]].update(timestamp='2021-06-01', assetName='FUTURE_ASSET')
        self.context['profile'].update(timestamp='2021-06-02', riskLevel='FUTURE_PROFILE')
        p = self.payload()
        self.assertNotIn('FUTURE', json.dumps(p))
        self.assertEqual(p['candidate_assets'][0]['assetName'], 'unknown')

    def test_invalid_history_limit(self):
        with self.assertRaises(ValueError):
            self.payload(history_events=0)

    def test_candidates_require_unique_strings_eligible(self):
        for bad in ([IDS[0]] * 12, list(range(12)), IDS[:9], IDS[:11] + ['OUTSIDE']):
            with self.subTest(bad=bad):
                self.context['candidate_assets'] = [{'id': i} for i in bad]
                with self.assertRaises(ValueError):
                    ranker.candidate_ids(self.context)


class ParsingTests(unittest.TestCase):
    def test_native(self):
        self.assertEqual(ranker.parse_ranking(json.dumps(IDS[:10]), set(IDS)), (IDS[:10], False))

    def test_fence_repair(self):
        self.assertEqual(ranker.parse_ranking('```json\n' + json.dumps(IDS[:10]) + '\n```', set(IDS)),
                         (IDS[:10], True))

    def test_array_extraction_repair(self):
        self.assertEqual(ranker.parse_ranking('Answer: ' + json.dumps(IDS[:10]) + ' done', set(IDS)),
                         (IDS[:10], True))

    def test_invalid_outputs(self):
        bad = ['not json', '["broken",]', json.dumps(IDS[:9]), json.dumps([IDS[0]] * 10),
               json.dumps(IDS[:9] + ['OUTSIDE']), json.dumps(list(range(10))),
               json.dumps({'ranking': IDS[:10]}), json.dumps(IDS[:9] + [True]),
               json.dumps(IDS[:9] + [None]), json.dumps(IDS[:11])]
        for raw in bad:
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                ranker.parse_ranking(raw, set(IDS))


class ExecutionTests(unittest.TestCase):
    def bundle(self):
        assets, context = fixture()
        contexts = {'u': context, 'v': dict(context, user_id='v')}
        baseline = {uid: {name: IDS[:10] for name in
                         ('popularity', 'cbf', 'latest_buy', 'latest_buy_or_sell')}
                    for uid in contexts}
        return (FakeStarter(), assets, {'u': {IDS[0]: 2}}, {'u': {'SECRET_TRUTH'}},
                contexts, baseline, {}, {}, {'users': ['u', 'v']})

    def args(self, directory, **kwargs):
        return SimpleNamespace(output_dir=Path(directory), history_events=15,
                               shuffle_seed=42, prepare_only=kwargs.get('prepare_only', False),
                               on_invalid=kwargs.get('on_invalid', 'error'),
                               history_format=kwargs.get('history_format', 'mixed'),
                               short_window_days=kwargs.get('short_window_days', 90),
                               short_term_mode=kwargs.get('short_term_mode', 'last_k'))

    def test_fake_success_coverage_baselines_no_mutation(self):
        bundle = self.bundle()
        before = copy.deepcopy(bundle[1:])
        fake = FakeGenerator(json.dumps(list(reversed(IDS[:10]))))
        with tempfile.TemporaryDirectory() as directory, patch.object(ranker.data_adapter, 'save_results') as save:
            ranker.run(self.args(directory), bundle, fake)
            predictions = save.call_args.args[2]
            self.assertEqual(set(predictions), {'u', 'v'})
            self.assertEqual(predictions['u']['candidate_order_first10'], IDS[:10])
            self.assertEqual(predictions['u']['llmrank'], list(reversed(IDS[:10])))
            self.assertEqual(len(fake.prompts), 2)
            self.assertNotIn('SECRET_TRUTH', ''.join(fake.prompts))
            self.assertEqual(len(bundle[5]['u']), 4)
            history_path = Path(directory) / 'ranker_responses.jsonl'
            original = history_path.read_bytes()
            # A second pass replays the same two fixture users without truncating
            # the first pass; only the completed current pass is canonical.
            metadata = ranker.run(self.args(directory), bundle, FakeGenerator(json.dumps(IDS[:10])))
            final = [json.loads(line) for line in
                     (Path(directory) / 'final_responses.jsonl').read_text().splitlines()]
            self.assertEqual([record['user_id'] for record in final], ['u', 'v'])
            self.assertEqual([record['raw_response'] for record in final], [json.dumps(IDS[:10])] * 2)
            self.assertTrue(history_path.read_bytes().startswith(original))
            self.assertEqual(len(original.splitlines()), 2)
            self.assertEqual(len(history_path.read_bytes().splitlines()), 4)
            self.assertEqual(metadata['response_log'], 'final_responses.jsonl')
            self.assertEqual(metadata['history_log'], 'ranker_responses.jsonl')
        self.assertEqual(bundle[1:], before)

    def test_invalid_errors_once_and_logs(self):
        fake = FakeGenerator('invalid')
        with tempfile.TemporaryDirectory() as directory, patch.object(ranker.data_adapter, 'save_results') as save:
            with self.assertRaises(ValueError):
                ranker.run(self.args(directory), self.bundle(), fake)
            self.assertEqual(len(fake.prompts), 1)
            save.assert_not_called()
            record = json.loads((Path(directory) / 'ranker_responses.jsonl').read_text())
            self.assertEqual(record['raw_response'], 'invalid')
            self.assertEqual(record['raw_invalid_count'], 1)
            self.assertFalse(record['fallback'])

    def test_fallback_retains_all_users_original_order(self):
        fake = FakeGenerator(json.dumps(IDS[:9]))
        with tempfile.TemporaryDirectory() as directory, patch.object(ranker.data_adapter, 'save_results') as save:
            metadata = ranker.run(self.args(directory, on_invalid='fallback'), self.bundle(), fake)
            self.assertEqual(metadata['raw_invalid_count'], 2)
            self.assertEqual(metadata['parse_repair_count'], 0)
            self.assertEqual(len(fake.prompts), 2)
            for predictions in save.call_args.args[2].values():
                self.assertEqual(predictions['llmrank'], IDS[:10])
            self.assertEqual(len(save.call_args.args[3]), 2)

    def test_repaired_outputs_reported(self):
        fake = FakeGenerator('```json\n' + json.dumps(IDS[:10]) + '\n```')
        with tempfile.TemporaryDirectory() as directory, patch.object(ranker.data_adapter, 'save_results'):
            metadata = ranker.run(self.args(directory), self.bundle(), fake)
            self.assertEqual(metadata['parse_repair_count'], 2)
            self.assertEqual(metadata['raw_invalid_count'], 0)

    def test_prepare_only_no_generator_or_measured_results(self):
        fake = FakeGenerator('should not be used')
        with tempfile.TemporaryDirectory() as directory, patch.object(ranker.data_adapter, 'save_results') as save:
            result = ranker.run(self.args(directory, prepare_only=True), self.bundle(), fake)
            self.assertEqual(fake.prompts, [])
            save.assert_not_called()
            self.assertEqual(result['stage'], 'prepare_only_no_inference')
            self.assertEqual([p.name for p in Path(directory).iterdir()], ['ranker_prompts.jsonl'])
            self.assertEqual(len((Path(directory) / 'ranker_prompts.jsonl').read_text().splitlines()), 2)

    def test_help_without_torch_import(self):
        script = "import runpy,sys; sys.modules['torch']=None; sys.argv=['ranker.py','--help']; runpy.run_path('ranker.py',run_name='__main__')"
        result = subprocess.run([sys.executable, '-c', script], cwd=Path(__file__).parent,
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('--prepare-only', result.stdout)
        self.assertIn('--history-events', result.stdout)
        self.assertIn('--history-format', result.stdout)
        self.assertIn('--short-window-days', result.stdout)
        self.assertIn('--dtype', result.stdout)

    MAIN_ARGV = ['--data-dir', 'unused', '--output-dir', 'unused', '--model', 'unused']

    def test_main_refuses_unfixed_hash_seed(self):
        for value in (None, '', 'random'):
            with self.subTest(value=value), patch.dict(os.environ), \
                    patch.object(ranker.data_adapter, 'load') as load, \
                    patch.object(ranker, 'run') as run, \
                    contextlib.redirect_stderr(io.StringIO()) as stderr:
                os.environ.pop('PYTHONHASHSEED', None)
                if value is not None:
                    os.environ['PYTHONHASHSEED'] = value
                with self.assertRaises(SystemExit) as raised:
                    ranker.main(self.MAIN_ARGV)
                self.assertEqual(raised.exception.code, 2)
                self.assertIn('PYTHONHASHSEED', stderr.getvalue())
                load.assert_not_called()
                run.assert_not_called()

    def test_main_passes_fixed_hash_seed_to_manifest_metadata(self):
        with patch.dict(os.environ, {'PYTHONHASHSEED': '0'}), \
                patch.object(ranker.data_adapter, 'load') as load, \
                patch.object(ranker, 'run') as run:
            ranker.main(self.MAIN_ARGV)
        self.assertEqual(run.call_args.args[0].python_hash_seed, '0')
        load.assert_called_once()
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(ranker.data_adapter, 'save_results') as save:
            args = self.args(directory)
            args.python_hash_seed = '0'
            metadata = ranker.run(args, self.bundle(), FakeGenerator(json.dumps(IDS[:10])))
        self.assertEqual(metadata['python_hash_seed'], '0')
        self.assertEqual(save.call_args.args[5]['python_hash_seed'], '0')

    def test_dtype_flag_reaches_runtime_and_manifest_metadata(self):
        import runtime
        for dtype in (None, 'auto', 'float16', 'bfloat16'):
            with self.subTest(dtype=dtype), tempfile.TemporaryDirectory() as directory, \
                    patch.object(runtime, 'LocalGenerator') as local, \
                    patch.object(runtime, 'LoggedGenerator',
                                 return_value=FakeGenerator(json.dumps(IDS[:10]))), \
                    patch.object(ranker.data_adapter, 'save_results') as save:
                args = self.args(directory)
                if dtype is not None:
                    args.dtype = dtype
                args.model, args.revision, args.device, args.allow_download = 'm', 'r', 'cuda', False
                ranker.run(args, self.bundle())
                expected = dtype or 'auto'
                self.assertEqual(local.call_args.kwargs['dtype'], expected)
                self.assertEqual(save.call_args.args[5]['requested_dtype'], expected)

    def test_dtype_cli_choices(self):
        with patch.dict(os.environ, {'PYTHONHASHSEED': '0'}), \
                patch.object(ranker.data_adapter, 'load'), patch.object(ranker, 'run') as run:
            ranker.main(self.MAIN_ARGV)
            self.assertEqual(run.call_args.args[0].dtype, 'auto')
            ranker.main(self.MAIN_ARGV + ['--dtype', 'float16'])
            self.assertEqual(run.call_args.args[0].dtype, 'float16')
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                ranker.main(self.MAIN_ARGV + ['--dtype', 'float32'])


# Mixed-format fixtures and SHA256 of prompts produced by ranker.py at commit
# 799e54c, before --history-format existed. Any byte change to the default prompt fails.
GOLDEN_EVENTS = [('2021-05-20', IDS[1], 'Buy'), ('2021-01-01', IDS[0], 'Buy'),
                 ('2021-05-20', IDS[0], 'Buy'), ('2021-05-31', IDS[2], 'Sell'),
                 ('2021-06-01', IDS[3], 'Buy'), ('2020-11-02', IDS[4], 'Buy')]
GOLDEN_HISTORY = {IDS[0]: 2, IDS[1]: 1, IDS[4]: 1}
GOLDEN_MIXED_SHA256 = {
    'empty': '2199aa5084350d84a0c2f0d9e132e7dd98fb4aa2cf7be0258b06feff19d05c19',
    'events': 'abcbec612192c08870cb5daef03ac3735c4a3b9ebcc0f6842bdd3a6bad26bb49',
    'events_shuffle42_h2': 'eb5e9a99337543021b36eb6099309eb673fb5fa49073f12980a142c33a7ce817',
}


def prompt_json(prompt):
    return json.loads(prompt.split('\n', 1)[1])


def leaves(value, key=None):
    """(field name, JSON value) for every scalar leaf; container keys are ignored."""
    if isinstance(value, dict):
        for child_key, child in value.items():
            yield from leaves(child, child_key)
    elif isinstance(value, list):
        for child in value:
            yield from leaves(child, key)
    else:
        yield key, json.dumps(value, sort_keys=True)


class HistoryFormatTests(unittest.TestCase):
    def setUp(self):
        self.assets, self.context = fixture()

    def golden_prompts(self, **kwargs):
        c, a = self.context, self.assets
        return {
            'empty': ranker.build_prompt(c, a, {}, (), **kwargs),
            'events': ranker.build_prompt(c, a, GOLDEN_HISTORY, GOLDEN_EVENTS, **kwargs),
            'events_shuffle42_h2': ranker.build_prompt(c, a, GOLDEN_HISTORY, GOLDEN_EVENTS,
                                                       2, 42, **kwargs),
        }

    # (a) The default/mixed prompt is byte-identical to the pre-change prompt.
    def test_mixed_prompt_unchanged_byte_for_byte(self):
        for kwargs in ({}, {'history_format': 'mixed'},
                       {'history_format': 'mixed', 'short_window_days': 7},
                       {'history_format': 'mixed', 'short_term_mode': 'window'}):
            for name, prompt in self.golden_prompts(**kwargs).items():
                with self.subTest(kwargs=kwargs, fixture=name):
                    digest = hashlib.sha256(prompt.encode('utf-8')).hexdigest()
                    self.assertEqual(digest, GOLDEN_MIXED_SHA256[name])

    def test_mixed_prepare_only_records_unchanged(self):
        bundle = ExecutionTests().bundle()
        with tempfile.TemporaryDirectory() as directory:
            ranker.run(ExecutionTests().args(directory, prepare_only=True), bundle)
            records = [json.loads(line) for line in
                       (Path(directory) / 'ranker_prompts.jsonl').read_text(encoding='utf-8').splitlines()]
        self.assertEqual([set(r) for r in records], [{'user_id', 'prompt', 'stage'}] * 2)

    # (b) Split uses only Buy events dated strictly before the cutoff.
    def test_split_window_uses_only_pre_cutoff_buys(self):
        self.assets[IDS[11]].update(timestamp='2021-07-01', assetName='FUTURE_ASSET')
        events = [
            ('2019-03-04', IDS[0], 'Buy'),   # long-term only
            ('2021-03-03', IDS[1], 'Buy'),   # cutoff - 90 days: inside window
            ('2021-03-02', IDS[2], 'Buy'),   # cutoff - 91 days: long-term only
            ('2021-05-31', IDS[0], 'Buy'),   # last pre-cutoff day
            ('2021-05-31', IDS[3], 'Sell'),  # not a Buy
            ('2021-06-01', IDS[4], 'Buy'),   # on cutoff: excluded
            ('2021-06-15', IDS[5], 'Buy'),   # after cutoff: excluded
            ('2021-05-01', 'NOT_ELIGIBLE', 'Buy'),  # outside asset universe
            ('2021-05-10', IDS[11], 'Buy'),  # eligible but metadata from the future
        ]
        p = ranker.prompt_payload(self.context, self.assets, {}, list(reversed(events)),
                                  history_format='split', short_window_days=90,
                                  short_term_mode='window')
        long_term = {r['ISIN']: r['buy_count'] for r in p['long_term_preferences']['buy_counts']}
        self.assertEqual(long_term, {IDS[0]: 2, IDS[1]: 1, IDS[2]: 1, IDS[11]: 1})
        short = p['short_term_interest']
        self.assertEqual(short['window_start_inclusive'], '2021-03-03')
        self.assertEqual(short['window_end_exclusive'], '2021-06-01')
        self.assertEqual(short['buy_events_oldest_to_newest'],
                         [{'date': '2021-03-03', 'ISIN': IDS[1]},
                          {'date': '2021-05-10', 'ISIN': IDS[11]},
                          {'date': '2021-05-31', 'ISIN': IDS[0]}])
        blocks = json.dumps([p['long_term_preferences'], short])
        for leaked in (IDS[3], IDS[4], IDS[5], 'NOT_ELIGIBLE', 'FUTURE', '2021-06-15'):
            self.assertNotIn(leaked, blocks)
        for date_ in [e['date'] for e in short['buy_events_oldest_to_newest']]:
            self.assertLess(date_, self.context['cutoff'])
        self.assertNotIn('recent_buy_events_oldest_to_newest', p)
        self.assertNotIn('buy_history_counts', p)

    def test_split_window_long_term_equals_pre_cutoff_buy_counts(self):
        p = ranker.prompt_payload(self.context, self.assets, GOLDEN_HISTORY, GOLDEN_EVENTS,
                                  history_format='split', short_term_mode='window')
        counts = {r['ISIN']: r['buy_count'] for r in p['long_term_preferences']['buy_counts']}
        self.assertEqual(counts, GOLDEN_HISTORY)

    def test_split_prompt_instruction_and_window_validation(self):
        prompt = ranker.build_prompt(self.context, self.assets, {}, GOLDEN_EVENTS,
                                     history_format='split', short_window_days=30,
                                     short_term_mode='window')
        self.assertIn('last 30 days before the cutoff', prompt)
        self.assertNotIn('most recent explicitly identified', prompt)
        with self.assertRaises(ValueError):
            ranker.prompt_payload(self.context, self.assets, {}, (), history_format='split',
                                  short_window_days=0, short_term_mode='window')
        with self.assertRaises(ValueError):
            ranker.prompt_payload(self.context, self.assets, {}, (), history_format='split',
                                  short_term_mode='other')
        with self.assertRaises(ValueError):
            ranker.prompt_payload(self.context, self.assets, {}, (), history_format='other')

    # (c) Candidate list (membership and presentation order) is identical in both formats.
    def test_candidate_list_identical_across_formats(self):
        for seed, mode in [(s, m) for s in (None, 42) for m in ranker.SHORT_TERM_MODES]:
            with self.subTest(shuffle_seed=seed, short_term_mode=mode):
                mixed = ranker.build_prompt(self.context, self.assets, GOLDEN_HISTORY,
                                            GOLDEN_EVENTS, shuffle_seed=seed)
                split = ranker.build_prompt(self.context, self.assets, GOLDEN_HISTORY,
                                            GOLDEN_EVENTS, shuffle_seed=seed,
                                            history_format='split', short_term_mode=mode)
                self.assertEqual(prompt_json(mixed)['candidate_assets'],
                                 prompt_json(split)['candidate_assets'])

    def test_split_run_method_name_and_same_candidates(self):
        bundle = ExecutionTests().bundle()
        outputs = {}
        for history_format, mode in (('mixed', 'last_k'), ('split', 'last_k'), ('split', 'window')):
            fake = FakeGenerator(json.dumps(list(reversed(IDS[:10]))))
            with tempfile.TemporaryDirectory() as directory, \
                    patch.object(ranker.data_adapter, 'save_results') as save:
                args = ExecutionTests().args(directory, history_format=history_format,
                                             short_term_mode=mode)
                metadata = ranker.run(args, bundle, fake)
                outputs[history_format, mode] = (save.call_args.args[2], save.call_args.args[4],
                                                 metadata, fake.prompts)
        mixed = outputs['mixed', 'last_k']
        last_k, window = outputs['split', 'last_k'], outputs['split', 'window']
        self.assertEqual([mixed[1], last_k[1], window[1]],
                         ['llmrank', 'llmrank_split', 'llmrank_split_window'])
        self.assertEqual(set(last_k[0]['u']), {'llmrank_split', 'candidate_order_first10'})
        for other in (last_k, window):
            for uid in ('u', 'v'):
                self.assertEqual(mixed[0][uid]['candidate_order_first10'],
                                 other[0][uid]['candidate_order_first10'])
            self.assertEqual([prompt_json(p)['candidate_assets'] for p in mixed[3]],
                             [prompt_json(p)['candidate_assets'] for p in other[3]])
        self.assertNotIn('history_format', mixed[2])
        self.assertNotIn('short_term_mode', mixed[2])
        self.assertEqual((last_k[2]['history_format'], last_k[2]['short_term_mode'],
                          last_k[2]['history_events']), ('split', 'last_k', 15))
        self.assertNotIn('short_window_days', last_k[2])
        self.assertEqual((window[2]['short_term_mode'], window[2]['short_window_days']),
                         ('window', 90))
        self.assertNotIn('history_events', window[2])

    # last_k (main experiment): split shows exactly the mixed facts; only the
    # grouping keys and the one history instruction sentence differ.
    def test_last_k_split_has_same_facts_as_mixed(self):
        repeated = [(f'2021-05-{i:02}', IDS[i % 3], 'Buy') for i in range(1, 21)]
        cases = {
            'empty': ({}, (), {}),
            'golden': (GOLDEN_HISTORY, GOLDEN_EVENTS, {}),
            'golden_h2_shuffle': (GOLDEN_HISTORY, GOLDEN_EVENTS,
                                  {'history_events': 2, 'shuffle_seed': 42}),
            'over_15_events': ({IDS[0]: 7, IDS[1]: 7, IDS[2]: 6}, repeated, {}),
        }
        for name, (history, events, kwargs) in cases.items():
            with self.subTest(case=name):
                mixed = ranker.build_prompt(self.context, self.assets, history, events, **kwargs)
                split = ranker.build_prompt(self.context, self.assets, history, events,
                                            history_format='split', short_term_mode='last_k',
                                            **kwargs)
                mixed_head, mixed_json = mixed.split('\n', 1)
                split_head, split_json = split.split('\n', 1)
                mixed_payload, split_payload = json.loads(mixed_json), json.loads(split_json)
                # 1. Same multiset of (field, value) leaves: ISINs, dates, counts, metadata.
                self.assertEqual(Counter(leaves(mixed_payload)), Counter(leaves(split_payload)))
                # 2. Exact field-by-field correspondence, including order.
                long_term = split_payload.pop('long_term_preferences')
                short_term = split_payload.pop('short_term_interest')
                self.assertEqual(set(long_term), {'buy_counts'})
                self.assertEqual(set(short_term), {'buy_events_oldest_to_newest', 'most_recent_buy'})
                split_payload.update(
                    buy_history_counts=long_term['buy_counts'],
                    recent_buy_events_oldest_to_newest=short_term['buy_events_oldest_to_newest'],
                    most_recent_buy=short_term['most_recent_buy'])
                self.assertEqual(split_payload, mixed_payload)
                # 3. Only the one instruction sentence differs; regrouping back is byte-identical.
                self.assertEqual(split_head.count(ranker.SPLIT_LAST_K_INSTRUCTION), 1)
                restored_head = split_head.replace(ranker.SPLIT_LAST_K_INSTRUCTION,
                                                   ranker.MIXED_HISTORY_INSTRUCTION)
                self.assertEqual(restored_head, mixed_head)
                rebuilt = restored_head + '\n' + json.dumps(split_payload, ensure_ascii=False,
                                                            sort_keys=True)
                self.assertEqual(rebuilt, mixed)
        over = ranker.prompt_payload(self.context, self.assets, {}, repeated,
                                     history_format='split')['short_term_interest']
        self.assertEqual(len(over['buy_events_oldest_to_newest']), 15)
        self.assertEqual(over['most_recent_buy'], {'date': '2021-05-20', 'ISIN': IDS[2]})

    def test_last_k_excludes_future_and_sell_events(self):
        events = [('2021-05-30', IDS[1], 'Buy'), ('2021-05-31', IDS[2], 'Sell'),
                  ('2021-06-01', IDS[3], 'Buy'), ('2021-07-01', IDS[4], 'Buy')]
        short = ranker.prompt_payload(self.context, self.assets, {}, events,
                                      history_format='split')['short_term_interest']
        self.assertEqual(short['buy_events_oldest_to_newest'],
                         [{'date': '2021-05-30', 'ISIN': IDS[1]}])
        self.assertEqual(short['most_recent_buy'], {'date': '2021-05-30', 'ISIN': IDS[1]})


# Fixed pre-neutral fixture, measured before editing ranker.py from adoption
# commit 94008c1 (the exact Ruslan source). Do not regenerate from the new code.
LABEL_HISTORY = {IDS[0]: 2, IDS[1]: 1}
LABEL_EVENTS = [('2021-01-01', IDS[0], 'Buy'), ('2021-05-01', IDS[0], 'Buy'),
                ('2021-05-20', IDS[1], 'Buy')]
LABEL_GOLDENS = {
    'mixed': (4542, '3b2c301d33061d74413f9e0eceb9724290cfe53e565aa707dfb9b1be40a9e88b'),
    'split': (4779, 'ebd4914173ab46318c66f114385e5ba9d1f8d9b21c6839328acd4060500bde8a'),
}


class SplitLabelTests(unittest.TestCase):
    """Toy CPU contracts only: no model inference or recommendation-quality claims."""

    def setUp(self):
        self.assets, self.context = fixture()

    def prompt(self, **kwargs):
        return ranker.build_prompt(self.context, self.assets, LABEL_HISTORY, LABEL_EVENTS,
                                   **kwargs)

    def args(self, directory, **kwargs):
        # Leave split_labels absent unless explicitly requested: old callers must work.
        args = ExecutionTests().args(directory, **kwargs)
        if 'split_labels' in kwargs:
            args.split_labels = kwargs['split_labels']
        return args

    def test_default_and_explicit_semantic_match_prechange_prompt_bytes(self):
        for history_format, (length, digest) in LABEL_GOLDENS.items():
            for labels in ({}, {'split_labels': 'semantic'}):
                with self.subTest(history_format=history_format, labels=labels):
                    prompt = self.prompt(history_format=history_format, **labels)
                    self.assertEqual(len(prompt), length)
                    self.assertEqual(hashlib.sha256(prompt.encode('utf-8')).hexdigest(), digest)

    def test_neutral_renaming_restores_exact_canonical_json_bytes(self):
        repeated = [(f'2021-05-{day:02}', IDS[day % 3], 'Buy') for day in range(1, 21)]
        cases = [({}, (), {}), (LABEL_HISTORY, LABEL_EVENTS, {}),
                 (LABEL_HISTORY, LABEL_EVENTS, {'history_events': 2, 'shuffle_seed': 42}),
                 ({IDS[0]: 7, IDS[1]: 7, IDS[2]: 6}, repeated, {})]
        # Include non-ASCII passive data to exercise ensure_ascii=False, not just dict equality.
        self.assets[IDS[0]]['assetName'] = '資產 café'
        for history, events, kwargs in cases:
            with self.subTest(history=history, kwargs=kwargs):
                semantic = ranker.build_prompt(self.context, self.assets, history, events,
                                               history_format='split', **kwargs)
                neutral = ranker.build_prompt(self.context, self.assets, history, events,
                                              history_format='split', split_labels='neutral',
                                              **kwargs)
                semantic_head, semantic_json = semantic.split('\n', 1)
                neutral_head, neutral_json = neutral.split('\n', 1)
                payload = json.loads(neutral_json)
                self.assertIn('block_a', payload)
                self.assertIn('block_b', payload)
                self.assertNotIn('long_term_preferences', payload)
                self.assertNotIn('short_term_interest', payload)
                payload['long_term_preferences'] = payload.pop('block_a')
                payload['short_term_interest'] = payload.pop('block_b')
                restored = json.dumps(payload, ensure_ascii=False, sort_keys=True)
                self.assertEqual(restored.encode('utf-8'), semantic_json.encode('utf-8'))
                neutral_instruction = ranker.SPLIT_LAST_K_INSTRUCTION.replace(
                    'long_term_preferences', 'block_a').replace('short_term_interest', 'block_b')
                self.assertEqual(semantic_head.count(ranker.SPLIT_LAST_K_INSTRUCTION), 1)
                self.assertEqual(neutral_head.count(neutral_instruction), 1)
                self.assertEqual(neutral_head, semantic_head.replace(
                    ranker.SPLIT_LAST_K_INSTRUCTION, neutral_instruction))
                direct = ranker.prompt_payload(self.context, self.assets, history, events,
                                               history_format='split', split_labels='neutral',
                                               **kwargs)
                self.assertEqual(json.dumps(direct, ensure_ascii=False, sort_keys=True), neutral_json)

    def test_neutral_fixture_prompt_contains_no_semantic_labels(self):
        prompt = self.prompt(history_format='split', split_labels='neutral').lower()
        for word in ('long_term', 'short_term', 'long-term', 'short-term', 'preference', 'interest'):
            with self.subTest(word=word):
                self.assertNotIn(word, prompt)
        self.assertIn('block_a', prompt)
        self.assertIn('block_b', prompt)

    def test_mixed_neutral_flag_is_ignored_byte_for_byte(self):
        length, digest = LABEL_GOLDENS['mixed']
        for mode in ('last_k', 'window'):
            with self.subTest(mode=mode):
                prompt = self.prompt(history_format='mixed', short_term_mode=mode,
                                     split_labels='neutral')
                self.assertEqual(len(prompt), length)
                self.assertEqual(hashlib.sha256(prompt.encode('utf-8')).hexdigest(), digest)
                self.assertEqual(ranker.method_name('mixed', mode, 'neutral'), 'llmrank')
                self.assertEqual(ranker.history_instruction('mixed', mode, 90, 'neutral'),
                                 ranker.MIXED_HISTORY_INSTRUCTION)

    def test_neutral_run_method_metadata_fallback_and_token_budget(self):
        bundle = ExecutionTests().bundle()
        for response, invalid in ((json.dumps(list(reversed(IDS[:10]))), False), ('bad JSON', True)):
            with self.subTest(invalid=invalid), tempfile.TemporaryDirectory() as directory, \
                    patch.object(ranker.data_adapter, 'save_results') as save:
                fake = FakeGenerator(response)
                args = self.args(directory, history_format='split', split_labels='neutral',
                                 on_invalid='fallback')
                metadata = ranker.run(args, bundle, fake)
                self.assertEqual(save.call_args.args[4], 'llmrank_split_neutral')
                self.assertEqual(ranker.method_name('split', 'last_k', 'neutral'),
                                 'llmrank_split_neutral')
                self.assertEqual(metadata['split_labels'], 'neutral')
                self.assertEqual(metadata['history_format'], 'split')
                self.assertEqual(metadata['short_term_mode'], 'last_k')
                self.assertEqual(metadata['history_events'], 15)
                self.assertNotIn('short_window_days', metadata)
                self.assertEqual(save.call_args.args[5], metadata)
                self.assertEqual(metadata['raw_invalid_count'], 2 if invalid else 0)
                self.assertEqual(fake.max_new_tokens, [512, 512])
                expected = IDS[:10] if invalid else list(reversed(IDS[:10]))
                for prediction in save.call_args.args[2].values():
                    self.assertEqual(set(prediction), {'llmrank_split_neutral', 'candidate_order_first10'})
                    self.assertEqual(prediction['llmrank_split_neutral'], expected)
                    self.assertEqual(prediction['candidate_order_first10'], IDS[:10])
                records = [json.loads(line) for line in
                           (Path(directory) / 'final_responses.jsonl').read_text().splitlines()]
                self.assertEqual([r['fallback'] for r in records], [invalid, invalid])
                self.assertEqual(len(save.call_args.args[3]), 2 if invalid else 0)

    def test_semantic_legacy_args_and_mixed_neutral_metadata_unchanged(self):
        bundle = ExecutionTests().bundle()
        for history_format in ('mixed', 'split'):
            outputs = []
            label_options = ({}, {'split_labels': 'semantic'})
            if history_format == 'mixed':
                label_options += ({'split_labels': 'neutral'},)
            for labels in label_options:
                with tempfile.TemporaryDirectory() as directory, \
                        patch.object(ranker.data_adapter, 'save_results') as save:
                    fake = FakeGenerator(json.dumps(IDS[:10]))
                    metadata = ranker.run(self.args(directory, history_format=history_format,
                                                   **labels), bundle, fake)
                    self.assertNotIn('split_labels', metadata)
                    self.assertEqual(save.call_args.args[4],
                                     'llmrank' if history_format == 'mixed' else 'llmrank_split')
                    outputs.append((metadata, save.call_args.args[2], fake.prompts))
            for output in outputs[1:]:
                self.assertEqual(output, outputs[0])

    def test_neutral_prepare_only_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            fake = FakeGenerator('unused')
            ranker.run(self.args(directory, history_format='split', split_labels='neutral',
                                 prepare_only=True), ExecutionTests().bundle(), fake)
            records = [json.loads(line) for line in
                       (Path(directory) / 'ranker_prompts.jsonl').read_text().splitlines()]
        self.assertEqual(fake.prompts, [])
        for record in records:
            self.assertEqual(record['split_labels'], 'neutral')
            self.assertEqual(record['history_format'], 'split')
            self.assertEqual(record['short_term_mode'], 'last_k')

    def test_split_labels_cli_default_and_choices_reach_run(self):
        with patch.dict(os.environ, {'PYTHONHASHSEED': '0'}), \
                patch.object(ranker.data_adapter, 'load') as load, \
                patch.object(ranker, 'run') as run:
            for labels in (None, 'semantic', 'neutral'):
                with self.subTest(labels=labels):
                    argv = ExecutionTests.MAIN_ARGV + ['--history-format', 'split']
                    if labels is not None:
                        argv += ['--split-labels', labels]
                    ranker.main(argv)
                    self.assertEqual(run.call_args.args[0].split_labels, labels or 'semantic')
                    self.assertIs(run.call_args.args[1], load.return_value)
            with self.assertRaises(SystemExit) as raised, contextlib.redirect_stderr(io.StringIO()):
                ranker.main(ExecutionTests.MAIN_ARGV + ['--split-labels', 'other'])
            self.assertEqual(raised.exception.code, 2)

    def test_neutral_window_rejected_without_generator_calls(self):
        kwargs = {'history_format': 'split', 'short_term_mode': 'window', 'split_labels': 'neutral'}
        with self.assertRaises(ValueError):
            self.prompt(**kwargs)
        with self.assertRaises(ValueError):
            ranker.prompt_payload(self.context, self.assets, LABEL_HISTORY, LABEL_EVENTS, **kwargs)
        with self.assertRaises(ValueError):
            ranker.method_name('split', 'window', 'neutral')
        with self.assertRaises(ValueError):
            ranker.history_instruction('split', 'window', 90, 'neutral')
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(ranker.data_adapter, 'save_results') as save:
            fake = FakeGenerator('unused')
            with self.assertRaises(ValueError):
                ranker.run(self.args(directory, **kwargs), ExecutionTests().bundle(), fake)
            self.assertEqual(fake.prompts, [])
            save.assert_not_called()


def load_starter_test_module():
    """The starter's own synthetic temporal fixture (read-only reuse; starter unchanged)."""
    path = Path(__file__).resolve().parent.parent / 'far-trans' / 'test_starter.py'
    spec = importlib.util.spec_from_file_location('far_trans_test_starter_fixture', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class StarterConsistencyTests(unittest.TestCase):
    """Window-mode long-term counts come from scan_recent_events via pre_cutoff_buys;
    they must equal load_data's history counts, checked through the real starter on CSVs."""

    def test_pre_cutoff_buy_counts_equal_starter_history(self):
        fixture_module = load_starter_test_module()
        starter, cutoff = fixture_module.st, fixture_module.CUTOFF
        extra = [
            ['U1', 'A', '20', 'Buy', '2021-05-31 23:59:59', '1', '1', 'Branch', 'XATH'],  # time part
            ['U1', 'A', '21', 'Buy', '2021-06-01 00:00:01', '1', '1', 'Branch', 'XATH'],  # on cutoff
            ['U3', 'C', '22', 'Buy', '2019-01-01', '1', '1', 'Branch', 'XATH'],
            ['U3', 'C', '23', 'Buy', '2021-03-01', '1', '1', 'Branch', 'XATH'],
            ['U3', 'C', '23', 'Buy', '2021-03-01', '1', '1', 'Branch', 'XATH'],  # exact duplicate
            ['U3', 'C', '-5', 'Buy', '2021-03-02', '1', '1', 'Branch', 'XATH'],  # reconstructed
            ['U3', 'D', '24', 'Sell', '2021-04-01', '1', '1', 'Branch', 'XATH'],
        ]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fixture_module.write_fixture(root)
            with (root / 'transactions.csv').open('a', encoding='utf-8', newline='') as stream:
                csv.writer(stream).writerows(extra)
            assets, _profiles, history, _truth, _end, excluded = starter.load_data(root, cutoff, 30)
            events = starter.scan_recent_events(root, cutoff, assets)
        self.assertGreaterEqual(excluded.get('exact_duplicate_rows', 0), 2)
        self.assertGreaterEqual(excluded.get('reconstructed_initial_position_rows', 0), 2)
        self.assertEqual(dict(history['U3']), {'C': 2})
        self.assertEqual(history['U1']['A'], 2)
        users = set(history) | set(events)
        self.assertTrue({'U1', 'U2', 'U3'} <= users)
        for uid in sorted(users):
            with self.subTest(user=uid):
                derived = Counter(isin for _date, isin in
                                  ranker.pre_cutoff_buys(events.get(uid, ()), assets, cutoff))
                self.assertEqual(derived, Counter(history.get(uid, {})))


if __name__ == '__main__':
    unittest.main()
