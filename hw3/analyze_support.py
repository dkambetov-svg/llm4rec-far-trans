"""Read-only, standard-library support for the HW3 analysis orchestrator.

No inference modules are imported. Source policy belongs to the provided starter,
not to this report helper. Markdown deliberately renders only typed numbers,
known labels and six-character user prefixes, never raw artifacts or errors.
"""
from __future__ import annotations

from collections import Counter
from datetime import date
import hashlib
import importlib.util
import math
from pathlib import Path
import re


ARMS = ('mixed', 'split', 'neutral')
METHOD_ARMS = {'llmrank': 'mixed', 'llmrank_split': 'split',
               'llmrank_split_neutral': 'neutral', **{a: a for a in ARMS}}
SOURCE_FILES = ('transactions.csv', 'asset_information.csv',
                'customer_information.csv', 'close_prices.csv')
# git show hw8target/ruslan-myagdeev/hw8-temporal-history-ranker:report/myagdeev_a08_report.md
# lines 78–108, commit 0da4f83fbe234d91be1434cf72e1de8e2f0fba53.
# These are reported, rounded results, NOT independently available raw artifacts.
RUSLAN_SOURCE = ('report/myagdeev_a08_report.md@'
                 '0da4f83fbe234d91be1434cf72e1de8e2f0fba53')
RUSLAN_TABLE1 = {
    'mixed': {'ndcg_all': .0201, 'ndcg_nonempty': .1827, 'fallback_count': 22},
    'split': {'ndcg_all': .0231, 'ndcg_nonempty': .2101, 'fallback_count': 33},
}
RUSLAN_TABLE2 = (
    ('870E81', 'valid', 'valid', .6131, .6131),
    ('6BAA2D', 'fallback', 'fallback', .5000, .5000),
    ('94A16D', 'fallback', 'fallback', .5000, .5000),
    ('6FA5BF', 'fallback', 'fallback', .1078, .1078),
    ('6B1591', 'valid', 'valid', .0000, .3010),
    ('29C059', 'fallback', 'fallback', .0000, .0000),
    ('0E72D1', 'fallback', 'fallback', .0000, .0000),
    ('D63DFA', 'valid', 'fallback', .0000, .0000),
    ('5087D2', 'fallback', 'fallback', .2891, .2891),
    ('8A220D', 'fallback', 'fallback', .0000, .0000),
    ('5180B5', 'fallback', 'fallback', .0000, .0000),
)


def _module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ValueError('Source loader unavailable')
    module = importlib.util.module_from_spec(spec)
    # SourceFileLoader.exec_module may write __pycache__; source execution via
    # the importlib loader keeps this read-only even when bytecode is enabled.
    source = spec.loader.get_source(name)
    if source is None:
        raise ValueError('Source loader unavailable')
    exec(compile(source, str(path), 'exec'), module.__dict__)
    return module


def load_source_data(data_dir, cutoff, end_exclusive, expected_hashes):
    """Verify all four files before delegating parsing/policy to starter.load_data."""
    try:
        if not isinstance(expected_hashes, dict) or set(expected_hashes) != set(SOURCE_FILES):
            raise ValueError
        start, end = date.fromisoformat(cutoff), date.fromisoformat(end_exclusive)
        horizon = (end - start).days
        if horizon <= 0 or start.isoformat() != cutoff or end.isoformat() != end_exclusive:
            raise ValueError
    except (TypeError, ValueError):
        raise ValueError('Invalid source manifest or evaluation window') from None
    data_dir = Path(data_dir)
    try:
        for name in SOURCE_FILES:
            expected = expected_hashes[name]
            if not isinstance(expected, str) or not re.fullmatch(r'[0-9a-f]{64}', expected):
                raise ValueError
            digest = hashlib.sha256()
            with (data_dir / name).open('rb') as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b''):
                    digest.update(block)
            if digest.hexdigest() != expected:
                raise ValueError
    except (OSError, ValueError):
        raise ValueError('Source data hash verification failed') from None
    try:
        root = Path(__file__).resolve().parents[1]
        # Import the existing adapter without changing sys.path or invoking its
        # cohort/candidate-ranking pipeline. Its adjacent starter is authoritative.
        adapter = _module('hw3_source_data_adapter',
                          root / 'project' / 'far-trans-llm' / 'data_adapter.py')
        starter_path = Path(adapter.__file__).resolve().parent.parent / 'far-trans' / 'starter.py'
        starter = _module('hw3_source_starter', starter_path)
        assets, profiles, history, truth, actual_end, _excluded = starter.load_data(
            data_dir, cutoff, horizon)
        if actual_end != end_exclusive:
            raise ValueError
        return {'history': {uid: Counter(counts) for uid, counts in history.items()},
                'truth': {uid: set(truth.get(uid, ()))
                          for uid in set(profiles) | set(history) | set(truth)},
                'eligible_assets': set(assets)}
    except Exception:
        raise ValueError('Source data loading failed') from None


def _number(value):
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value))


def _prefix(value):
    return value if isinstance(value, str) and re.fullmatch(r'[A-Za-z0-9]{6}', value) else None


def _status(value):
    return value if value in ('valid', 'fallback', 'failure', 'invalid', 'missing') else None


def _matches(actual, expected, score=False):
    if actual is None or expected is None:
        return False
    if score:
        return _number(actual) and _number(expected) and f'{actual:.4f}' == f'{expected:.4f}'
    return actual == expected


def compare_ruslan(summary_rows, nonempty_rows, invalid=None):
    """Compare rounded report results; absent data never counts as a match."""
    summaries = {METHOD_ARMS.get(r.get('method')): r for r in summary_rows}
    invalid = invalid or {}
    table1 = []
    for arm, expected in RUSLAN_TABLE1.items():
        row = summaries.get(arm, {})
        measured = {key: row.get(key) for key in ('ndcg_all', 'ndcg_nonempty')}
        measured['fallback_count'] = invalid.get(arm, {}).get('fallback_count')
        measured = {k: v if _number(v) else None for k, v in measured.items()}
        matches = {k: _matches(measured[k], v, k.startswith('ndcg'))
                   for k, v in expected.items()}
        table1.append({'method': arm, 'expected': dict(expected), 'measured': measured,
                       'matches': matches, 'match': all(matches.values())})
    observed = {}
    for row in nonempty_rows:
        prefix = _prefix(row.get('user'))
        if prefix:
            observed[prefix] = row
    expected_rows = {p: {'mixed': {'status': ms, 'ndcg': mn},
                         'split': {'status': ss, 'ndcg': sn}}
                     for p, ms, ss, mn, sn in RUSLAN_TABLE2}
    prefixes = list(expected_rows) + sorted(set(observed) - set(expected_rows))
    table2 = []
    for prefix in prefixes:
        expected = expected_rows.get(prefix)
        actual = observed.get(prefix)
        measured = None if actual is None else {
            arm: {'status': _status(actual.get(arm, {}).get('status')),
                  'ndcg': (actual.get(arm, {}).get('ndcg')
                           if _number(actual.get(arm, {}).get('ndcg')) else None)}
            for arm in ('mixed', 'split')}
        matches = {arm: {key: _matches(
            measured[arm][key] if measured else None,
            expected[arm][key] if expected else None, key == 'ndcg')
            for key in ('status', 'ndcg')} for arm in ('mixed', 'split')}
        table2.append({'prefix': prefix, 'expected': expected, 'measured': measured,
                       'matches': matches,
                       'match': all(v for fields in matches.values() for v in fields.values())})
    return {'source': RUSLAN_SOURCE, 'table1': table1, 'table2': table2}


def render_markdown(report):
    """Render the orchestrator contract without exposing paths, IDs or raw text."""
    lines = ['# HW3: анализ трёх вариантов', '',
             'Пустая будущая история даёт 0 в среднем по всем пользователям; '
             'nonempty означает непустую будущую историю. '
             'Отрицательная парная разность означает ухудшение второго варианта; '
             '«нет данных» не означает ноль или совпадение.', '']

    def num(value, score=False):
        if not _number(value):
            return 'нет данных'
        return f'{value:.4f}' if score or isinstance(value, float) else str(value)

    def yes(value):
        return 'да' if value is True else ('нет' if value is False else 'нет данных')

    def user(value):
        return _prefix(value) or 'нет данных'

    def status(value):
        return _status(value) or 'нет данных'

    def table(headers, rows):
        lines.append('| ' + ' | '.join(headers) + ' |')
        lines.append('| ' + ' | '.join('---' for _ in headers) + ' |')
        lines.extend('| ' + ' | '.join(row) + ' |' for row in rows)
        lines.append('')

    lines.extend(['## Итоговые метрики', ''])
    table(['Метод', 'Пользователи', 'Nonempty', 'nDCG все', 'nDCG nonempty'], [
        [r['method'], num(r.get('users')), num(r.get('nonempty_users')),
         num(r.get('ndcg_all'), True), num(r.get('ndcg_nonempty'), True)]
        for r in report.get('summary', []) if r.get('method') in tuple(METHOD_ARMS) + (
            'popularity', 'cbf', 'latest_buy', 'latest_buy_or_sell', 'candidate_order_first10')])
    lines.extend(['## Проверки', ''])
    check_labels = {'same_users': 'Одинаковые пользователи',
                    'same_truth_counts': 'Одинаковые размеры truth',
                    'baseline_metrics_equal': 'Метрики baseline совпадают',
                    'baseline_predictions_equal': 'Ранжирования baseline совпадают',
                    'aggregate_metrics_match': 'Агрегаты воспроизведены',
                    'unique_user_prefixes': 'Префиксы уникальны',
                    'users': 'Число пользователей', 'nonempty_users': 'Число nonempty',
                    'expected_cohort': 'Ожидаемая выборка 100/11',
                    'source_data_available': 'Исходные данные проверены'}
    table(['Проверка', 'Результат'], [
        [check_labels.get(k, f'Проверка {i}'), yes(v) if type(v) is bool else num(v)]
        for i, (k, v) in enumerate(report.get('checks', {}).items(), 1)])
    lines.extend(['## Парные различия', ''])
    paired = report.get('paired', {})
    for key, label in (('split_minus_mixed', 'split − mixed'),
                       ('neutral_minus_split', 'neutral − split')):
        item = paired.get(key, {})
        lines.extend(['### ' + label, ''])
        table(['Выборка', 'Пары', 'Средняя разность', '> 0', '= 0', '< 0'], [
            [label2, num(item.get(group, {}).get('users')),
             num(item.get(group, {}).get('mean_difference'), True),
             *[num(item.get(group, {}).get(k)) for k in ('positive', 'zero', 'negative')]]
            for group, label2 in (('all', 'Все'), ('nonempty', 'Nonempty'))])

        def ranks(value):
            if not isinstance(value, list):
                return 'нет данных'
            return ', '.join(str(v) for v in value if type(v) is int and 1 <= v <= 10) or 'нет попаданий'

        table(['Изменившийся nonempty', 'Было', 'Стало', 'Ранги mixed', 'Ранги split', 'Ранги neutral'], [
            [user(r.get('user')), num(r.get('from_ndcg'), True), num(r.get('to_ndcg'), True),
             *[ranks(r.get('hit_ranks', {}).get(a)) for a in ARMS]]
            for r in item.get('changed_nonempty', [])])
    lines.extend(['## Пользователи с будущими покупками', ''])
    table(['Префикс', 'mixed статус', 'mixed nDCG', 'split статус', 'split nDCG',
           'neutral статус', 'neutral nDCG'], [
        [user(r.get('user')), *[v for a in ARMS for v in (
            status(r.get(a, {}).get('status')), num(r.get(a, {}).get('ndcg'), True))]]
        for r in report.get('nonempty_users', [])])
    lines.extend(['## Невалидные ответы и fallback', ''])
    invalid = report.get('invalid', {})
    table(['Метод', 'Raw invalid', 'Parse repair', 'Fallback', 'Failure', 'Fallback nonempty'], [
        [a, *[num(invalid.get(a, {}).get(k)) for k in (
            'raw_invalid_count', 'parse_repair_count', 'fallback_count', 'failure_count',
            'nonempty_fallback_count')]] for a in ARMS])
    lines.append('Невалидны во всех трёх вариантах: ' + num(report.get('invalid_all_three')) + '.\n')
    table(['Метод', 'Вне кандидатов', 'Дубликаты', 'Длина', 'Нет JSON', 'Прочее'], [
        [a, *[num(invalid.get(a, {}).get('errors', {}).get(k)) for k in (
            'outside_candidates', 'duplicates', 'wrong_length', 'no_json', 'other')]] for a in ARMS])
    table(['Метод', 'Чужие активы', 'Из прошлых Buy', 'Доля из прошлых Buy'], [
        [a, *[num(invalid.get(a, {}).get('outside_candidate_history', {}).get(k), k == 'fraction')
              for k in ('foreign_isins', 'historical_foreign_isins', 'fraction')]] for a in ARMS])
    lines.extend(['Доля считается по различным парам (пользователь, чужой актив): '
                  'число таких пар с прошлым Buy / число всех чужих пар. '
                  'Это не доля вхождений и не среднее пользовательских долей. '
                  'При отсутствии покрытия исходными данными доля неизвестна, а не равна нулю.', ''])
    lines.extend(['## Совпадение с первыми 10 кандидатами', ''])
    coverage = report.get('coverage', {})
    table(['Метод', 'Все: знаменатель', 'Совпали', 'Доля всех', 'Valid: знаменатель',
           'Совпали valid', 'Доля valid'], [
        [a, *[num(coverage.get(a, {}).get(k), 'fraction' in k) for k in (
            'users', 'same_candidate_top10_count', 'same_candidate_top10_fraction',
            'valid_users', 'valid_same_candidate_top10_count',
            'valid_same_candidate_top10_fraction')]] for a in ARMS])
    lines.extend(['Сравнивается точный порядок top-10. Знаменатели: все пользователи '
                  'и только пользователи с valid-ответом соответственно; fallback не является valid.', ''])
    lines.extend(['## Время', ''])
    timing = report.get('timing', {})
    table(['Метод', 'Новые вызовы', 'Cache hits', 'Генерация, с', 'Wall, с'], [
        [a, *[num(timing.get(a, {}).get(k), k.endswith('seconds')) for k in (
            'new_call_count', 'cache_hits', 'generation_seconds', 'wall_seconds')]] for a in ARMS])
    lines.extend(['Время генерации суммирует только записанные новые вызовы, без повторного '
                  'учёта cache hits. Ошибочные незаписанные вызовы не покрыты логом; '
                  'cache hits не описывают всё wall-время. Генерация не равна полному '
                  'времени запуска, загрузки модели или анализа.', ''])
    lines.extend(['## Сверка с отчётом Руслана', '',
                  'Источник: `' + RUSLAN_SOURCE + '`. Это опубликованные округлённые '
                  'таблицы, не проверка исходных артефактов. Сравнение nDCG — до 4 знаков. '
                  'Отсутствующие строки и значения не считаются совпадением.', ''])
    comparison = report.get('ruslan_comparison', {})
    table(['Метод', 'Поле', 'Отчёт Руслана', 'Измерено', 'Совпало'], [
        [r['method'], label, num(r.get('expected', {}).get(k), k.startswith('ndcg')),
         num(r.get('measured', {}).get(k), k.startswith('ndcg')),
         yes(r.get('matches', {}).get(k))]
        for r in comparison.get('table1', []) if r.get('method') in ('mixed', 'split')
        for k, label in (('ndcg_all', 'nDCG все'), ('ndcg_nonempty', 'nDCG nonempty'),
                         ('fallback_count', 'Fallback'))])
    table(['Префикс', 'Метод', 'Статус отчёт', 'Статус факт', 'nDCG отчёт', 'nDCG факт',
           'Статус совпал', 'nDCG совпал', 'Строка совпала'], [
        [user(r.get('prefix')), a,
         status((r.get('expected') or {}).get(a, {}).get('status')),
         status((r.get('measured') or {}).get(a, {}).get('status')),
         num((r.get('expected') or {}).get(a, {}).get('ndcg'), True),
         num((r.get('measured') or {}).get(a, {}).get('ndcg'), True),
         yes(r.get('matches', {}).get(a, {}).get('status')),
         yes(r.get('matches', {}).get(a, {}).get('ndcg')), yes(r.get('match'))]
        for r in comparison.get('table2', []) for a in ('mixed', 'split')])
    lines.extend(['## Ограничения и предупреждения', '',
                  'Отсутствие улучшения не доказывает эквивалентность; улучшение на '
                  'малой nonempty-выборке не доказывает общий эффект. Fallback смешивает '
                  'эффект промпта с поведением базового порядка. Эти метрики не измеряют '
                  'доходность или пригодность инвестиций.', ''])
    warnings = report.get('warnings', [])
    if warnings:
        lines.append('Автоматических предупреждений: ' + str(len(warnings)) +
                     '. См. структурированные коды в JSON-отчёте; сырой текст здесь не выводится.')
        warning_labels = {
            'COHORT_DIFFERS_FROM_EXPECTED_100_11': 'Выборка отличается от ожидаемых 100 пользователей / 11 nonempty.',
            'SOURCE_DATA_UNAVAILABLE_OR_UNVERIFIED': 'Исходные данные недоступны или не прошли проверку; ранги попаданий и история чужих активов не проверены.',
            **{'ARCHIVED_CANDIDATES_INCOMPLETE_' + a.upper():
               'Неполное покрытие сохранёнными кандидатами: ' + a + '.' for a in ARMS}}
        lines.extend('- ' + warning_labels[w] for w in warnings
                     if isinstance(w, str) and w in warning_labels)
    else:
        lines.append('Автоматических предупреждений нет; ограничения выше сохраняются.')
    return '\n'.join(lines) + '\n'
