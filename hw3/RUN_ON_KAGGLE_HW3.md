# HW3: mixed / split / split-neutral на Kaggle T4

Готовые ячейки ноутбука; выполняйте последовательно. В Settings включите
**GPU T4** и **Internet**. Для длительного запуска используйте
**Save Version → Save & Run All (Commit)**: фоновое выполнение сохранённой
версии не зависит от открытой вкладки. Обычная интерактивная сессия может
оборваться. Проверьте доступную GPU-квоту и лимит времени Kaggle.

Оценка по прошлому прогону команды: около **22 с/пользователь на T4**.
Для 3 × 100 вызовов это **6600 с ≈ 110 минут (1 ч 50 мин)** генерации,
плюс установка пакетов, скачивание, загрузка модели для каждого варианта,
подготовка и оценка. Это ориентир, не измерение HW3; cache hits могут уменьшить
число новых вызовов. На этом шаге модель **не запускалась**, Kaggle-ячейки
инференса не проверены реальным запуском.

Настройки сохранены из гайда Руслана: `Qwen/Qwen3-1.7B`, revision
`70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`, `--dtype auto`, CUDA,
`--on-invalid fallback`, `PYTHONHASHSEED=0`, 100 warm-пользователей,
50 CBF-кандидатов, cutoff `2021-06-01`, горизонт 30 дней, последние 15 Buy.
Greedy, thinking off, контекст 8192 и `max_new_tokens=512` заданы кодом,
не несуществующими CLI-флагами. Semantic — значение `--split-labels` по умолчанию.

## 1. Пути и клонирование кода

Замените `<far-trans-dataset>` на имя подключённого Kaggle-датасета.
При необходимости поправьте подпапку `FAR-Trans`: непосредственно в `DATA_DIR`
должны находиться четыре CSV. Код **не** загружается Kaggle-датасетом.

```bash
%%bash
set -euo pipefail
cat > /kaggle/working/hw3_env.sh <<'EOF'
export REPO=/kaggle/working/repo
export PKG=/kaggle/working/repo/project/far-trans-llm
export DATA_DIR='/kaggle/input/<far-trans-dataset>/FAR-Trans'
export PYTHONHASHSEED=0
export DTYPE=auto
EOF
source /kaggle/working/hw3_env.sh
# Не удаляем существующий checkout или результаты при повторном выполнении.
test ! -e "$REPO" || { echo 'STOP: repo already exists; use a fresh session.'; exit 1; }
git clone -b davidkk/hw3 https://github.com/dkambetov-svg/llm4rec-far-trans /kaggle/working/repo
git -C "$REPO" rev-parse HEAD
mkdir -p "$REPO/outputs/hw3"
git -C "$REPO" rev-parse HEAD > "$REPO/outputs/hw3/experiment_commit.txt"
for file in transactions.csv asset_information.csv customer_information.csv close_prices.csv; do
    test -f "$DATA_DIR/$file"
done
```

Напечатанный **полный HEAD** — experiment commit для отчёта. Не делайте
`git pull`, checkout или изменения кода между вариантами. Все дальнейшие
ячейки используют один checkout. Пути `outputs/hw3_mixed` и т. п. ниже
относительны **`$PKG`**, как в гайде Руслана; pre-flight хранится в `$REPO/outputs/hw3/`.

## 2. Зависимости и железо

```bash
%%bash
set -euo pipefail
source /kaggle/working/hw3_env.sh
python -m pip install -q 'torch==2.11.0' 'transformers==4.57.6'
python - <<'PY' | tee "$REPO/outputs/hw3/environment.txt"
import platform
import torch, transformers
print('python', platform.python_version())
print('torch', torch.__version__, 'transformers', transformers.__version__)
assert transformers.__version__ == '4.57.6'
assert torch.cuda.is_available(), 'STOP: CUDA unavailable'
print('gpu', torch.cuda.get_device_name(0))
print('capability', torch.cuda.get_device_capability(0))
print('bf16 supported', torch.cuda.is_bf16_supported())
assert 'T4' in torch.cuda.get_device_name(0), 'STOP: not a T4'
PY
nvidia-smi --query-gpu=name,memory.total,memory.used,driver_version --format=csv \
    | tee -a "$REPO/outputs/hw3/environment.txt"
python -m pip freeze > "$REPO/outputs/hw3/pip_freeze.txt"
```

**Продолжать только если** установка успешна, CUDA доступна, устройство — T4,
а активная версия Transformers — **4.57.6**. Не заменяйте окружение незаметно.
Совместимость wheel `torch==2.11.0` с драйвером Kaggle заранее не гарантируется.

**Риск bf16:** `auto` выбирает bf16 на CUDA, но T4 не имеет нативной поддержки
bf16. Если возникают dtype/kernel ошибки, даже «успешный» процесс может состоять
из fallback. Проверяйте `failures`/raw responses. Такой результат нельзя считать
нормальным выполнением модели. Не переключайте dtype только у одного варианта.
Если нужен float16, это отдельно описываемое отклонение: все три варианта заново
в **новых** папках и с одинаковым dtype; приведённый основной протокол — `auto`.

## 3. Целостность данных и тесты — без модели

```bash
%%bash
set -euo pipefail
source /kaggle/working/hw3_env.sh
cd "$DATA_DIR"
sha256sum transactions.csv asset_information.csv customer_information.csv close_prices.csv
python - <<'PY'
import hashlib, os
from pathlib import Path
expected = {
    'transactions.csv': '358871fa1311a802799df86e56c3d633513566965b01412d058e0f8fbe6cd54b',
    'asset_information.csv': '33f9897b14087068fba53a0bc9e24a0031b096bd3ad3e977e534153f29b7a590',
    'customer_information.csv': 'c4ad52ebca90e32bf3df5eb64f362b7a3437b77d978b22627cc46927fe7064af',
    'close_prices.csv': '6ba1fe8390b31dfb3ab4e3e824910f9e8da4684cb6074cdb82eb6422a323656d',
}
for name, digest in expected.items():
    assert hashlib.sha256((Path(os.environ['DATA_DIR']) / name).read_bytes()).hexdigest() == digest, name
print('CSV SHA256: OK')
PY
cd "$REPO"
python -m unittest discover -s project/far-trans-llm -p 'test_*.py'
python "$PKG/ranker.py" --help
```

**Продолжать только если** четыре SHA256 совпадают, все тесты завершаются `OK`,
а `--help` содержит `--split-labels {semantic,neutral}` и остальные используемые
флаги. Тесты используют mock/fake generators, не настоящую модель.

## 4. Pre-flight всех трёх вариантов — без модели

`hw3/prepare.sh` выполняет `ranker.py --prepare-only` для mixed, split semantic
и split neutral на 100 пользователях. Для каждой папки отдельно экспортирует
starter protocol/contexts; `hw3/check_prepare.py` сравнивает упорядоченных
пользователей, **полные candidate records и порядок**, пересчитывает protocol
hash и восстанавливает одинаковые факты после переименования блоков neutral.
Наличие одного общего protocol hash само по себе не доказывает равенство кандидатов.

```bash
%%bash
set -euo pipefail
source /kaggle/working/hw3_env.sh
cd "$REPO"
printf '%s\n' '{"passed": false}' > outputs/hw3/preflight_gate.json
bash hw3/prepare.sh "$DATA_DIR"
PREP="$REPO/outputs/hw3/prepare"
CHECKS="$REPO/outputs/hw3/prepare_checks"
mkdir -p "$CHECKS"
python "$PKG/hw8_checks/hw8_verify_prep.py" "$DATA_DIR" \
    "$PREP/mixed" "$PREP/split_semantic" "$CHECKS/report.json"
python "$PKG/hw8_checks/hw8_candidate_stability.py" "$DATA_DIR" \
    "$CHECKS/candidates_seed0.json"
cp hw3/prepare_check.json "$CHECKS/three_arm_check.json"
python - <<'PY'
import json, os
from pathlib import Path
root = Path(os.environ['REPO'])
r = json.loads((root / 'outputs/hw3/prepare_checks/report.json').read_text())
print('same_user_order', r['same_user_order'])
print('candidates', r['b_candidates'])
print('long_term', r['c_long_term'])
print('regrouped_bytes_users', r['last_k_regrouped_split_equals_mixed_bytes_users'])
print('truth', r['e_truth'])
assert r['same_user_order'] is True
assert r['cohort_users'] == 100
assert r['split_record_settings'] == [['split', 'last_k']]
assert all(r['key_order_constant_within_format'].values())
for arm in ('a_mixed', 'a_split'):
    assert r[arm]['dated_fields_at_or_after_cutoff_excluding_cutoff_label'] == {}
assert r['b_candidates']['users_with_different_candidate_assets'] == 0
assert r['b_candidates']['candidate_list_sizes'] == {'50': 100}
assert r['b_candidates']['users_where_split_order_differs_from_starter_CBF_order'] == 0
assert all(value == 0 for value in r['c_long_term'].values())
assert r['last_k_regrouped_split_equals_mixed_bytes_users'] == 100
assert r['e_truth']['users_with_nonempty_truth'] == 11
three = json.loads((root / 'hw3/prepare_check.json').read_text())
assert three['passed'] is True
assert all(arm['user_count'] == 100 for arm in three['arms'].values())
print('three-arm check: PASS; protocol_hash', three['protocol_hash'])
for name, arm in three['arms'].items():
    print(name, 'average_prompt_characters', arm['average_prompt_characters'])
(root / 'outputs/hw3/preflight_gate.json').write_text(json.dumps({
    'passed': True,
    'experiment_commit': (root / 'outputs/hw3/experiment_commit.txt').read_text().strip(),
}) + '\n')
PY
```

**Продолжать только если** все assertions прошли: порядок пользователей одинаков,
различающихся candidate lists — **0**, все счётчики long-term mismatches — **0**,
byte-level восстановление mixed из split — **100**, future buyers — **11**,
трёхсторонняя проверка `passed=true` (включая neutral, order и protocol hash).
Сохраните candidate digest, напечатанный stability script. Его отличие от локального
не запрещает внутреннее сравнение Kaggle, если три Kaggle-варианта совпадают,
но требует раскрытия межмашинного drift. До этого этапа веса не загружаются.

## 5. Обёртка инференса: новая папка, полный wall time, логи

Следующая ячейка **только создаёт** Python-обёртку; модель не вызывается.
Она нужна, чтобы не смешать время `model.generate` с полным временем процесса.
Выходные папки создаются эксклюзивно: существующая папка вызывает STOP.
При повторном запуске используйте новую сессию либо новые имена **во всех
ячейках и сборщике**, не удаляя старые результаты.

```bash
%%bash
set -euo pipefail
cat > /kaggle/working/run_hw3.py <<'PY'
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import transformers

assert transformers.__version__ == '4.57.6', 'STOP: transformers drift'
assert os.environ['PYTHONHASHSEED'] == '0'
assert os.environ['DTYPE'] == 'auto', 'STOP: main protocol requires dtype auto'
repo = Path(os.environ['REPO'])
pkg = Path(os.environ['PKG'])
assert subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=repo, text=True).strip() == (
    repo / 'outputs/hw3/experiment_commit.txt').read_text().strip(), 'STOP: commit changed'
gate = json.loads((repo / 'outputs/hw3/prepare_checks/three_arm_check.json').read_text())
assert gate['passed'] is True, 'STOP: pre-flight not passed'
gate = json.loads((repo / 'outputs/hw3/preflight_gate.json').read_text())
assert gate['passed'] is True, 'STOP: full pre-flight not passed'
assert gate['experiment_commit'] == (repo / 'outputs/hw3/experiment_commit.txt').read_text().strip()
variants = {
    'mixed': ('hw3_mixed', ['--history-format', 'mixed']),
    'split': ('hw3_split', ['--history-format', 'split', '--short-term-mode', 'last_k']),
    'split_neutral': ('hw3_split_neutral', ['--history-format', 'split',
                                        '--short-term-mode', 'last_k', '--split-labels', 'neutral']),
}
name, options = variants[sys.argv[1]]
out = pkg / 'outputs' / name
out.mkdir(parents=True, exist_ok=False)
command = [sys.executable, 'ranker.py', '--data-dir', os.environ['DATA_DIR'],
           '--output-dir', str(out), '--max-users', '100', '--candidate-count', '50',
           '--cutoff', '2021-06-01', '--horizon-days', '30', '--history-events', '15',
           '--model', 'Qwen/Qwen3-1.7B',
           '--revision', '70d244cc86ccca08cf5af4e1e306ecf908b1ad5e',
           '--allow-download', '--device', 'cuda', '--on-invalid', 'fallback',
           '--dtype', os.environ['DTYPE'], *options]
started = time.perf_counter()
with (out / 'process.log').open('w') as log:
    completed = subprocess.run(command, cwd=pkg, stdout=log, stderr=subprocess.STDOUT)
wall = time.perf_counter() - started
(out / 'run_timing.json').write_text(json.dumps({
    'wall_seconds': wall, 'exit_code': completed.returncode,
    'scope': 'ranker subprocess: data preparation + model load/download + generation + evaluation/output',
    'experiment_commit': (repo / 'outputs/hw3/experiment_commit.txt').read_text().strip(),
}, indent=2) + '\n')
print(name, 'exit_code', completed.returncode, 'full_wall_seconds', round(wall, 2))
raise SystemExit(completed.returncode)
PY
```

Полный wall time не включает установку зависимостей и предыдущий pre-flight.
Если только первый процесс скачивает модель, это объясняет часть различий wall
time. `process.log` содержит ошибки; не публикуйте raw logs/промпты без проверки.

## 6. Инференс mixed → `$PKG/outputs/hw3_mixed`

**Эта и следующие две ячейки запускают модель; локально сейчас не выполнять.**
Перед **каждым** запуском активная версия Transformers проверяется заново.

```bash
%%bash
set -euo pipefail
source /kaggle/working/hw3_env.sh
python -c "import transformers; print('transformers', transformers.__version__); assert transformers.__version__ == '4.57.6'"
python /kaggle/working/run_hw3.py mixed
```

## 7. Инференс split semantic → `$PKG/outputs/hw3_split`

```bash
%%bash
set -euo pipefail
source /kaggle/working/hw3_env.sh
python -c "import transformers; print('transformers', transformers.__version__); assert transformers.__version__ == '4.57.6'"
python /kaggle/working/run_hw3.py split
```

## 8. Инференс split neutral → `$PKG/outputs/hw3_split_neutral`

```bash
%%bash
set -euo pipefail
source /kaggle/working/hw3_env.sh
python -c "import transformers; print('transformers', transformers.__version__); assert transformers.__version__ == '4.57.6'"
python /kaggle/working/run_hw3.py split_neutral
```

Не считайте процесс завершённым по наличию папки: нужны `exit_code=0`, metrics,
manifest и полный набор пользователей. Генерационные ошибки могут быть пойманы
политикой fallback, поэтому нулевой exit code не означает нулевой failure rate.

## 9. Одна ячейка: полная таблица и архив

Таблица печатает **все методы из каждого metrics.json**, включая четыре baseline,
`candidate_order_first10` и соответствующий LLM-вариант. Invalid/repair/failures,
dtype/versions и времена — **уровень LLM-arm**, не отдельные измерения baseline;
они повторены в строках для удобства. `нет данных` не заменяется нулём.

```bash
%%bash
set -euo pipefail
source /kaggle/working/hw3_env.sh
cd "$PKG"
python - <<'PY' | tee "$REPO/outputs/hw3/results_table.txt"
import json
from pathlib import Path

runs = {'hw3_mixed': 'llmrank', 'hw3_split': 'llmrank_split',
        'hw3_split_neutral': 'llmrank_split_neutral'}
def fmt(value):
    return 'нет данных' if value is None else f'{value:.4f}'
def show(value):
    return 'нет данных' if value is None else str(value)
print('run | method | users | nonempty | nDCG_all | nDCG_nonempty | raw_invalid | repairs | failures | requested_dtype | dtype | torch | transformers | generation_s | full_wall_s')
for run, llm in runs.items():
    folder = Path('outputs') / run
    metrics = json.loads((folder / 'metrics.json').read_text())
    manifest = json.loads((folder / 'run_manifest.json').read_text())
    timing = json.loads((folder / 'run_timing.json').read_text())
    assert timing['exit_code'] == 0, f'STOP: incomplete {run}'
    required = {'popularity', 'cbf', 'latest_buy', 'latest_buy_or_sell',
                'candidate_order_first10', llm}
    assert required <= metrics.keys(), f'STOP: missing methods {run}'
    assert all(v['users'] == 100 for v in metrics.values()), f'STOP: not 100 users {run}'
    rt = manifest['runtime']
    log = folder / 'generations.jsonl'
    calls = [json.loads(line) for line in log.read_text().splitlines() if line.strip()] if log.exists() else None
    # Filled according to LoggedGenerator's on-disk schema; see timing scope below.
    new_calls = [call for call in calls if call['cache_hit'] is False] if calls is not None else None
    seconds = [call['response'].get('seconds') for call in new_calls] if new_calls is not None else None
    generation_s = (sum(seconds) if seconds is not None
                    and all(isinstance(s, (int, float)) for s in seconds) else None)
    for method, value in sorted(metrics.items()):
        row = [run, method, value['users'], value['nonempty_truth_users'],
               fmt(value['ndcg_at_10']), fmt(value['ndcg_at_10_nonempty']),
               rt.get('raw_invalid_count'), rt.get('parse_repair_count'),
               len(manifest['failures']) if 'failures' in manifest else None,
               rt.get('requested_dtype'), rt.get('dtype'), rt.get('torch_version'),
               rt.get('transformers_version'), fmt(generation_s), fmt(timing.get('wall_seconds'))]
        print(' | '.join(show(x) for x in row))
    print('scope', run, 'new_logged_calls', None if new_calls is None else len(new_calls),
          'cache_hits', rt.get('cache_hits'), 'revision', rt.get('resolved_revision'))
    print('full time scope:', timing['scope'])
PY
tar czf /kaggle/working/hw3_outputs.tgz \
    -C "$REPO" outputs/hw3 \
    -C "$PKG" outputs/hw3_mixed outputs/hw3_split outputs/hw3_split_neutral \
    -C /kaggle/working hw3_env.sh run_hw3.py
ls -lh /kaggle/working/hw3_outputs.tgz
```

`generation_s` — сумма `response.seconds` **новых вызовов** (`cache_hit=false`) из `generations.jsonl`:
cache hits повторно не учитываются. Это время вокруг `model.generate`, без
загрузки модели; включает извлечение/декодирование ответа, но не подготовку/токенизацию
промпта. Новые output dirs
исключают межзапусковое переиспользование, но одинаковые промпты внутри одного
варианта могут дать cache hits. Не складывайте времена baseline из повторённых
колонок. Отдельных измерений подготовки и model load здесь нет: сообщайте это,
а не вычисляйте их разностью как точное измерение.
Неудачные вызовы, выбросившие исключение до записи `LoggedGenerator`, не имеют
сохранённого `response.seconds`: их время входит только в full wall time,
а не в сумму логированных генераций. Pre-flight не измеряет токены; переполнение
контекста при inference тоже может превратиться в fallback — проверяйте failures.

Скачайте `/kaggle/working/hw3_outputs.tgz` из Output сохранённой версии ноутбука.
Архив содержит raw responses, candidate/user IDs и cache — для командного аудита,
не для открытой публикации. В отчёт переносите значения из файлов: все nDCG
fallback-inclusive, а не «чистое качество LLM». Проверьте сохранённые версии,
revision, одинаковые baselines и рассмотрите причины failures перед выводами.

## Локальная проверка этого гайда

Локально выполнен `python project/far-trans-llm/ranker.py --help`: используемые
флаги существуют. Все **9 bash-ячеек** прошли `bash -n`. Ячейка pre-flight из
раздела 4 выполнена на локальных FAR-Trans с заменой путей `REPO`, `PKG`,
`DATA_DIR`: exit code **0**, HW8 assertions прошли, трёхсторонний `passed=true`,
по **100** пользователей. Средние длины: mixed **13879.87**, semantic **14116.87**,
neutral **14064.87** символа. Protocol hash:
`50efd4aeb415ba6f0c66dd0793a7c2033cdc32a42b86b58eebbca3e81eaf3417`.
CUDA/install и инференс локально **не** выполнялись. Эти проверки не доказывают
работоспособность модельного inference или wheel на Kaggle.
