# HW3: командный Ranker и абляция названий блоков

Основа: `ruslan-myagdeev/hw8-temporal-history-ranker`, commit
`0da4f83fbe234d91be1434cf72e1de8e2f0fba53`.

- `mixed` — исходный курсовой промпт Руслана.
- `split --short-term-mode last_k --split-labels semantic` — те же факты,
  сгруппированные в `long_term_preferences` / `short_term_interest`.
- `split --short-term-mode last_k --split-labels neutral` — те же факты,
  ключи `block_a` / `block_b` и нейтральная инструкция; метод
  `llmrank_split_neutral`. Это абляция **семантических названий и инструкции**,
  не календарного окна и не состава истории.

По умолчанию `--split-labels semantic`: прежний промпт не меняется.
Для `mixed` флаг ничего не меняет; `neutral` с `window` не поддерживается.
Сортировка JSON по ключам сохранена, поэтому переименование блоков может
изменить их положение относительно остальных полей. Длина промпта также
меняется; абляция не отделяет эти эффекты от смысла названий.

## Воспроизведение без модели

Из корня репозитория:

```bash
python -m unittest discover -s project/far-trans-llm -p 'test_*.py'
bash hw3/prepare.sh /path/to/FAR-Trans
```

`prepare.sh` использует `PYTHONHASHSEED=0`, cutoff `2021-06-01`, окно
30 дней, 100 warm-пользователей, 50 кандидатов, последние 15 Buy-событий.
Для каждого варианта независимо выполняются `starter.py export-prompts`
и `ranker.py --prepare-only`; модель не загружается и не вызывается.
Имя и revision модели передаются только как настройки будущего запуска.

Локальные промпты, contexts и protocol сохраняются в
`outputs/hw3/prepare/{mixed,split_semantic,split_neutral}/` и исключены из Git.
Публичный результат проверки — `hw3/prepare_check.json`: только агрегаты,
флаги проверок и protocol hash, без ISIN и ID пользователей. Средняя длина —
число символов Python `len(prompt)`, а не байты или токены. Проверка повторяется:

```bash
python hw3/check_prepare.py
```

Старый HW8 Давида сохранён отдельно; запуск описан в
`project/far-trans-llm/legacy_hw8_david/README.md`. `ranker_original.py`
не используется и не изменён. На этом шаге нет результатов модельного inference.
