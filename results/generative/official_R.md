# official_R · Ranker преподавателя (R) на GSB

[Журнал](README.md) · [Инструкция R](../../methods/generative/REFERENCE.md) · [official A/B/D](july_official_gen_v1.md)

## Запись

- **Дата и время МСК:** 15–16 декабря 2026, первая сессия примерно 19:27–21:30 (оборвалась), продолжение около 00:50–01:00 16 декабря. **Автор:** Давид. **Проверяющий:** не назначен.
- **Цель:** контроль R для таблицы C1: штатный Ranker из комплекта GSB на 433 пользователях без изменений кода.
- **Код и команда:** `far_trans_llm_baselines/ranker.py` из `info/data/FAR_Trans_GSB_Final_433_v2` без изменений, команда из [REFERENCE.md](../../methods/generative/REFERENCE.md): `--users-file users.txt --cutoff 2021-09-01 --horizon-days 60 --candidate-count 50 --model Qwen/Qwen3-1.7B --revision 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e --device cuda --on-invalid fallback`. Пул R — 50 кандидатов CBF из комплекта, не P2.
- **Среда:** Google Colab, Tesla T4, torch 2.14.1+cu130, transformers 4.57.6. Скрипт задаёт bfloat16 на CUDA; на T4 BF16 эмулируется, отсюда около 22 с на пользователя. Модель скачана заранее через `snapshot_download` той же ревизии, потому что скрипт по умолчанию работает без сети.
- **Обрыв и продолжение:** первая сессия Colab оборвалась до завершения. Продолжение запущено в новый каталог `gsb_ranker_R2` с копией `generation_cache` первой сессии. Ключ кеша штатного `LoggedGenerator` включает промпт, модель, ревизию, устройство, dtype и версии torch и transformers, поэтому подставлены только ответы, полученные при тех же настройках. Во втором журнале 359 вызовов генератора: 312 из кеша, 47 новых. Полное время генерации по двум сессиям не измерено, для сравнения скорости этот запуск не используется.
- **Проверка поставки:** `fkn_final_evaluate.py` на `reference_metrics/predictions.csv` с `--method latest_buy` дал 0.5017324973355878.
- **Файлы (приватно, Google Drive):** `gsb_ranker_R2/` с predictions.csv, run_manifest.json, ranker_responses.jsonl, final_responses.jsonl, generations.jsonl, metrics.json. SHA-256 predictions.csv `88769a1c5f92214c85c2e64c1d0a1ef6fb9940cf62044c82ccb868410d6e85f5`, protocol_sha256 оценщика `6bd2b7ef52c4e213f82537c73247e8d920ffcaa8430bff7153015ec23ea764a9`.

## Результат

Официальный оценщик на одном многометодном CSV:

```bash
python3 fkn_final_evaluate.py --data-dir "$DATA" --predictions gsb_ranker_R2/predictions.csv --method llmrank
python3 fkn_final_evaluate.py --data-dir "$DATA" --predictions gsb_ranker_R2/predictions.csv --method candidate_order_first10
```

| Метод | Пул | N | nDCG@10 | Δ к исходному порядку пула |
|---|---|---|---|---|
| CBF, первые 10 (candidate_order_first10) | CBF-50 | 433 | 0.19189156453440592 | — |
| R, llmrank с fallback | CBF-50 | 433 | 0.19786572328445057 | +0.00597415874994465 |

Значение candidate_order_first10 совпало со штатным CBF, как требует инструкция.

**Ответы R (ranker_responses.jsonl, 433 строки):**

| Исход | Пользователи |
|---|---|
| Валидный ответ, используется ранжирование модели | 61 |
| Fallback: ISIN вне списка кандидатов | 242 |
| Fallback: повтор ISIN | 56 |
| Fallback без генерации: промпт превышает бюджет контекста | 74 |
| Ошибки CUDA, RuntimeError, OOM в журналах | 0 |
| Исправлен синтаксис JSON | 0 |

Итого полный fallback у 372 из 433 (86%). Весь сдвиг R относительно CBF создают 61 валидный ответ. Для сравнения, наш шаблон `gen_v1` на тех же 433 пользователях дал 399 валидных ответов и 0 запросов сверх лимита ([official A/B/D](july_official_gen_v1.md)). Сравнивать nDCG R с A/B/D напрямую нельзя: у них разные пулы кандидатов (CBF-50 и P2) и разные промпты.

**Проверка автора.** Давид проверил число строк ответов (433), счётчики ошибок, отсутствие RuntimeError и OOM в трёх журналах, совпадение candidate_order_first10 с CBF и SHA predictions.csv в выводе оценщика. Помощь AI: команды и текст записи подготовлены с помощью Claude. Проверка другим участником ещё не проводилась.

## Решение

Использовать R как внешний контроль в таблице C1 и в статье с пометкой о 86% fallback и о другом пуле. Код R не менялся. Ограничения: обрыв сессии с продолжением по кешу, эмуляция BF16 на T4, время генерации не сопоставимо с другими запусками.
