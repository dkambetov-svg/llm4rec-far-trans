# Репликация R после фиксации итогового метода

Запуск из корня проекта в одной сессии bash. Для контрольного Latest Buy модель не нужна.

```bash
set -e
export PYTHONHASHSEED=0
ROOT="$PWD"
DATA="$ROOT/data/FAR-Trans"
GSB="$ROOT/info/data/FAR_Trans_GSB_Final_433_v2"
cd "$GSB" || exit 1
```

```bash
# Сначала проверить поставку на эталоне Latest Buy, ожидается 0.5017324973355878
python3 fkn_final_evaluate.py --data-dir "$DATA" \
  --predictions reference_metrics/predictions.csv --method latest_buy
```

```bash
# Отдельный контроль R после фиксации метода. При локальном пути к модели сверить REVISION.
python3 far_trans_llm_baselines/ranker.py --data-dir "$DATA" \
  --output-dir "$ROOT/outputs/gsb_ranker_R" --users-file users.txt \
  --cutoff 2021-09-01 --horizon-days 60 --candidate-count 50 \
  --model Qwen/Qwen3-1.7B --revision 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e \
  --device cuda --on-invalid fallback
python3 fkn_final_evaluate.py --data-dir "$DATA" \
  --predictions "$ROOT/outputs/gsb_ranker_R/predictions.csv" --method llmrank
```

До запуска убедись, что каталог вывода новый и зависимости установлены по far_trans_llm_baselines/requirements-optional.txt из комплекта GSB. При локальных весах подставь каталог в --model и убери --revision только после проверки ревизии. После команд вернись в корень через `cd "$ROOT"`.

Сохрани исходный многометодный CSV, stdout оценщика с --method llmrank, run_manifest.json, журналы ranker_responses.jsonl и final_responses.jsonl, длительность и хеши. Проверь исключения RuntimeError в журнале. Штатный fallback может скрыть инфраструктурный сбой. Для контроля R также оцени candidate_order_first10 из того же файла и сравни со штатным CBF. Многометодный CSV остаётся в приватном архиве проверки.
