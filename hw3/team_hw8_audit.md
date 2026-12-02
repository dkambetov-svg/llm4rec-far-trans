# HW3, шаг 1: аудит трёх HW8-реализаций temporal split

## Область и источники

Аудит выполнен 02.12.2026 в `davidkk/hw3`. `project/far-trans/instructions/homework3.md` прочитан целиком: это трек **Ranker**, сравнение относится к development, не к официальному final benchmark. Выполнен `git fetch hw8target`; ветки не переключались. Код, тесты, подготовка данных и inference **не запускались**. Одноразовые скрипты аудита только разбирали сохранённые JSON и PDF, полученные через `git show`. Изменён только этот документ.

Зафиксированные снимки (все ссылки ниже относятся к ним, а не к текущей рабочей копии):

| Обозначение | Remote ref | Commit |
|---|---|---|
| D | `hw8target/davidkk/hw8-temporal-separation` | `586ad3035076d08ec22354ecf15a0210f67ace56` |
| R | `hw8target/ruslan-myagdeev/hw8-temporal-history-ranker` | `0da4f83fbe234d91be1434cf72e1de8e2f0fba53` |
| G | `hw8target/main`, только `gleb alektorov/` и используемый starter | `71824eb2308269a8c6df4e29f987117c96a72cc1` |

Формат ссылок: `D:путь:строка` означает строку вывода `git show <ref>:<путь> | nl -ba`. Для PDF указывается страница. Введём сокращения путей:

- **DF** = `outputs/hw8/fast_full/` в D;
- **RR** = `report/myagdeev_a08_report.md` в R;
- **GG** = `gleb alektorov/` в G.

Числа ниже взяты из сохранённых JSON/отчётов либо явно помечены как подсчитанные по ним. У R первичные outputs отсутствуют в Git (`R:RR:12`), поэтому его результаты — данные сохранённого отчёта, а не повторная проверка исходных run artifacts. У G PDF прочитан из `git show` через `PyPDF2`; он дополняет JSON сведениями об оборудовании.

## 1. Что на самом деле сравнивается

| Автор | Unified и точное определение split | Эквивалентность фактов / существенные оговорки |
|---|---|---|
| Давид | `canonical_evidence()` строит **одну запись на ISIN**: полные исторические `buy_count`, metadata и даты из последних **15** Buy-событий. Unified содержит все эти записи; `evidence_sections()` относит запись целиком в short-term, если её последняя **сохранённая** дата ≥ `2021-03-03` (cutoff минус **90 дней**), иначе в long-term. Функции: `D:project/far-trans-llm/ranker.py:46–106`, сборка payload/инструкции: `148–176`; параметры фактического запуска: `D:DF/{unified,split}/run_manifest.json:141–146`. | Это **не непересекающееся разбиение отдельных транзакций по датам**: старые даты ISIN могут попасть вместе с новой в short-term; ISIN без даты после last-15 усечения попадает в long-term. Факты и counts между arms одинаковы; меняются группировка и инструкция. Описание «последние 15 событий» в предварительном отчёте неполно: counts/записи охватывают всю историю, усекаются именно датированные события. |
| Руслан | Основной unified называется `mixed`. Основной `split/last_k` помещает **те же** all-history counts в `long_term_preferences`, а последние **15** Buy-событий и `most_recent_buy` — в `short_term_interest`. **Границы по дням в основном сравнении нет**. `prompt_payload()`: `R:project/far-trans-llm/ranker.py:93–149`, особенно `103–104,115–145`; лимит фактического эксперимента: `R:RR:42`. | Это regrouping тех же фактов, не две непересекающиеся истории: недавние покупки входят и в общие counts. Отдельная ablation `split/window`: окно **90 дней**, без last-15 ограничения; меняет состав short-term и убирает `most_recent_buy`, поэтому не чистый formatting-control. `split_history()`: `R:project/far-trans-llm/ranker.py:70–90,119–126`; `R:RR:31,151`. |
| Глеб | Unified называется `flat`. `prompt_pair()` сначала берёт последние **30** Buy-событий, затем разделяет **эти же события** на `< cutoff−90 дней` и `≥ cutoff−90 дней`. Split вставляет заголовки `Long-term purchases` / `Short-term purchases`; порядок и строки покупок не меняются, `assert older + recent == flat`. `G:GG/work/rank.py:17–40`; фактическое описание: `G:GG/submission/alektorov_a08_report.pdf`, с. 2. | Это наиболее буквальная проверка **эффекта заголовков** над непересекающимися частями усечённой истории, но long-term — не вся старая история. Нет полного count-профиля и customer profile. История и кандидаты описаны короче, чем в курсовом ranker; буквенные aliases вместо вывода ISIN. |

## 2. Модель и inference

| Автор | Модель / revision | Precision / backend | `max_new_tokens` | Железо и источник |
|---|---|---|---|---|
| Давид, обе arms DF | `Qwen/Qwen3-1.7B`; requested = resolved `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` | MLX **4-bit**, group size **64**; `mlx_lm.batch_generate`; greedy, thinking off | **160** | Apple Silicon / Metal (`mlx_metal`); точная модель чипа и RAM — **нет данных** в сохранённой конфигурации fast_full. Источники всех полей: `D:DF/{unified,split}/run_manifest.json:121–135`; Apple Silicon: `D:docs/reports/hw8-preliminary-report.md:71`. |
| Руслан, mixed и split/last_k | `Qwen/Qwen3-1.7B`; requested = resolved `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` | **bf16** (`torch.bfloat16`), Hugging Face Transformers **4.57.6**; greedy, thinking off | **512** | Kaggle **Tesla T4**. Сохранённый источник: `R:RR:60–72,76`. Backend реализации: `LocalGenerator`, `R:project/far-trans-llm/runtime.py:13–20,31–37,48–63`; отдельное поле `backend` фактического manifest недоступно. |
| Глеб, flat и split | `HuggingFaceTB/SmolLM2-135M-Instruct`; `12fd25f77366fa6b3b4b768ec3050bf629380bac` | **float32**, CPU; PyTorch / Transformers **4.57.6**, **next-token logits scoring**, не генерация списка | **Не применяется**: один forward pass, `generate()` отсутствует; сохранённое числовое значение — **нет данных** | **Apple M2, 16 GB RAM**, CPU, **4 потока**. Model/revision/hardware/версии: `G:GG/submission/alektorov_a08_report.pdf`, с. 2; model repo: `G:GG/README.md:16`; CPU/dtype: `G:GG/results/timing.json:7–8`; механизм: `G:GG/work/rank.py:62–84`. Фактически resolved revision отдельным manifest не подтверждён. |

У Глеба модель оценивает logits **50 однотокенных букв**, и top-10 получается сортировкой этих scores, а не запросом модели сгенерировать полный ranking (`G:GG/work/rank.py:64–65,75–84`). Поэтому его нулевой invalid rate нельзя напрямую сопоставлять с ошибками генерации JSON у остальных.

## 3. Сохранённые результаты

Все значения nDCG показаны до четырёх знаков. «С покупками» означает **с будущими eligible покупками**, а не просто с историей. Все когорты — 100 / 11: `D:DF/{unified,split}/metrics.json:31–33`; `R:RR:87–88`; `G:GG/results/{flat,split}_metrics.json:12–14`.

| Автор / вариант | nDCG@10, все 100 | nDCG@10, с покупками (11) | Невалидные / fallback | Источник чисел |
|---|---:|---:|---|---|
| Давид — unified | **0.0201** | **0.1827** | сохранённый `raw_invalid_count` **36**, fallback **36**, repairs **0** | nDCG: `D:DF/unified/metrics.json:34–35`; счётчики: `D:DF/unified/run_manifest.json:138–139,253`; fallback независимо подсчитан по `D:DF/unified/final_responses.jsonl`, поле `fallback`, все строки. |
| Давид — split | **0.0151** | **0.1373** | сохранённый `raw_invalid_count` **29**, fallback **29**, repairs **1** | nDCG: `D:DF/split/metrics.json:34–35`; счётчики: `D:DF/split/run_manifest.json:138–139,253`; fallback подсчитан по `D:DF/split/final_responses.jsonl`, все строки; salvage/repair: строка **87** этого файла. |
| Руслан — mixed | **0.0201** | **0.1827** | invalid **22**, fallback **22**; repairs — **нет данных** | `R:RR:87`; равенство invalid/fallback: `78`. |
| Руслан — split/last_k | **0.0231** | **0.2101** | invalid **33**, fallback **33**; repairs — **нет данных** | `R:RR:88,78`. |
| Глеб — flat | **0.0102** | **0.0929** | invalid/error **0**; отдельный `fallback_count` — **нет данных**; из кода и нуля errors следует **0** внутренних fallback | nDCG: `G:GG/results/flat_metrics.json:15–16`; invalid: `G:GG/work/verification.json:21–22`; failures пусты: `G:GG/results/flat_metrics.json:40`; отчёт также указывает Failed **0**: PDF, с. 2. |
| Глеб — split | **0.0105** | **0.0959** | invalid/error **0**; отдельный `fallback_count` — **нет данных**; из кода и нуля errors следует **0** внутренних fallback | nDCG: `G:GG/results/split_metrics.json:15–16`; invalid: `G:GG/work/verification.json:21,23`; failures пусты: `G:GG/results/split_metrics.json:40`; Failed **0**: PDF, с. 2. |

**Не смешивать определения invalid.** В D `fast_ranker.py:214–230` увеличивает `raw_invalid_count` **после** неудачи parser и salvage. Это счётчик окончательно невалидных ответов, а не всех сырых ошибок формата до repair. Split дополнительно содержит один salvaged ответ (источник выше); из одного имени поля нельзя заключить, что сырых проблем было только 29. У G fallback обязательно записывает `error` (`G:GG/work/rank.py:85–91`); нулевые errors + пустые `custom_failures` согласуются с отсутствием fallback, но отдельного сохранённого счётчика нет.

Дополнительный window-v2 Руслана: **0.0201 / 0.1827**, invalid/fallback **27 / 27** (`R:RR:89,78`). Старый window с library drift исключён автором из основного сравнения (`R:RR:90,140–147`); его не следует подменять основной реализацией split.

**Устаревший отчёт D:** `D:docs/reports/hw8-preliminary-report.md:78–87,99` ещё называет split незавершённым. Более поздние сохранённые артефакты содержат обе полные arms: `D:DF/fast_run_summary.json:3–4,18–19`; в каждом `per_user.json` есть 100 записей `llmrank`. Здесь использованы именно полные JSON, не snapshot предварительного отчёта. Времена/rate из summary не используются для сравнения скорости: после resume scope выглядит неоднородным.

## 4. Protocol hash и кандидаты

Полный сохранённый hash **H**:

```text
50efd4aeb415ba6f0c66dd0793a7c2033cdc32a42b86b58eebbca3e81eaf3417
```

| Автор | `protocol_hash` | Совпадают ли кандидаты и исходный порядок? |
|---|---|---|
| Давид | В **fast_full** `metrics.json` и `run_manifest.json` обеих arms — **нет данных**, поля нет. H сохранён **только для baseline**: `D:outputs/hw8/baseline/protocol.json`, поле `protocol_hash`; `D:outputs/hw8/baseline/verification.json:2`. Нельзя выдавать его за сохранённый hash LLM-прогонов. | Внутри пары подтверждается совпадение всех пользовательских `runtime.evidence_hashes` и общего `evidence_aggregate_sha256` = `e577413bac7dea7204fadfa88c80ac231a42ea74a3244a3d9dbdb30d8d068d02` (`D:DF/{unified,split}/run_manifest.json:147–249`). Хешируемый canonical payload включает **упорядоченные** `candidate_ids` и records (`D:project/far-trans-llm/ranker.py:63,80–82`); shuffle выключен (`run_manifest.json:140`). Это проверка по хешам и реализации, не повторное сравнение полных фактических промптов fast_full: они там не сохранены. |
| Руслан | **Нет данных**: значение не приведено в RR, первичные outputs отсутствуют. Отчёт заявляет соответствие baseline protocol и ranker manifests по настройкам/пользователям/data hashes: `R:RR:119`. | Между Kaggle arms совпадают по отчёту: **0** пользователей с различающимися кандидатами (`R:RR:116`). Между локальной средой и Kaggle множества совпадают, но порядок отличается у **5 из 100**, digests `68a3b833a890` и `e7068ca54ca9` (`R:RR:123`). Первичные списки для независимой проверки отсутствуют. |
| Глеб | H одинаков в `G:GG/results/{baseline,flat,split}_metrics.json:2`, также `G:GG/work/verification.json:2`. | По коду `prompt_pair()` pool и mapping создаются один раз для пары (`G:GG/work/rank.py:21–28,37–39`); audit проверяет одинаковый `label_map` (`G:GG/work/audit.py:30–34`), PDF с. 3 сообщает сравнение actual prompts. Но исходные `contexts.jsonl`, `protocol.json` и `inference.jsonl` не сохранены в GG; построчная независимая проверка невозможна. |

Одинаковый H у G и baseline D **не доказывает одинаковые фактические candidate lists между всеми авторами**: starter protocol не хеширует сами candidate lists (`G:project/far-trans/starter.py:327–342`), а R явно обнаружил межмашинный drift порядка. Общекомандное равенство candidates/order по доступным файлам **не установлено**.

## 5. Парная проверка моего fast_full

Расчёт: взять только записи `method == "llmrank"` с `relevant_count > 0` из `D:DF/unified/per_user.json`, соединить со split по `user_id`, сравнивать исходные float **до округления**. Fallback взять из одноимённых `final_responses.jsonl`, не из накопительных промежуточных counters. Никакой переоценки моделью или starter не проводилось.

В таблице `per_user: L` — начало записи `llmrank` в **каждом** из двух `per_user.json` (поля занимают L…L+3); `responses: N` — номер строки пользователя в **каждом** `final_responses.jsonl`. Так у каждого рассчитанного значения есть исходный путь и адрес.

| user_id | Unified | Split | Изменение | Fallback U / S | per_user: L | responses: N |
|---|---:|---:|---|---|---:|---:|
| `870E814DB274CFA95600` | 0.6131 | 0.6131 | нет | да / нет | 1071 | 30 |
| `6BAA2D5FBCCEAB57C473` | 0.5000 | 0.5000 | нет | да / да | 1107 | 31 |
| `94A16DE0F59F24BB77C2` | 0.5000 | 0.0000 | падение | да / нет | 1395 | 39 |
| `6FA5BF73C309CE8E9ED5` | 0.1078 | 0.1078 | нет | да / да | 1611 | 45 |
| `6B15913A38A56CB253E0` | 0.0000 | 0.0000 | нет | нет / да | 1683 | 47 |
| `29C0592F254DB2430C00` | 0.0000 | 0.0000 | нет | да / да | 1719 | 48 |
| `0E72D1BF99E858EEE1AA` | 0.0000 | 0.0000 | нет | да / да | 1755 | 49 |
| `D63DFAE7E53493A5ADD5` | 0.0000 | 0.0000 | нет | нет / да | 2007 | 56 |
| `5087D23F907F90F3DDD1` | 0.2891 | 0.2891 | нет | да / да | 2475 | 69 |
| `8A220D47B1644E4FD349` | 0.0000 | 0.0000 | нет | да / да | 2583 | 72 |
| `5180B50A10AAD1C7D0F8` | 0.0000 | 0.0000 | нет | да / да | 3375 | 94 |

**Итог по 11: вырос — 0, упал — 1, не изменился — 10. Из единственного изменения 1 связано с fallback только в одном варианте.** У `94A16…` unified обрезан и содержит комментарии: ошибка `No JSON array found`, после чего возвращён исходный candidate top-10; split валиден, но имеет нулевой nDCG (`D:DF/{unified,split}/final_responses.jsonl:39`). Это объяснение наблюдаемого pipeline-результата, **не доказательство причинного эффекта самого split** независимо от fallback.

Проверка арифметики по исходным, не округлённым per-user значениям: единственный delta = **−0.5000**, следовательно delta_all = **−0.0050**, delta_nonempty = **−0.0455** после округления; это согласуется с `D:DF/{unified,split}/metrics.json:34–35`. Несовпадение статуса fallback ещё у трёх пользователей (`870E…`, `6B159…`, `D63D…`) **не изменило nDCG** — его нельзя считать дополнительными выигрышами/проигрышами. Равенство unified агрегата CBF не означает тождество всех ranking.

## 6. Почему результаты расходятся и что взять для HW3

Конкретные различия, мешающие трактовать три результата как репликации одного эксперимента:

1. **Разные estimands:** D группирует ISIN по последней сохранённой дате; R/last_k перегруппировывает counts + recent, не делая date partition; G добавляет заголовки к event-level 90-day partition.
2. **Разные входные факты:** 15 датированных событий + полные counts у D/R против 30 событий без counts/profile у G; отличаются metadata и текст инструкций. У R `sort_keys=True` меняет положение блоков относительно candidates (`R:RR:162`; `ranker.py:174`).
3. **Разный inference:** одна Qwen revision у D/R, но MLX 4-bit/160 токенов/salvage против Transformers bf16/512; у G намного меньшая SmolLM2 и scoring букв вместо JSON generation. Отличаются hardware и runtime.
4. **Разные failure paths:** D 36→29 fallback, R 22→33; у G scoring конструктивно избегает ошибок генерации. Поэтому сравниваются fallback-inclusive pipelines, не только «способность LLM учитывать время».
5. **Нестабильный порядок кандидатов между средами** задокументирован R; общекомандное равенство порядка не подтверждено.
6. **Очень мало полезных наблюдений:** 11 future buyers; у D всё падение связано с одним fallback-case. R сообщает выигрыш одного пользователя (`R:RR:102,110–121`), G — тоже одного (`G:GG/work/verification.json:5–7`; PDF, с. 3). Устойчивый общий вывод «split помогает» из этого не следует.

### Рекомендация: основа Руслана — `mixed` vs `split/last_k`

Для общего **контролируемого Ranker-эксперимента HW3** лучше взять R/last_k, **не из-за положительного числа**, а из-за близости исходного mixed к предоставленному HW2 ranker и строгой проверки эквивалентности фактов:

- `test_last_k_split_has_same_facts_as_mixed()` проверяет scalar leaves, обратное восстановление payload и byte-level prompt после замены history-инструкции (`R:project/far-trans-llm/test_ranker.py:466–503`); есть golden mixed, candidate-order, temporal leakage и hash-seed tests (`348–355,421–430,509–516,246–275`). **43 успешных теста** заявлены в `R:RR:113`, но лога в Git нет; здесь тесты не запускались.
- Сохраняются курсовые counts/recent/metadata, модель и revision, классические baselines и candidate-order control; baseline-таблица совпадает с HW2 до четырёх знаков (`R:RR:82–88,117`). Изменение с `last_k` действительно проверяет представление **тех же** фактов. Это не надо называть чистым разбиением всей истории по календарной границе.
- D лучше обеспечен первичными артефактами: полные per-user/response logs, evidence hashes и сохранённый лог **41 tests OK** (`D:outputs/hw8/baseline/test_ranker_phase2.log:43–46`); temporal contracts читаются в `D:project/far-trans-llm/test_temporal_history.py:89–149,159–181`. Но его unified уже отличается от курсового mixed, семантика split record-level, а MLX/salvage — дополнительные отличия от HW2.
- G особенно чист для вопроса **о заголовках при фиксированных событиях**, использует starter evaluation и сохраняет protocol hash, но смена модели, признаки и logits-scoring слишком далеко уводят от предоставленного HW2 генеративного ranker. Есть `audit.py` и его сохранённый результат, однако нет отдельного test-run log / unit tests для `prompt_pair` в GG. PDF с. 3 прямо относит проверку к ассистенту, не к лично воспроизведённой студентом.

**Это рекомендация, не уже принятое решение команды.** До будущего общего запуска следует согласовать именно определение split (структура R или календарное разделение G), заморозить единые полные candidates **и порядок**, сохранить первичные outputs R, actual prompts и полный protocol hash каждого варианта; отдельно логировать raw invalid / repairs / salvage / final fallback. Для HW3 также понадобятся provided LLM comparison, main experiment, focused ablation, failure analysis и личная ручная проверка по `homework3.md:9,15–21`. На этом шаге ничего из этого не запускалось и код не изменялся.
