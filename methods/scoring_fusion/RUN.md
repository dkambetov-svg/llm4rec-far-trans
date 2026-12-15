# Воспроизведение скоринга Глеба

Все команды из корня репозитория в bash. См. [подготовку входов](../../shared/README.md) и [план](README.md). Локально нужны Git и Python 3.10+ со стандартной библиотекой. На учебной машине использована штатная среда Python 3.12.3, torch 2.8.0+cu128, CUDA 12.8 и transformers 4.57.6 с safetensors. Нужна одна свободная RTX 3080 Ti с BF16. Не устанавливать пакеты в общее окружение. Реализация LoRA в lora.py использует штатный PyTorch и собственные имена тензоров. Загружать через verify.py и score.py.

## Работа через SSH

Открыть доверенную SSH-сессию с проверкой ключа сервера, без проброса ключей и портов. Локальный управляющий сокет должен быть доступен только владельцу. Пример для заранее проверенного адреса в переменной COURSE_HOST.

```bash
ssh -F /dev/null -a -x -o ClearAllForwardings=yes -o StrictHostKeyChecking=yes -o IdentityAgent=none -o PubkeyAuthentication=no -M -S "$HOME/.ssh/llm4rec-gleb.sock" -fN "$COURSE_HOST"
```

В ~/qwen3-1.7b нужны .venv и model с REVISION 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e. Код воркера и входы идут через stdin. Для Qwen используются короткие публичные названия, категории, относительные дни, частоты и позиции, для обучения также позиции положительных примеров train. При восстановлении передаётся проверенный адаптер. Для объединения нужны позиции и признак сбоя. Временный каталог в /dev/shm удаляется при штатном выходе. Общая учётная запись не обеспечивает изоляцию от других пользователей этой записи. После работы закрыть соединение через `ssh -F /dev/null -S "$HOME/.ssh/llm4rec-gleb.sock" -O exit course-gpu`.

Для удалённой сверки майских H и nDCG запустить `python3 -m methods.scoring_fusion.remote_may outputs/scoring_fusion/peers/classical/outputs/classical/may_L_v1`. Для nDCG передаются только число целей и десять флагов попадания на строку. Ниже приведены также исторические команды локального аудита и shared score/compare для воспроизводимости. Они не входят в новый удалённый запуск.

Для проверки уже проведённых запусков на исходном компьютере не перегенерируйте существующие каталоги. Эти команды не требуют GPU и не читают июль или official.

```bash
python3 -m methods.scoring_fusion.audit may_S0_v1 may_H_S0_v1
python3 -m methods.scoring_fusion.audit may_S1_v1 may_H_S1_v1
python3 -m methods.scoring_fusion.summary
```

## Команды

Запускать в свежем рабочем каталоге со срезами. Имена уже завершённых запусков защищены от перезаписи. Исходные commit приведены для прослеживаемости чисел. При повторе на исходном компьютере задавать новые имена для каждого run, включая каталог обучения.

```bash
set -eu
export PYTHONHASHSEED=0
python3 -m unittest discover -s shared
python3 -m unittest discover -s methods/scoring_fusion
python3 -m shared.check may train1 train2 train3 train4 train5
python3 -m shared.may > outputs/check_may.md
diff -u results/MAY.md outputs/check_may.md
s=outputs/scoring_fusion
python3 -m methods.scoring_fusion.score may_S0_v1
python3 -m methods.scoring_fusion.fusion H may_H_S0_v1 "$s/may_S0_v1"
python3 -m shared score "$s/may_S0_v1" "$s/may_H_S0_v1"
python3 -m methods.scoring_fusion.audit may_S0_v1 may_H_S0_v1
```

Пилоты обучают отдельные копии адаптера. На tiny проверить рост разрыва после 24 шагов, на bench проверить время и память. Для bench выбран самый длинный по размеру сериализованных признаков пример из оставшихся и ещё 31. Это приближение длины, максимальную длину токенов полного опыта записываем отдельно. На full начинаем с нулевой матрицы B и обучаемся одну эпоху. В Git веса не публикуются.

```bash
python3 -m methods.scoring_fusion.train tiny tiny_v2
python3 -m methods.scoring_fusion.train bench bench_v1
python3 -m methods.scoring_fusion.train full lora_v1
python3 -m methods.scoring_fusion.verify "$s/training/lora_v1"
python3 -m methods.scoring_fusion.score may_S1_v1 --adapter "$s/training/lora_v1/adapter_model.safetensors"
python3 -m methods.scoring_fusion.fusion H may_H_S1_v1 "$s/may_S1_v1"
python3 -m shared score "$s/may_S1_v1" "$s/may_H_S1_v1"
python3 -m methods.scoring_fusion.audit may_S1_v1 may_H_S1_v1
python3 -m shared compare outputs/classical/may_P2 "$s"/may_{S0,H_S0,S1,H_S1}_v1
```

## Прогнозы коллег

Для каждого источника получить неизменённый каталог запуска shared.runs.record и файл `outputs/<направление>/artifacts/<run>/order.json`. Для B — десять позиций, для K — весь порядок 50. Хеш order.json должен совпасть с order_sha256 в config.json или передаваться отдельно через --signal-sha и --k-sha. Получать хеш у автора запуска. Для H при K=C ничего передавать не требуется. При K=L пересчитать H на CPU для всех X. Пример команд после получения файлов с указанными именами

```bash
python3 -m methods.scoring_fusion.fusion F may_F_v1 outputs/generative/may_B_v1 --signal-sha "${B_SHA:?Ожидается SHA-256 order.json от Давида}"
python3 -m methods.scoring_fusion.fusion H may_H_L_S0_v1 "$s/may_S0_v1" --k outputs/classical/may_L_v1
python3 -m methods.scoring_fusion.fusion H may_H_L_S1_v1 "$s/may_S1_v1" --k outputs/classical/may_L_v1
```

Аудит audit.py специально проверяет майский случай K=C. Для K=L сверить отдельные счётчики changed_vs_control и set_changed_vs_control с порядком L. Для F число ошибок унаследовано из B. Диагностические варианты привязки и порядка строк генерируются только в мае. Для следующего среза у score и fusion задаётся --split и новый run ID. Не оценивать июль и не запускать GSB до решений из [журнала](../../results/DECISIONS.md). Для официального контроля измерить полное время от входов до записи predictions.csv без майских диагностик. Встроенный generation_s для мая включает диагностические примеры и передачу по сети до вызова record. Для H он суммирует затраты источников и объединения.


### Проверенные передачи

Порядок Руслана воспроизведён из кода 9cd8106. Точные команды и адрес изолированной копии указаны в [журнале H(L,X)](../../results/scoring_fusion/may_H_L.md). Для повторной проверки сохранённых результатов достаточно команды ниже.

```bash
python3 -m methods.scoring_fusion.check_l outputs/scoring_fusion/peers/classical/outputs/classical/may_L_v1
```

Ветка Давида 40e94c4 записывает хеш исходного журнала в config.json и хеш прогнозов в выводе replay. Для F дополнительно нужен именно SHA-256 файла order.json. Получить его вместе с приватным артефактом. Не подставлять SHA журнала или CSV. На ветке с обоими модулями для проверки совместимости выполнить `python3 -m methods.scoring_fusion.check_replay`. Для изолированной копии ниже проверяем только синтетические примеры. Успешная проверка не заменяет оценку F.

```bash
PYTHONPATH="$PWD/outputs/scoring_fusion/peers/generative" python3 -m methods.scoring_fusion.check_replay
```

## Сравнение июля после передачи артефактов

После расширенной серии предлагаем 17 строк. В приватном каталоге outputs нужны исходные каталоги record трёх ролей, а также order.json для L, B и M4 в соответствующих artifacts. Можно задать другой общий корень флагом --root. Срез берётся из outputs/slices/july. Для передачи хранить структуру каталогов и исходные манифесты. Не публиковать config.json Давида с построчными диагностическими данными. Имена запусков заданы в july.location.

1. Получить B, подтвердить его хеш у Давида и выполнить объединение. Затем проверить все строки без чтения целей. Первая команда требует SSH, вторая проверяет файлы локально.

```bash
export PYTHONHASHSEED=0
python3 -m methods.scoring_fusion.fusion F july_F_v1 outputs/generative/july_B_v1 --split july --signal-sha "${B_JULY_SHA:?Нужен подтверждённый хеш порядка B}"
python3 -m methods.scoring_fusion.july
```

2. Сверить CSV с журналами участников. Проверить commit, параметры, число строк, время и возвраты по каждой строке. Скрипт проверяет контрольные методы, общий журнал A/B/D, источники H и F, параметры объединения и общие входы S0 и S1. После согласования всех трёх участников заполнить раздел перед июлем в results/DECISIONS.md и добавить отдельной строкой последнюю строку вывода `July roster SHA-256 <хеш>` без оформления. Отпечаток включает исходные манифесты. Изменение состава требует новой проверки. Хеш сам по себе не подтверждает согласия.
3. Только после этой фиксации на открытой SSH-сессии выполнить `python3 -m methods.scoring_fusion.july --frozen`. Для удалённого расчёта передаются число целей, маски попаданий в десятке, признаки изменения списка, количество полных возвратов и, при необходимости, сопоставимые времена. Привязка к ID остаётся локальной. Сохранить результат приватно. Это расчёт для выбора по июлю. Официальный evaluator запускается отдельно.
4. В таблице S5 соответствует X, H использует L и M4 BF16. S0 и S1 оставлены как контроли. У H изменения измерены относительно L, у остальных относительно P2. Претендент с нулём изменённых списков исключается из LLM-выбора. Отдельно записать лучшую классику, ближайшего конкурента и B минус A. Значение needs_comparable_timing означает точную ничью. После повторного замера в одинаковых условиях добавить к команде --times с путём к JSON вида `{"A": 10.1, "B": 10.3}` в секундах для всех связанных методов. Числа здесь условные. При равном времени применяются возвраты и порядок из плана. Не открывать GSB до фиксации победителя и официальных сравнений.

При изменении фактического состава до открытия целей обновить список и тесты совместно с командой. Запрещено подменять отсутствующие прогнозы синтетическими.

## Переносимый S1

Для передачи проверенной версии lora_v1 из исходной приватной папки собрать отдельный комплект один раз. Первая команда выполняет упаковку на компьютере владельца. Она не перезаписывает готовый каталог. Вторая команда нужна для независимой проверки после получения двух файлов, подготовки may и открытия SSH-сеанса.

```bash
export PYTHONHASHSEED=0
s=outputs/scoring_fusion
python3 -m methods.scoring_fusion.adapter "$s/training/lora_v1" "$s/release/s1"
python3 -m methods.scoring_fusion.check_adapter "$s/release/s1"
```

Переносить только adapter_model.safetensors и adapter_config.json вместе в отдельной папке. Имена тензоров и формат описаны в lora.py и adapter.py, загрузчик собственный PyTorch. Для score передать `--adapter outputs/scoring_fusion/release/s1/adapter_model.safetensors`. Исходные группы, логи, веса базы и каталоги обучения для этого не требуются. Модуль проверяет точный SHA-256 версии из журнала. Для нового обучения с отличающимися весами использовать обычные train и verify, сохранить собственный журнал и отдельно описать разницу.

При совпадении аппаратной и программной среды check_adapter ожидает идентичные 400 логитов. При отличии проверить версии, SDPA, BF16, batch size и промпт до интерпретации метрик. В Git комплект не добавлять. Передавать только по согласованному с командой каналу.
