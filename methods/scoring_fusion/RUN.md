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
