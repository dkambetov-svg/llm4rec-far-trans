# GSB · прогнозы классики, собственная оценка не запускалась

[Журнал](README.md) · 15 декабря 2026, коммит `1ce58cb`, `dirty: false`, Python 3.12.13, LightGBM 4.7.0

Прогнозы созданы до выбора финалиста и до решения по июлю. **Evaluator на собственных файлах не запускался, labels.json для GSB не существует.** L и параметры зафиксированы на мае, после этого их не меняли. Срез official — 433 клиента, 785 активов, `shared.check official` пройден, SHA `d950877a…`.

## Четыре эталона

Списки сравнены с reference_metrics/predictions.csv преподавателя. Совпали все десять позиций у всех 433 клиентов. Поэтому опубликованные значения относятся и к нашим спискам. Для C2 evaluator нужно запустить на собственных файлах после выбора финалиста.

| Метод | Совпало списков | nDCG@10 преподавателя | SHA-256 нашего predictions.csv |
|---|---:|---:|---|
| popularity | 433 / 433 | 0.21638089490466908 | `1845005d4561a916718f9f5bc95b012036238436e992af2459161e3b42b54479` |
| cbf | 433 / 433 | 0.19189156453440592 | `70be2531fb0968d1708f498061913f48c7ef30826ecace8a81f08c209007bb69` |
| latest_buy | 433 / 433 | 0.5017324973355878 | `644308772cabdaa5f488fcd80222f332e649586836a0fc6b790010a472dfc94e` |
| latest_buy_or_sell | 433 / 433 | 0.4875304836369749 | `0961c261b98622bd26e66d32a18f6911e9035cee1702fd07c7b531d670a661e8` |

## L, без оценки

| Файл | SHA-256 |
|---|---|
| official_L_v1/predictions.csv | `1672f49fc9a898a4e82011f358b9cda6444a7965dd2269919bb8399b68f0ab4a` |
| artifacts/official_L_v1/order.json, порядок K | `483e299eeb44c22fcd485cec206116693e7141b5bd9e5bab5a7466bb44744cf2` |
| Пул P2 | `5bcd33657fde31af79bf3de80e090dfcba15de102919613e472e6d72cb930997` |

В каждом CSV 4330 строк и заголовок. Время прогноза L — 3.6 с от загрузки модели и среза до порядка.

## Модель L для сдачи

Папка `outputs/submission_classical/L_v1` содержит model.txt, train.json, README.md и SHA256SUMS. В Git модель не входит. SHA model.txt — `7c2cd2bf69234c79a7d54f283e7bc6afdcc498f1c3f548bb197f79ec2dda8b11`. Прикладывать её нужно, только если финалист использует L. Загрузка проверена в отдельном чистом клоне на том же компьютере, order.json и predictions.csv совпали побайтно.

## Команды

```bash
python -m methods.classical.lf shared prepare official
python -m shared.check official
python -m shared baseline official popularity cbf latest_buy latest_buy_or_sell
python -m methods.classical.predict L_v1 official official_L_v1
# Только после записи финалиста в results/DECISIONS.md
python -m shared score --frozen outputs/classical/official_popularity outputs/classical/official_cbf outputs/classical/official_latest_buy outputs/classical/official_latest_buy_or_sell outputs/classical/official_L_v1
```
