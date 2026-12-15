# Июль · прогнозы Глеба до открытия целей

15 декабря 2026, 14:04 МСК. Предложение для [общего журнала](../DECISIONS.md). Требуется согласование троих. Цели июля и официальный тест не использовались. Чистый commit `364508a6f95739fd264cdaa0dae509d745a33cbf`. [Среда и транспорт](../../methods/scoring_fusion/RUN.md). SHA-256 среза `6daa6fce5a9c5e152778407d30d045e3042aaf973c14d72d44bf441b454a933e`, пула P2 `b154c973f6c499367f7413e393f800fc67c4308412029903773b6aa56678cf7e`.

По [маю](may_H_L.md) K=L (0.17348704801767068 против 0.17192084595120116 у C), X=S1 и H=H(L,S0). S0 нужен как контроль S1 и источник H. У всех трёх проверены 300 полных перестановок 50 активов, совпадение первых десяти с CSV и отсутствие сбоев. Файлы приватные, от корня outputs/scoring_fusion прогнозы находятся в `<run>/predictions.csv`, порядок в `artifacts/<run>/order.json`.

| Run ID | Роль | Время, с | SHA-256 CSV | SHA-256 order.json |
|---|---|---:|---|---|
| july_S0_v1 | Контроль | 22.014 | `d3f6918fe33410b6eb0401e380433b4c1816eb03acaff3fbc16bb371713876b2` | `764b5e956fbf443e8cdf2d0ace803bbca122f230c1ced28388c5b3e12727fd1d` |
| july_S1_v1 | X | 32.276 | `968751dc5700e4066d3edfc95e40206b28436cb0923e50ede8c643d2ded7254e` | `93a0283e0936fdff0c22dd6f883f124302353d3b9119150805b2c0ef47190828` |
| july_H_L_S0_v1 | H | 25.383 | `863a95c145f987bb0eae871aecb26ce609a262af30ba4ae58b2f6e2d713c5c45` | `b824199809052c7a7b80cb863dadc53b7aab4877eec752c6e831384ec18129c0` |

S0 и S1 используют Qwen3-1.7B BF16 на RTX 3080 Ti, batch 1, seed 42. Проверено совпадение ревизии, токенизатора, входов и промптов. SHA-256 списка хешей промптов `f692bd7ecdb769a900d85be938d3dcab162af00a494038382058ae8fb930a83d`. У S1 тот же [адаптер](may_S1_v1.md), что на мае. Чистый инференс занял 11.564 и 12.668 с. В таблице приведён generation_s с передачей и загрузкой до записи CSV. Для H это сумма времени S0, ранее воспроизведённого L (2.833 с) и удалённого объединения (0.536 с). При точной ничьей потребуется замер в одинаковых условиях.

H использует веса 0.75 для L и 0.25 для S0, смещение 10. У 298 из 300 изменился упорядоченный Top-10 относительно L, в том числе у 224 изменился состав. Качество по этим счётчикам определить нельзя.

## Команды в чистом каталоге запусков

```bash
export PYTHONHASHSEED=0
s=outputs/scoring_fusion
k="$s/peers/classical/outputs/classical/july_L_v1"
python3 -m methods.scoring_fusion.score july_S0_v1 --split july
python3 -m methods.scoring_fusion.score july_S1_v1 --split july --adapter "$s/training/lora_v1/adapter_model.safetensors"
python3 -m methods.scoring_fusion.fusion H july_H_L_S0_v1 "$s/july_S0_v1" --split july --k "$k" --k-sha 58c1298e3c6af14128a07ee0360251190950ea9653fa617db1a8a7258a8b1f3b
```

Для F ожидаем от Давида майский и июльский B, манифесты с сопутствующими файлами и отдельно подтверждённые SHA-256 order.json. Сверить через source, затем выполнить fusion F по [инструкции](../../methods/scoring_fusion/RUN.md). До общей фиксации состава сравнения цели июля остаются закрыты.
