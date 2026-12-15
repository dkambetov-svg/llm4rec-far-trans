# Объединение с подтверждённым K=L

15 декабря, до расчёта H(L,X). Ветка Руслана feature/classical, commit 9cd81060a2fb39220b082e42e315df0bc1d5f494. На всех 300 майских пользователях L = 0.17348704801767068 превышает C = 0.17192084595120116. Следовательно, по общему правилу K=L и в отборе участвуют H(L,S0) и H(L,S1). Ранее измеренные H(C,X) остаются проверкой отключения L. Порядок на входе Qwen всегда P2. Формула, веса и выбор прямого X не меняются.

Независимо воспроизвели обучение L и предсказания на локальной машине через код коллеги в отдельном каталоге. Версии LightGBM 4.7.0 и Python 3.12.8. С опубликованным журналом Руслана совпали все три SHA-256.

- Модель L — `7c2cd2bf69234c79a7d54f283e7bc6afdcc498f1c3f548bb197f79ec2dda8b11`
- Полный порядок K — `3468e4abc4d7d1b482e01355fc254448f70bef86ec533161ea65f7510afd11f5`
- CSV L — `908a1065850238c583ca613a3355d2acfca1c373a1374b9391ecab755979113e`

В изолированной копии feature/classical воспроизвести команды из results/classical/may_L_v1.md с уже подготовленными train1–5 и may. Путь K должен указывать на приватный каталог с manifest.json и predictions.csv, рядом требуется artifacts/may_L_v1/order.json.

```bash
export PYTHONHASHSEED=0
s=outputs/scoring_fusion
k="$s/peers/classical/outputs/classical/may_L_v1"
for x in S0 S1; do
  python3 -m methods.scoring_fusion.fusion H "may_H_L_${x}_v1" "$s/may_${x}_v1" --k "$k" --k-sha 3468e4abc4d7d1b482e01355fc254448f70bef86ec533161ea65f7510afd11f5
  python3 -m shared score "$s/may_H_L_${x}_v1"
done
python3 -m methods.scoring_fusion.check_l "$k"
```
