# Июль · прогнозы классики, оценка не запускалась

[Журнал](README.md) · 15 декабря 2026, коммит `8e40ec5`, `dirty: false`, Python 3.12.13, LightGBM 4.7.0

Прогнозы сохранены до фиксации списка командой. **Метрики не считались, метки июля не просматривались.** Файл labels.json создан общим скриптом при подготовке среза. Срез july — 300 пользователей, 774 актива, `shared.check july` пройден, SHA `6daa6fce…`.

| Запуск | SHA-256 predictions.csv |
|---|---|
| july_P0 | `90a63788bbe6372a3af805f9b4fe1ce43a090cd326fe298dd52af8acd74f57e2` |
| july_P1 | `524fd98423bac83c78f6f92633eacccc452bba2ab96af44f420026c7ca22a5e9` |
| july_P2 | `2b2bed0540edf79522c8ec0c9ded3d0fe3c2d14c7f908cde63ef7553b09102ec` |
| july_popularity | `737098b45db0577273b96d575c5de2b992488d8e7c82cd504ec70454c8f90010` |
| july_cbf | `6d6963e4bd4cc2fd9ff43ceb9a2c03e14d5145691d8c651662e0ec1bec831c52` |
| july_latest_buy | `71f40284adcdb2dbc6eb3fdb338484deaa89e9a65e6c30998f357e3579391e04` |
| july_latest_buy_or_sell | `d46a55a12a6f3d4a7d08076859275088386f2c91d17d52b281b8311c03a84d73` |
| july_L_v1 | `9c0a94e26ae38be99c3ba71cfd2deb5e9400b874d0382f063051fc3985da8bd8` |

**K для июля.** `outputs/classical/artifacts/july_L_v1/order.json`, SHA `58c1298e3c6af14128a07ee0360251190950ea9653fa617db1a8a7258a8b1f3b`, пул P2 `b154c973f6c499367f7413e393f800fc67c4308412029903773b6aa56678cf7e`. Модель L_v1 та же, что на мае, время прогноза 3.9 с.

```bash
python -m methods.classical.lf shared prepare july
python -m shared.check july
python -m shared baseline july P0 P1 P2 popularity cbf latest_buy latest_buy_or_sell
python -m methods.classical.predict L_v1 july july_L_v1
# Только после записи решения в results/DECISIONS.md
python -m shared score --frozen outputs/classical/july_P? outputs/classical/july_popularity outputs/classical/july_cbf outputs/classical/july_latest_buy outputs/classical/july_latest_buy_or_sell outputs/classical/july_L_v1
```
