"""Generate the public May table from private, integrity-checked runs."""
from .runs import CONTROLS, POOLS, OUT, compare, read, score, baseline
from pathlib import Path

def main():
    folders = []
    for name in (*POOLS,*CONTROLS):
        folder = OUT/"classical"/("may_"+name)
        if not folder.exists():
            baseline("may",name)
        if not (folder/"metrics.json").exists():
            score(folder)
        folders.append(folder)
    table = compare(folders, True)
    ms = [read(f/"metrics.json") for f in folders]
    best = max(range(3),key=lambda i:(ms[i]["ndcg_at_10"],ms[i]["ceiling"],-i))
    if POOLS[best] != read(Path("configs/frozen.json"))["pool"]:
        raise ValueError("Pool decision changed")
    print("# Май 2021 · предварительная проверка на CPU\n")
    print("Срез с 1 мая до 30 июня исключительно. Все 300 пользователей, 764 допустимых актива.",
          "Данные подготовлены общим скриптом до первого коммита этой версии.",
          "Перед публикацией в статье повторить на чистом коммите.\n")
    print("| Запуск | nDCG@10 все | С покупками | Пары в 50 | Повторы | Новые | Пользователи с попаданием | Верхняя граница |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    for row,m in zip(table,ms):
        fields = [row[0],repr(row[5]),repr(m["ndcg_at_10_nonempty"])]
        if "ceiling" in m:
            fields += [f"{m[a]}/{m[b]}" for a,b in (("in_pool","target_pairs"),
                        ("repeat_hits","repeat_pairs"),("new_hits","new_pairs"),
                        ("users_hit","nonempty_truth_users"))]+[repr(m["ceiling"])]
        else:
            fields += ["—"]*5
        print("| "+" | ".join(fields)+" |")
    print("\nВыбрали **"+POOLS[best]+"** по максимальному среднему первых десяти на всех.",
          "При точном равенстве сравниваем верхнюю границу, затем берём первый из P0, P1, P2.",
          "Повторы означают покупки активов, купленных до отсечки.",
          "Вне пула остаются потенциальные цели. Невозможно вернуть их одной перестановкой.\n")
    print("У 89 пользователей есть цели, у 211 значение равно нулю по протоколу.",
          "Latest Buy or Sell немного выше P2. Это отдельный контроль на полном каталоге.",
          "Эти данные использованы для выбора пула. Они не оценивают эффект LLM или место в GSB.\n")
    print("## SHA-256 исходных CSV прогнозов\n")
    for row in table:
        print(f"- `{row[0]}` — `{row[-1]}`")

if __name__ == "__main__":
    main()
