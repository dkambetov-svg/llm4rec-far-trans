"""Generate Markdown from verified local receipts. No recomputation of scores."""
from shared.protocol import sha
from shared.runs import inspect_run,read
from .fusion import ROOT,frozen,source
from .more import K_SHA

NAMES=("S2","S3","S4","S5","M4","M4Q","M8","M7","Q4","Q8","R4","R8","V","V0")


def ledger():
    meta,rows,_=frozen("may")
    assert len(rows)==300
    lines=["# Дополнительные опыты · все 300 пользователей мая","",
           "Источник — [журнал запусков](extended.md). Модель H использует L и сигнал из той же строки. "
           "Сравнение с L парное. У 89 пользователей есть цели. Интервалы описательные, без поправки на поиск по моделям. "
           "Когорты, пул и SHA входов проверены. Цели июля и GSB здесь не используются.","",
           "| Модель | Прямой nDCG | H | H с целями | Δ H−L | 95% интервал | Лучше / хуже / равно | Изменены десятки / состав |",
           "|---|---:|---:|---:|---:|---|---:|---:|"]
    hardware=["","## Стоимость","",
              "Время обучения и прогона модели в секундах. Сетевой обмен, загрузка весов и объединение в эти два столбца не входят. "
              "S2–S5 включают 100 дополнительных диагностических примеров. Для больших моделей compute_s включает токенизацию. "
              "Для V и V0 измерен общий запуск. Пик относится к инференсу, в байтах по torch.cuda.max_memory_allocated.","",
              "| Сигнал | Параметры базы | Обучаемые | Обучение | Прогон | Пик GPU |",
              "|---|---:|---:|---:|---:|---:|"]
    files=["","## Происхождение","",
           "Полные порядки лежат в outputs/scoring_fusion/artifacts/<run>/order.json. "
           "Рядом в outputs/scoring_fusion/<run> хранятся predictions.csv и remote_metrics.json. "
           "Для адаптера указан SHA-256 весов. Остальным указан SHA ревизии. У H источники проверены по хешам порядков. "
           "Commit отражает состояние при записи. Команды и порядок экспериментов см. в журнале.","",
           "| Run | Commit | SHA-256 CSV | SHA-256 порядка | Веса или ревизия |",
           "|---|---|---|---|---|"]
    pending=[]
    for name in NAMES:
        direct=ROOT/f"may_{name}_v1"
        hybrid=ROOT/f"may_H_L_{name}_v1"
        if not (hybrid/"paired_L.json").exists():
            pending.append(name)
            continue
        d=read(direct/"config.json")
        h=read(hybrid/"config.json")
        if h["control"]["order_sha256"]!=K_SHA or h["signal"]["order_sha256"]!=d["order_sha256"]:
            raise ValueError("lineage")
        for f,comparison in ((direct,"C"),(hybrid,"L")):
            m=inspect_run(f)
            _,src,fail=source(f,meta,rows,"H")
            metrics=read(f/"remote_metrics.json")
            paired=read(f/("paired_"+comparison+".json"))
            if fail or metrics["users"]!=300 or metrics["predictions_sha256"]!=m["files"]["predictions.csv"]:
                raise ValueError("coverage")
            if abs(metrics["ndcg_at_10"]-paired["score"])>1e-14:
                raise ValueError("nDCG")
            weights=d.get("adapter_sha",d["revision"]) if f==direct and name!="V0" else "—"
            files.append(f'| {f.name} | {m["git"][:8]}{"*" if m["dirty"] else ""} | `{metrics["predictions_sha256"]}` | `{src["order_sha256"]}` | {weights} |')
        x=read(direct/"remote_metrics.json")["ndcg_at_10"]
        r=read(hybrid/"paired_L.json")
        low,high=r["interval"]
        lines.append(f'| {name} | {x:.8f} | {r["score"]:.8f} | {r["nonempty"]:.6f} | {r["delta"]:+.6f} | [{low:+.6f}, {high:+.6f}] | {r["wins"]} / {r["losses"]} / {r["ties"]} | {h["changed_vs_control"]} / {h["set_changed_vs_control"]} |')
        t=read(direct/"runtime.json")
        training=ROOT/"training"/("extra_"+name if name.startswith("S") else name)
        stats={}
        if "adapter_sha" in d:
            stats=read(training/"training.json")
            if sha(training/"adapter_model.safetensors")!=d["adapter_sha"] or read(training/"verified.json")["adapter_sha"]!=d["adapter_sha"]:
                raise ValueError("adapter mismatch")
        if name!="V0" and sha(ROOT/"artifacts"/direct.name/"raw.json")!=d["raw_sha"]:
            raise ValueError("raw SHA")
        if name=="V0":
            hardware.append("| V0 | TF-IDF | 0 | 0 | совместно с V | — |")
            continue
        hardware.append(f'| {name} | {t["params"]} | {stats.get("trainable",0)} | {stats.get("train_s",0):.2f} | {t.get("compute_s",t.get("inference_s")):.2f} | {t["peak_bytes"]} |')
    if pending:
        lines.extend(["","Нет полной парной сверки для "+", ".join(pending)+"."])
    files.extend(["","Звёздочка означает dirty=true в манифесте. В процессе запусков в корне появился посторонний неотслеживаемый image.png. Он не использовался и в Git не добавлялся. Точное состояние всех незакоммиченных файлов задним числом восстановить нельзя. Для повторения использовать зафиксированные исходники, SHA входов и адаптеров."])
    return "\n".join(lines+hardware+files)+"\n"


if __name__=="__main__":
    print(ledger(),end="")
