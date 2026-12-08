import csv
import math
import statistics
from pathlib import Path

from docx import Document
from lxml import etree


ROOT = Path(__file__).resolve().parents[1]
MAIN = ROOT / "results/stage2/20261126T172702Z-current-code-benchmark"
DIAG = ROOT / "results/stage2/20261102T152833Z-diagnostics"
OUTPUT = ROOT / "docs/report-stage2-rerun.docx"


def load(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_medians(medians, runs, keys):
    require(
        len({tuple(row[k] for k in keys) for row in medians}) == len(medians),
        "Duplicate median configuration",
    )
    for row in medians:
        group = [x for x in runs if all(x[k] == row[k] for k in keys)]
        require(
            len(group) == 3 and {x["repeat"] for x in group} == {"1", "2", "3"},
            "Each configuration must retain three repeats",
        )
        times = [float(x["time_s"]) for x in group]
        require(all(math.isfinite(t) and t > 0 for t in times), "Invalid compute time")
        require(statistics.median(times) == float(row["time_s"]), "Median mismatch")


data, runs = load(MAIN / "medians.csv"), load(MAIN / "runs.csv")
diag, diagnostic_runs = load(DIAG / "medians.csv"), load(DIAG / "runs.csv")
require(len(data) == 36 and len(runs) == 108, "Incomplete main series")
require(
    len(diag) == 21 and len(diagnostic_runs) == 63, "Incomplete historical diagnostics"
)
verify_medians(data, runs, ("n", "length", "mode", "ranks"))
verify_medians(
    diag, diagnostic_runs, ("kind", "mode", "ranks", "placement", "pretouch")
)
expected = {
    (str(n), str(length), mode, str(ranks))
    for n in (128, 256, 512)
    for length in (1.0, math.pi)
    for mode, ranks in [
        ("seq", 1),
        ("mpi", 1),
        ("mpi", 4),
        ("mpi", 8),
        ("mpi", 16),
        ("mpi", 32),
    ]
}
require(
    {(x["n"], x["length"], x["mode"], x["ranks"]) for x in data} == expected,
    "Unexpected main configurations",
)
for row in data:
    base = next(
        x
        for x in data
        if (x["n"], x["length"], x["mode"]) == (row["n"], row["length"], "seq")
    )
    require(
        math.isclose(
            float(row["speedup"]),
            float(base["time_s"]) / float(row["time_s"]),
            rel_tol=1e-12,
        ),
        "Speedup mismatch",
    )
    group = [
        x for x in runs if all(x[k] == row[k] for k in ("n", "length", "mode", "ranks"))
    ]
    require(row["repeats"] == "3", "Incorrect repeat count")
    require(
        all(
            x[k] == row[k] == base[k]
            for x in group
            for k in ("dt", "error_final", "error_max_time")
        ),
        "Error or time-step mismatch",
    )
for relative in (
    "Makefile",
    "src/common.h",
    "src/sequential.c",
    "src/mpi.c",
    "tests/mpi_checks.py",
    "tests/test_wave.py",
):
    require(
        (MAIN / "source" / relative).read_bytes() == (ROOT / relative).read_bytes(),
        "Measured snapshot differs from current file: " + relative,
    )

doc = Document(ROOT / "docs/report-stage2.docx")
original = Document(ROOT / "docs/report-stage1.docx")


def replace(prefix, text):
    matches = [p for p in doc.paragraphs if p.text.startswith(prefix)]
    require(len(matches) == 1, "Ambiguous report paragraph: " + prefix)
    paragraph = matches[0]
    require(bool(paragraph.runs), "Missing paragraph formatting")
    paragraph.runs[0].text = text
    for run in paragraph.runs[1:]:
        run.text = ""


replace(
    "Измерения выполнены на Starling:",
    "Основная серия выполнена 26 ноября 2026 г. на Starling, на выделенном целиком узле pg8: Intel Xeon Gold 6336Y, 2 сокета по 24 физических ядра, SMT2. GCC 10.3.1, MPICH 4.3.0; одинаковые флаги seq и MPI: -O3 -std=c99 -Wall -Wextra -pedantic. Для каждой из 36 конфигураций — один исключенный прогрев и три измеряемых повтора: 36 прогревов и 108 измерений. N=128, 256, 512; L=1 или π; K=20; шаг τ из раздела 1. Решатели запускались последовательно, без параллельных проверок affinity; одновременно работало не более 32 физических ядер.",
)
replace(
    "В таблицах T — медиана трех повторов;",
    "В таблицах T — медиана трех повторов; S — отношение медиан при тех же N и L. Ошибка δ определена в разделе 4 как максимум абсолютной ошибки по физической сетке и слоям 0…20 (error_max_time); error_final — только последний слой. Во всех 144 запусках обе ошибки совпали, а все 21 значение трассы совпали с соответствующим seq точно. Исключение error из таймера не устраняет его влияния на состояние памяти и кэшей.",
)
replace(
    "Таблица 3. Starling, K=20;",
    "Таблица 3. Starling pg8, текущие исходники, balanced, K=20; N × N × N физических узлов.",
)
replace(
    "Таблица 4. Starling, K=20;",
    "Таблица 4. Starling pg8, текущие исходники, balanced, K=20; N × N × N физических узлов.",
)
replace(
    "Фактическая привязка основной серии:",
    "Основная серия: balanced, P=4 — 2+2, P=8 — 4+4, P=16 — 8+8, P=32 — 16+16 процессов по сокетам. seq и MPI 1 используют сокет 0, ядро 0 (маска CPU 0,48). Маска каждого процесса допускает двух SMT-соседей одного физического ядра, но разные процессы ядро не делят. Все проверки реальных масок завершены до прогревов и измерений.",
)
spreads = []
for row in data:
    times = [
        float(x["time_s"])
        for x in runs
        if all(x[k] == row[k] for k in ("n", "length", "mode", "ranks"))
    ]
    spreads.append(((max(times) - min(times)) / float(row["time_s"]), row, times))
spreads.sort(key=lambda item: item[0], reverse=True)
largest, worst, times = spreads[0]
require(
    (worst["n"], worst["length"], worst["mode"], worst["ranks"])
    == ("128", str(math.pi), "mpi", "16"),
    "Update repeat-spread description",
)
replace(
    "Наибольшее отношение max/min трех повторов",
    "Наибольший разброс (max−min)/медиана — {:.1f}%: N=128, L=π, P=16; повторы {:.8f}, {:.8f}, {:.8f} с. Для N=128, L=π, P=32 — {:.1f}%. Все повторы сохранены, включая медленный; отбора выбросов нет. Три повтора и малые времена ограничивают точность; это не доверительные интервалы.".format(
        100 * largest, *times, 100 * spreads[1][0]
    ),
)
speedups = [
    float(
        next(
            x
            for x in data
            if (x["n"], x["length"], x["mode"], x["ranks"])
            == (str(n), str(length), "mpi", "32")
        )["speedup"]
    )
    for n in (128, 256, 512)
    for length in (1.0, math.pi)
]
replace(
    "При P=32 ускорение для N=128",
    "При P=32 ускорение для N=128 равно {:.2f}/{:.2f} (L=1/π), для N=256 — {:.2f}/{:.2f}, для N=512 — {:.2f}/{:.2f}. Рост числа процессов ускоряет расчет, но не линейно; MPI 1 немного медленнее настоящего seq. Для двух длин результаты близки, при этом физические шаги времени различны.".format(
        *speedups
    ),
)
replace(
    "Отдельная диагностическая серия на том же узле:",
    "Историческая диагностика 2 ноября 2026 г. на другом узле Starling, pg4, относится к сохраненной старой версии, а не к текущим исходникам таблиц 3–4. Только N=512, L=1, K=20: 63 измерения и 21 исключенный прогрев; все 84 трассы совпали с тогдашним seq. Таблица 5 — медианы трех повторов старой неинструментированной версии; собственная база seq — {:.6f} с. Эта серия не повторялась на текущем коде.".format(
        float(diag[0]["time_s"])
    ),
)
replace(
    "Таблица 5. Размещение по сокетам:",
    "Таблица 5. Историческая диагностика pg4: compact и balanced (процессы на сокете 0 + на сокете 1), старая версия.",
)
replace(
    "Компоненты измерялись отдельно",
    "Компоненты измерялись отдельно в сохраненной старой инструментированной копии, не в текущей программе. Для каждого запуска halo и stencil взяты с одного критического процесса (с максимальным суммарным compute-временем), а не как сумма независимых максимумов. Без pretouch медианная доля halo составляла 4.35–6.08%; обмены включают внутреннее ожидание. В той серии одно исключение обменов не объясняет весь недостаток ускорения; основная часть интервала — stencil.",
)
replace(
    "Граница применимости:",
    "Таблицы 3–4 теперь измеряют точный снимок текущих исходников: после сбора подтверждено побайтовое совпадение, в allocation прошли все четыре проверки make test-mpi; CSV восстановлены из raw без изменений. Ошибок измеряемых запусков нет. Историческая таблица 5 и разбиение halo/stencil выше не обновлялись. Старые основные измерения были на pg4 с compact, новые — на pg8 с balanced и в другую дату: разницу нельзя приписывать только изменению кода. Один узел на серию, три повтора и фиксированный порядок ограничивают причинные выводы.",
)
replace(
    "Источники: этап 1 —",
    "Источники: этап 1 — results/stage1-c/20261029T114500Z/processed/; новая основная серия — results/stage2/20261126T172702Z-current-code-benchmark/ (runs.csv, medians.csv, raw/, source/, summary-validation.txt); старая диагностика — results/stage2/20261102T152833Z-diagnostics/ (source/, findings.md, analysis.txt, raw/). Неудачная попытка до измерений и ожидаемые отрицательные проверки сохранены отдельно в новой серии.",
)

for table, length in zip(doc.tables[2:4], (1.0, math.pi)):
    selected = sorted(
        (x for x in data if float(x["length"]) == length),
        key=lambda x: (int(x["n"]), x["mode"] != "seq", int(x["ranks"])),
    )
    require(len(selected) == 18 and len(table.rows) == 19, "Incorrect main table size")
    for cells, row in zip(table.rows[1:], selected):
        values = [
            row["n"],
            "seq" if row["mode"] == "seq" else "MPI " + row["ranks"],
            "{:.6f}".format(float(row["time_s"])),
            "{:.3f}".format(float(row["speedup"])),
            "{:.8e}".format(float(row["error_max_time"])),
        ]
        for cell, value in zip(cells.cells, values):
            paragraph = cell.paragraphs[0]
            paragraph.runs[0].text = value
            for run in paragraph.runs[1:]:
                run.text = ""

doc.save(OUTPUT)
reloaded = Document(OUTPUT)
require(
    [len(t.rows) for t in reloaded.tables] == [16, 16, 19, 19, 4],
    "Incorrect report tables",
)
old_body, new_body = list(original._element.body), list(reloaded._element.body)
require(
    all(
        old.xml == new.xml
        for old, new in zip(old_body[1:-1], new_body[1 : len(old_body) - 1])
    ),
    "Stage1 content changed",
)
historical = Document(ROOT / "docs/report-stage2.docx")
require(
    reloaded.tables[4]._tbl.xml == historical.tables[4]._tbl.xml,
    "Historical table changed",
)
require(
    len(reloaded._element.xpath("//m:oMath")) == 18, "Incorrect native equation count"
)
for kind in ("f", "rad", "sSub", "sSubSup"):
    require(
        bool(reloaded._element.xpath("//m:" + kind)), "Missing native OMML: " + kind
    )
etree.fromstring(reloaded._element.xml.encode("utf-8"))
print("Created", OUTPUT)
print(
    "Verified all 36 main medians/speedups, 108 repeats, current snapshot, 21 historical medians;"
)
print(
    "Stage1 XML and historical diagnostic table unchanged; 18 native OMML equations preserved."
)
