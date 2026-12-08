import csv
import math
import statistics
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt


ROOT = Path(__file__).resolve().parents[1]
MAIN = ROOT / "results/stage2/20261102T111052Z/benchmark"
DIAG = ROOT / "results/stage2/20261102T152833Z-diagnostics"


def load(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def check_medians(medians, runs, keys, time_key="time_s"):
    for row in medians:
        group = [x for x in runs if all(x[k] == row[k] for k in keys)]
        assert len(group) == 3
        assert {x["repeat"] for x in group} == {"1", "2", "3"}
        assert statistics.median(float(x["time_s"]) for x in group) == float(
            row[time_key]
        )


data, runs = load(MAIN / "medians.csv"), load(MAIN / "runs.csv")
diag, druns = load(DIAG / "medians.csv"), load(DIAG / "runs.csv")
assert len(data) == 36 and len(runs) == 108
assert len(diag) == 21 and len(druns) == 63
check_medians(data, runs, ("n", "length", "mode", "ranks"))
check_medians(diag, druns, ("kind", "mode", "ranks", "placement", "pretouch"))
for row in data:
    base = next(
        x
        for x in data
        if (x["n"], x["length"], x["mode"]) == (row["n"], row["length"], "seq")
    )
    assert math.isclose(
        float(row["speedup"]),
        float(base["time_s"]) / float(row["time_s"]),
        rel_tol=1e-12,
    )
    assert row["error_max_time"] == base["error_max_time"]
    assert row["error_final"] == base["error_final"]

doc = Document(ROOT / "docs/report-stage1.docx")
stage1 = load(ROOT / "results/stage1-c/20261029T114500Z/processed/medians.csv")
for table, length in zip(doc.tables, (1.0, math.pi)):
    selected = [x for x in stage1 if float(x["L"]) == length]
    assert len(table.rows) == len(selected) + 1
    for cells, row in zip(table.rows[1:], selected):
        assert [c.text for c in cells.cells] == [
            row["N"],
            row["threads"],
            "{:.6f}".format(float(row["time_s_median"])),
            "{:.3f}".format(float(row["S"])),
            "{:.8e}".format(float(row["error_max_time"])).replace("e-0", "e-"),
        ]
doc.paragraphs[0].runs[
    0
].text = "Отчет по этапам 1–2. Последовательная, OpenMP и MPI реализации. Вариант 1"
doc.core_properties.title = "Волновое уравнение. Вариант 1. Этапы 1–2"
doc.core_properties.author = ""


def p(text, before=0, after=100, size=12):
    paragraph = doc.add_paragraph()
    paragraph.paragraph_format.space_before = Pt(before)
    paragraph.paragraph_format.space_after = Pt(after / 20)
    paragraph.paragraph_format.line_spacing = 1.1
    run = paragraph.add_run(text)
    run.font.name = "Times New Roman"
    run.font.size = Pt(size)
    return paragraph


def heading(text):
    paragraph = doc.add_paragraph(text)
    paragraph._p.get_or_add_pPr().get_or_add_pStyle().val = "Heading1"
    paragraph.paragraph_format.page_break_before = True
    return paragraph


def mr(text):
    element = OxmlElement("m:r")
    content = OxmlElement("m:t")
    content.text = text
    element.append(content)
    return element


def indexed(base, lower, upper=None):
    element = OxmlElement("m:sSubSup" if upper is not None else "m:sSub")
    for name, value in [("e", base), ("sub", lower)] + (
        [("sup", upper)] if upper is not None else []
    ):
        part = OxmlElement("m:" + name)
        part.append(mr(value))
        element.append(part)
    return element


def equation(parts):
    paragraph = doc.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.paragraph_format.space_after = Pt(8)
    formula = OxmlElement("m:oMath")
    for item in parts:
        formula.append(mr(item) if isinstance(item, str) else item)
    paragraph._p.append(formula)


def table(headers, rows, widths, fontsize=11):
    result = doc.add_table(rows=1, cols=len(headers))
    result.autofit = False
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        border = OxmlElement("w:" + edge)
        border.set(qn("w:val"), "single")
        border.set(qn("w:sz"), "4")
        border.set(qn("w:color"), "AAAAAA")
        borders.append(border)
    result._tbl.tblPr.append(borders)
    for column, width in zip(result.columns, widths):
        column.width = Inches(width)
    for values, cells in [(headers, result.rows[0].cells)] + [
        (row, result.add_row().cells) for row in rows
    ]:
        for index, (text, cell) in enumerate(zip(values, cells)):
            cell.width = Inches(widths[index])
            paragraph = cell.paragraphs[0]
            paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
            paragraph.paragraph_format.space_after = Pt(3)
            paragraph.paragraph_format.space_before = Pt(3)
            paragraph.paragraph_format.line_spacing = 1
            run = paragraph.add_run(str(text))
            run.font.name = "Times New Roman"
            run.font.size = Pt(fontsize)
            run.bold = values is headers
            if values is headers:
                shading = OxmlElement("w:shd")
                shading.set(qn("w:fill"), "EEEEEE")
                cell._tc.get_or_add_tcPr().append(shading)
    for row in result.rows:
        row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
    result.rows[0]._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))
    return result


heading("5. Блочная MPI-реализация и методика измерений")
p(
    "Этап 2 — отдельная программа на C99 с чистым MPI, без OpenMP-потоков. Математическая задача, первый шаг с половиной лапласиана и порядок обхода i, j, k сохранены. Гибридная реализация в данном этапе не исследуется. В обозначениях задания N означает число интервалов; здесь и в программе N — число физических узлов с границами, то есть интервалов N−1."
)
p(
    "MPI_Dims_create строит трехмерную сетку процессов, MPI_Cart_create — непериодический декартов коммуникатор, MPI_Cart_coords и MPI_Cart_shift задают координаты и соседей. Между процессами распределяются N−2 внутренних узла каждой оси: остаток от деления получает по одному дополнительному узлу в первых блоках. Поэтому допустимы неравномерные блоки и нечетные числа процессов, если в каждом направлении остается хотя бы один внутренний узел."
)
p(
    "Каждый процесс хранит три локальных массива double и по одному слою фиктивных узлов с каждой стороны. Перед каждым переходом, включая первый, шесть MPI_Sendrecv обменивают грани текущего слоя; MPI_Type_vector и MPI_Type_create_hvector описывают их без ручной упаковки. Для семиточечного шаблона ребра и углы не нужны. У внешних граней сосед MPI_PROC_NULL, а нулевые значения сохраняются. После вычисления указатели на слои переставляются без копирования."
)
p(
    "MPI_Allreduce с MPI_MAX дает глобальную ошибку слоя; печатает только корневой процесс. Итоговый dump при запросе собирается на root в глобальном порядке i, j, k. Границы строго нулевые. Проверки сравнивают полные поля и ошибки с последовательным решателем, в том числе для неравномерных разбиений, K=0 и K=1."
)
p(
    "Измерения выполнены на Starling: один выделенный целиком узел pg4, 2 сокета по 24 физических ядра. GCC 10.3.1, MPICH 4.3.0, флаги -O3 -std=c99 -Wall -Wextra -pedantic; одинаковые компилятор и флаги у seq и MPI. Для каждой из 36 конфигураций — один исключенный прогрев и три измеряемых повтора, всего 108 измерений. N=128, 256, 512; L=1 или π; K=20; шаг τ из раздела 1. Запуски последовательные, без параллельных решателей или проверок affinity."
)
p(
    "Время MPI — максимум по процессам от суммы локальных compute-интервалов. Включены обмены, ожидания внутри обменов, stencil, первый шаг и перестановки указателей; исключены инициализация, аналитическая ошибка, вывод, dump и запуск MPI. Барьер перед каждым шагом находится вне таймера. Это не полное время программы:"
)
equation(
    [
        indexed("T", "MPI"),
        " = ",
        indexed("max", "0≤r<P"),
        " ",
        indexed("∑", "n=1", "K"),
        " Δ",
        indexed("t", "r,n"),
        ",     S = ",
        indexed("T", "seq"),
        " / ",
        indexed("T", "MPI"),
        ".",
    ]
)
p(
    "В таблицах T — медиана трех повторов; S — отношение медиан при тех же N и L. Ошибка δ определена в разделе 4 как максимум абсолютной ошибки по физической сетке и слоям 0…20 (error_max_time); error_final — только последний слой. В этих запусках обе ошибки совпали, а все 21 значение трассы MPI совпали с seq. Исключение error из таймера не устраняет его влияния на состояние памяти и кэшей.",
    size=11,
)


def main_table(length, label, number):
    heading(
        "6. Результаты MPI: L=" + label
        if number == 3
        else "Результаты MPI: L=" + label + " (продолжение раздела 6)"
    )
    caption = p(
        "Таблица {}. Starling, K=20; сетки содержат N × N × N физических узлов.".format(
            number
        ),
        after=140,
    )
    caption.paragraph_format.keep_with_next = True
    selected = [x for x in data if float(x["length"]) == length]
    rows = [
        [
            x["n"],
            "seq" if x["mode"] == "seq" else "MPI " + x["ranks"],
            "{:.6f}".format(float(x["time_s"])),
            "{:.3f}".format(float(x["speedup"])),
            "{:.8e}".format(float(x["error_max_time"])),
        ]
        for x in selected
    ]
    table(
        ["N", "Режим / P", "Время T, с", "Ускорение S", "Ошибка δ"],
        rows,
        [0.55, 1.15, 1.35, 1.15, 2.45],
    )
    p(
        "seq — настоящий последовательный исполняемый файл без MPI; MPI 1 — отдельный запуск MPI-программы с одним процессом, не база ускорения. Все повторы включены, отбора выбросов нет.",
        before=8,
    )
    if number == 3:
        p(
            "Фактическая привязка основной серии: P≤16 — только сокет 0; P=32 — 24 ядра сокета 0 и 8 ядер сокета 1. Проверены разные физические ядра: маска одного MPI-процесса допускает два SMT-соседа одного ядра, но разные процессы ядро не делят. Проверки размещения завершены до прогревов и измерений."
        )
        p(
            "Наибольшее отношение max/min трех повторов — 1.1582 (N=128, L=1, P=16). Три повтора и малые времена ограничивают точность сравнения; это не доверительные интервалы."
        )
    else:
        p(
            "При P=32 ускорение для N=128 равно 17.72/17.53 (L=1/π), для N=256 — 12.39/12.46, для N=512 — 13.85/13.73. Рост числа процессов ускоряет расчет, но не линейно; MPI 1 немного медленнее настоящего seq. Для двух длин результаты близки, при этом физические шаги времени различны."
        )
        p(
            "Это масштабирование внутри одного узла, не межузловое исследование. Таблицы OpenMP относятся к Polus, MPI — к Starling: прямое сопоставление их времен не дает ускорение от смены модели параллелизма. При фиксированном K конечное физическое время меняется с N, поэтому уменьшение ошибки не является доказательством сходимости при фиксированном времени."
        )


main_table(1.0, "1", 3)
main_table(math.pi, "π", 4)

heading("7. Диагностика масштабирования и выводы")
p(
    "Отдельная диагностическая серия на том же узле: только N=512, L=1, K=20; 63 измерения и 21 исключенный прогрев. Все 84 решения дали те же 21 значение ошибки, что исходный seq. Таблица 5 использует исходный бинарный файл без инструментирования и медианы трех повторов. База ускорения этой серии — настоящий seq: {:.6f} с. Эти данные не заменяют полные таблицы 3–4.".format(
        float(diag[0]["time_s"])
    )
)
rows = []
for ranks, compact_split, balanced_split in [
    (8, "8+0", "4+4"),
    (16, "16+0", "8+8"),
    (32, "24+8", "16+16"),
]:
    pair = [
        next(
            x
            for x in diag
            if (x["kind"], x["mode"], x["ranks"], x["placement"])
            == ("baseline", "mpi", str(ranks), place)
        )
        for place in ("compact", "balanced")
    ]
    compact, balanced = [float(x["time_s"]) for x in pair]
    rows.append(
        [
            ranks,
            compact_split,
            "{:.6f}".format(compact),
            balanced_split,
            "{:.6f}".format(balanced),
            "{:.1f}%".format(100 * (1 - balanced / compact)),
            "{:.2f}".format(float(diag[0]["time_s"]) / balanced),
        ]
    )
caption = p(
    "Таблица 5. Размещение по сокетам: compact и balanced (число процессов на сокете 0 + на сокете 1).",
    after=140,
)
caption.paragraph_format.keep_with_next = True
table(
    ["P", "Compact", "T, с", "Balanced", "T, с", "Снижение T", "S balanced"],
    rows,
    [0.35, 0.78, 1.02, 0.8, 1.02, 1.23, 1.55],
    fontsize=10.5,
)
p(
    "Сбалансированное размещение уменьшило время на 15.2%, 30.3% и 20.4% при P=8, 16 и 32. Реальные маски подтвердили разные физические ядра без совместных SMT-работников. При P=32 в инструментированной копии для запуска с медианным общим временем средние compute-времена по сокетам изменились с 0.450/0.257 с до 0.354/0.355 с: исходное размещение 24+8 создавало заметный дисбаланс.",
    before=8,
)
p(
    "Компоненты измерялись отдельно в инструментированной копии, не в исходном бинарном файле. Для каждого запуска halo и stencil взяты с одного и того же критического процесса (с максимальным суммарным compute-временем), а не как сумма независимых максимумов. Без pretouch медианная доля halo составляла 4.35–6.08%; обмены включают внутреннее ожидание. Следовательно, только исключение обменов не объясняет весь недостаток ускорения; основная часть измеряемого интервала — stencil."
)
p(
    "Предварительная запись нулей во все массивы вне таймера (pretouch) уменьшила время инструментированной MPI-копии на 3.5–4.6%, seq — на 1.5%. Это меняет и выделение страниц, и подготовку памяти/кэшей; без счетчиков нельзя считать разницу изолированной стоимостью page faults. Даже при balanced остается нелинейность масштабирования. Конкуренция за ресурсы памяти и кэшей согласуется с наблюдениями, но насыщение пропускной способности памяти не доказано: аппаратные счетчики не собирались. Изменение привязки также меняет топологию обменов."
)
p(
    "Граница применимости: время в таблицах относится к сохраненной версии исходников до последующего упрощения читаемости MPI-кода. Упрощенная текущая версия отдельно прошла проверки корректности (41 положительный MPI-запуск с P=1,2,3,4,8, сравнение полей и отрицательные проверки без зависания), но ее производительность повторно не измерялась. Один узел, три повтора и фиксированный порядок конфигураций ограничивают причинные выводы."
)
p(
    "Источники: этап 1 — results/stage1-c/20261029T114500Z/processed/; основные MPI-данные — results/stage2/20261102T111052Z/benchmark/; диагностика — results/stage2/20261102T152833Z-diagnostics/ (runs.csv, medians.csv, findings.md, analysis.txt и raw/). Проверки упрощенной версии — results/stage2/20261102T173516Z-simplified-check/.",
    size=10,
)

output = ROOT / "docs/report-stage2.docx"
doc.save(output)
reloaded = Document(output)
assert len(reloaded.tables) == 5
assert [len(t.rows) for t in reloaded.tables] == [16, 16, 19, 19, 4]
original = Document(ROOT / "docs/report-stage1.docx")
old_body, new_body = list(original._element.body), list(reloaded._element.body)
for old, new in zip(old_body[1:-1], new_body[1 : len(old_body) - 1]):
    assert old.xml == new.xml
for kind in ("f", "rad", "sSub", "sSubSup"):
    assert reloaded._element.xpath("//m:" + kind)
print("Created", output)
print(
    "Verified 36 main and 21 diagnostic medians; 30 historical table rows; original four sections unchanged except report title; native OMML preserved."
)
