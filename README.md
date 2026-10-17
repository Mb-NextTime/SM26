# Волновое уравнение, вариант 1

Четыре самостоятельных executable на C++11 из одного `src/main.cpp`: sequential, OpenMP, MPI и MPI+OpenMP. Python используется **только для независимых integration tests**, не для решения уравнения. Новые библиотеки не нужны.

## Математика и сетка

В прямоугольнике `[0,Lx] × [0,Ly] × [0,Lz]` решается `u_tt = Δu`. Все шесть физических граней имеют однородные условия Дирихле, начальная скорость нулевая,

```
Φ(x,y,z) = sin(πx/Lx) sin(πy/Ly) sin(πz/Lz),
u_exact = Φ cos(ωt),  ω = π sqrt(1/Lx² + 1/Ly² + 1/Lz²).
```

**Здесь N — число физических узлов каждой оси, включая обе границы.** Число интервалов M=N−1, внутренних узлов I=N−2, `hα=Lα/(N−1)`, N≥3. В исходном задании обозначение N в формулах и таблицах неоднозначно; для проекта явно принято соглашение «физические узлы». Таким образом N=512 означает 512³ физических точек, а не 513³.

Семиточечный лапласиан использует отдельный знаменатель `hα²` для каждой оси:

```
Δh u = (u[i-1,j,k]-2u[i,j,k]+u[i+1,j,k])/hx²
     + (u[i,j-1,k]-2u[i,j,k]+u[i,j+1,k])/hy²
     + (u[i,j,k-1]-2u[i,j,k]+u[i,j,k+1])/hz²,
u⁰ = Φ,
u¹ = u⁰ + dt² Δh u⁰/2,
uⁿ⁺¹ = 2uⁿ − uⁿ⁻¹ + dt² Δh uⁿ.
```

Используются три слоя double с перестановкой буферов; физические границы всегда **точно 0**, без вычисления `sin(π)`. Первый шаг — разностный второго порядка, не подмена точной аналитикой. Для гладкого решения порядок `O(dt² + hx² + hy² + hz²)`.

Проверяется строгое CFL: `dt² (1/hx²+1/hy²+1/hz²) < 1`. По умолчанию `dt=0.8/sqrt(sum(1/hα²))`. NaN, inf, неположительные длины/dt, переполнения и неподдерживаемые экстремальные масштабы отклоняются до вычислений. Финитные числа настолько малые/большие, что inverse spacing² или аналитическая фаза непредставимы, также отклоняются.

## Сборка

GNU/Linux и Polus (GNU Make ≥3.81, GNU C++ с C++11, OpenMP 3.1, MPI):

```sh
make seq                 # только C++, без MPI/OpenMP
make omp                 # C++ и OpenMP, без MPI
make mpi                 # MPI wrapper, без OpenMP
make hybrid              # MPI wrapper и OpenMP
make all
```

На Polus выбирается **GNU + OpenMPI/4.0.0**. Подготовленные jobs сами загружают этот module и собирают внутри allocation. SpectrumMPI wrapper выбирает XL, поэтому передавать ему GNU flags без адаптации нельзя. Default GNU 4.8.5 поддерживает использованный C++11/OpenMP subset; фактическую совместимость подтверждает отдельный QA, а не наличие флагов в Makefile.

Локальный macOS Apple clang обычно не поддерживает `-fopenmp`. Уже установленный Homebrew LLVM можно выбрать без установки новых пакетов:

```sh
make seq
make omp CXX_OMP=/opt/homebrew/opt/llvm/bin/clang++
make test-omp CXX_OMP=/opt/homebrew/opt/llvm/bin/clang++
```

Путь примерный: укажите существующий compiler в своей среде. Настраиваются `CXX`, `CXX_OMP`, `MPICXX`, `CPPFLAGS`, `CXXFLAGS`, `OMPFLAGS`, `LDFLAGS`, `LDLIBS`, `PYTHON`, `MPIEXEC`, `MPIEXEC_FLAGS`. Все режимы компилируются отдельно, objects между ними не переиспользуются. **После смены compiler/flags выполняйте `make clean`**, поскольку make не отслеживает их значения. `make clean` удаляет только `build/`, не логи и не исходники. Локальное отсутствие MPI не мешает `make seq` или `make test-omp`.

## CLI и запуск

```sh
./build/wave_seq --n 15 --lx 1 --ly 2 --lz 3 --steps 20
OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE ./build/wave_omp --n 33 --steps 20
mpiexec -n 5 ./build/wave_mpi --n 15 --lx 1 --ly 2 --lz 3
OMP_NUM_THREADS=2 OMP_DYNAMIC=FALSE mpiexec -n 6 ./build/wave_hybrid --n 15 --dims 3 2 1
./build/wave_seq --n 17 --steps 32 --dt 0.015625 --dump field.json
./build/wave_seq --help
```

Это примеры для локальной машины либо уже выделенного compute allocation; **не выполнять их на login host Polus**.

| Опция | Default | Смысл |
|---|---|---|
| `--n N` | 32 | physical nodes на ось, N≥3 |
| `--lx L --ly L --lz L` | 1,1,1 | независимые положительные конечные длины |
| `--steps K` | 20 | число переходов u⁰→uᴷ, K≥0; первый специальный шаг включен |
| `--dt DT` | CFL с запасом 0.8 | шаг времени, положительный и устойчивый |
| `--dims PX PY PZ` | MPI_Dims_create | только MPI/hybrid, положительные множители P |
| `--dump PATH` | выключено | полный физический field JSON, только N≤65 |
| `--help` | | usage без решения |

Неизвестные/повторные опции и некорректные значения дают ненулевой exit code и диагностику stderr. При MPI локальная исключительная ошибка вызывает MPI_Abort, чтобы другие процессы не зависли в обменах. Дамп `{"n":N,"values":[...]}` имеет порядок `(i*N+j)*N+k`, i,j,k=0..N−1. В обычных прогонах глобальный field нигде не собирается. Дамп предназначен только для проверки маленьких сеток; его I/O не включен во время решения.

### MPI и OpenMP для защиты

`MPI_Dims_create` выбирает 3D факторизацию P, `MPI_Cart_create` создает непериодическую топологию с разрешенным reorder, `MPI_Cart_coords/shift` дают координаты и соседей. Внутренние узлы разбиваются по каждой оси: `q=I/d`, `r=I%d`, `count=q+(coord<r)`, `start=coord*q+min(coord,r)`. Локальный узел l=1..count соответствует глобальному индексу start+l. Сетка процессов не обязана быть кубической; простые P допускают вырожденный Cartesian grid. Например, при P=6 используется настоящее разбиение 3×2×1, не обязательно полоса.

В локальном массиве `(nx+2)(ny+2)(nz+2)` halo шириной 1. Только шесть граней нужны stencil; ребра и углы не читаются. Для каждой оси два `MPI_Sendrecv` безопасно обменивают упакованные противоположные грани; одинаковые transverse extents обеспечивают совпадение размеров у соседей и при остатках. Внешние соседи MPI_PROC_NULL означают нулевую физическую грань. Halo u⁰ обменивается **перед первым шагом**, затем перед каждым следующим. Результат печатает Cartesian rank0; он не обязан совпадать с world rank0 при reorder.

Каждая размерность обязана быть ≤I, произведение — P. Если default факторизация создает пустые блоки, программа отказывает; поиска альтернативной факторизации нет. Например, простой P>I невозможно уложить в непустые Cartesian blocks даже при P≤I³. Пользователь может явно задать допустимый `--dims`.

OpenMP распараллеливает owned loops (`parallel for collapse(2) schedule(static)`), максимум ошибки вычисляется reduction(max). Hybrid запрашивает `MPI_THREAD_FUNNELED`, проверяет полученную поддержку и вызывает MPI только из первоначального главного потока вне parallel regions. `threads` — максимум фактически наблюдавшихся startup/compute teams по ranks; для воспроизводимости отключайте dynamic teams. Чистый MPI с OpenMP не линкуется.

## Вывод и честные измерения

Одна JSON строка stdout содержит `variant`, `mode`, `n`, `intervals`, `interior`, `lengths`, `h`, `dt`, `steps`, `t_final`, `ranks`, `dims`, `threads`, `time_s`, `error_final`, `error_max_time`, `timing_scope`.

- `error_final = max_owned |uᴷ−u_exact(tᴷ)|`, глобальный MPI_MAX.
- `error_max_time = max_{0≤k≤K} max_owned |uᵏ−u_exact(tᵏ)|`. Это **не** другое имя final error.
- `time_s` — сумма локальных steady-clock интервалов всех переходов, затем максимум этих сумм по MPI ranks. Включены упаковка/обмен/распаковка halo, stencil, создание OpenMP team в stencil, смена слоев и первый шаг.
- Исключены инициализация, allocation/topology, предрасчетный barrier, аналитика и max-error reductions каждого слоя, финальные timing/thread reductions, dump и I/O. Steps=0 → time_s=0.

Это не end-to-end время: при 20 шагах аналитика и collectives между интервалами могут влиять на cache/synchronization и наблюдаемое состояние системы, хотя их собственные интервалы не суммируются. Не выдавайте это время за время «без всех воздействий аналитики».

Измерять speedup нужно только на одинаковых N, lengths, dt, K, compiler/flags и scope. Для MPI обычная база `S(P)=t_MPI(1)/t_MPI(P)`, `E=S/P`; отдельный sequential executable — другая база, указывайте ее явно. Hybrid сравнивайте также при одинаковом **P×threads**, не скрывая число ядер и affinity/SMT. Повторяйте каждый прогон, храните сырые JSON, медиану и разброс, версии toolchain, placement и фактические потоки. Короткие прогоны могут быть шумными. Измеренных ускорений в этом пакете нет.

Экспериментальная матрица MPI из задания: N=128/256/512, L=(1,1,1) и (π,π,π), P=1/4/8/16/32, около 20 переходов. Это 30 конфигураций до повторов. Три слоя при N=512 и одном блоке занимают ровно 3 GiB, дополнительные MPI halos/packing/runtime требуют памяти сверх этого. Smoke/QA scripts **не** запускают эту performance-матрицу; P=32 требует отдельного корректного multi-host allocation и не помещается в 20 физических ядер одного узла. Расчетную таблицу нельзя заполнить без отдельного разрешенного benchmark этапа.

## План performance-этапов и сдачи по заметке семинариста

Это **план будущих экспериментов**, не таблица измеренных результатов. Новая заметка уточняет первый этап как OpenMP; последовательность проекта сохраняется: этап1 OpenMP, этап2 MPI, этап3 MPI+OpenMP. MPI-матрица выше не заменяет OpenMP-таблицы.

### Этап1: OpenMP, две кубические области

В каждом случае `Lx=Ly=Lz=L`, L равен **1 либо π**, N — физические узлы с границами. План обязательных строк:

| L | N | Строка Np=1 | Строка Np=2 | Строка Np=4 | Строка Np=8 |
|---|---:|---|---|---|---|
| 1 | 128 | wave_seq | wave_omp, 2 потока | wave_omp, 4 потока | wave_omp, 8 потоков |
| 1 | 256 | wave_seq | wave_omp, 2 потока | wave_omp, 4 потока | wave_omp, 8 потоков |
| 1 | 512 | wave_seq | wave_omp, 2 потока | wave_omp, 4 потока | wave_omp, 8 потоков |
| π | 128 | wave_seq | wave_omp, 2 потока | wave_omp, 4 потока | wave_omp, 8 потоков |
| π | 256 | wave_seq | wave_omp, 2 потока | wave_omp, 4 потока | wave_omp, 8 потоков |
| π | 512 | wave_seq | wave_omp, 2 потока | wave_omp, 4 потока | wave_omp, 8 потоков |

Итого **2×3×4=24 конфигурации до повторов**. Каждая ячейка режима — отдельная строка будущей расчетной таблицы с колонками `Np, N³, T, S, δ`. При Np=1 запускается **настоящий `build/wave_seq`**, собранный без OpenMP/MPI. `wave_omp` с одним потоком не заменяет эту строку; при желании это отдельная диагностическая конфигурация вне обязательных24.

Для каждой пары L,N база `S(1)=1`, `S(q)=T_seq/T_omp(q)` при q=2/4/8. T — `time_s` из оговоренного выше scope, не физическое `t_final`. Во всех сравниваемых строках сохраняются одинаковые N/L/dt/K и сопоставимые compiler/optimization flags; OpenMP runtime flag — отличие backend. Предлагаемый исходный режим — K20 и default CFL0.8, но это проектный выбор, **не требование новой заметки**. Число повторов заметкой не задано: согласовать до запуска, сохранить все времена, затем медиану и разброс по одинаковому правилу для seq и OMP. Для δ явно выбрать норму по исходному заданию/уточнению преподавателя; до этого сохранять обе `error_final` и `error_max_time`, не смешивая их под одним названием.

Порядок выполнения после отдельного разрешения:

1. Перед performance-экспериментами убедиться, что для используемой версии кода подтверждены локальная regression и штатный bounded QA на Polus. Их результаты не заменяют отдельного разрешения на большие запуски.
2. Согласовать walltime, RAM, число повторов и размещение. OMP8 требует allocation не менее8 подходящих CPU slots; доказательства physical-core/SMT affinity фиксируются отдельно. Для N512 трех слоев3GiB недостаточно как полного memory budget: учесть runtime и запас. Текущие6-slot smoke/QA и `rusage[mem=1024]` не предназначены для этой матрицы.
3. Только в LSF allocation под собственным логином собрать выбранной toolchain, выполнить согласованные24 конфигурации с повторами, без field dump, с `OMP_DYNAMIC=FALSE` и явно заданными потоками. Сохранить build flags, versions, placement, job IDs, stdout JSON и stderr каждого запуска.
4. Перенести только фактические данные в две таблицы L1/Lπ; объяснить scope, baseline, разброс и ограничения. Не подставлять small-grid smoke timings в большие строки.

Для этапа2 дополнить отчет MPI-комментариями и отдельными таблицами по матрице выше. Для этапа3 дополнить его hybrid-комментариями и согласованной hybrid-матрицей, явно указав P, threads и общий P×threads. Заметка не задает точную hybrid-матрицу; нельзя автоматически объявить OpenMP-набор ее требованием.

### Отчеты, итоговый вывод и защита

- **К каждому этапу:** текущая версия накапливаемого отчета и код sequential/соответствующей parallel программы. Для первого отчета — постановка варианта1, аналитическое решение, численный метод, применение OpenMP и фактические таблицы L1/Lπ. Последующие версии добавляют комментарии и результаты своего этапа, не заменяя предыдущие разделы. Общий исходник допустим как пакет проекта с точными командами/макросами обеих независимых сборок; выдумывать требование разных исходных файлов не нужно.
- **К итоговому отчету:** отдельный файл выводов программы по п.7 исходного задания. Планируемый комплект — основной output-файл с фактическими solver results плюс сопроводительные stdout/stderr, toolchain metadata и job IDs; точный состав/формат п.7 необходимо сверить с исходным заданием. Один QA log или README нельзя автоматически назвать этим итоговым deliverable. Рабочие logs/results временные; согласованный итоговый комплект архивируется отдельно, не теряется при очистке build.
- **Перед защитой:** заранее отправить отчет и исходники последовательной/параллельной программ на `kln-cmc@mail.ru`; очная либо дистанционная сдача — по предварительной договоренности. Подготовить объяснение кода и демонстрацию на Polus через очередь. В этом проектном этапе никакие письма не отправлялись.
- **Срок из заметки:** для первого задания без штрафов **предварительно 30 октября 2026 года** («пока установлен»), для указанных в письме групп624/625; актуальность даты и условия необходимо подтвердить у семинариста. Это условный организационный ориентир, не безусловная гарантия срока.
- Итоговая оценка учитывает статистику собственных выходов/запусков. Числовой порог «достаточного количества» не задан; сохранять тематическую scheduler evidence, не делать искусственные лишние запуски ради счетчика. Frontend для вычислений не использовать.

**Границы плана:** большие OpenMP/MPI/hybrid benchmark-эксперименты по этому плану не выполнялись, performance-отчеты с результатами не подготовлены и выдуманные значения не генерировались. Таблица выше содержит только конфигурации. Успешный bounded QA не означает прохождения full profile или performance-матрицы.

## Проверки actual solver

Python ≥3.6, только stdlib unittest. Численные tests запускают C++ executable и читают полный small-field dump. Дополнительные workflow regressions проверяют preflight, parallel allocation guard, submission arguments и независимость smoke от Python в изолированных временных каталогах со stubs, без remote jobs. Эталон численных tests — **независимая замкнутая дискретная мода**, не второй stencil solver:

```
λh = 4 sin²(π/(2M)) sum(1/hα²),
θ = 2 asin(dt sqrt(λh)/2), bₙ = cos(nθ), uⁿ = Φ bₙ.
```

Проверяются u⁰/u¹/u²/u²⁰, точные границы, unequal lengths, CFL/NaN/inf/overflow/invalid CLI; distinction final/max-time; second-order convergence N=17/33/65 при одном T=0.5 и dt∝h в default profile `full`. Нельзя оценивать порядок при разных конечных временах либо на специальной компенсации куба при предельном CFL.

OMP tests сравнивают реальные serial/OMP fields при 1/2/4 потоках. MPI/hybrid проверяют P=1/2/3/4/5/6/9 в full profile, включая 2D layout `(2,2,1)` на четырех ranks, forced layouts по всем осям, I=13 с остатками, блоки толщиной 1, первые слои, actual serial/MPI/hybrid comparisons и отказ при пустых/invalid dims. Каждый subprocess имеет timeout 20 секунд, при зависании уничтожается локальная launch process group; LSF walltime дополнительно ограничивает job целиком. Для distributed remote ranks окончательное уничтожение обеспечивает scheduler.

Штатный profile `bounded` использует **тот же исходный test module и oracle/assertions**, но ограничивает успешные solver runs: N≤33, K≤40, ranks≤5, hybrid≤6 workers. Convergence: N9/17/33, K8/16/32, один T=0.25. MPI/hybrid layouts P1/2/3/4/5, в том числе `(2,2,1)`; hybrid на P4/5 использует один поток, на startup P3 — два. Negative CLI с заведомо ошибочными большими значениями проверяет отказ до allocation и не является большим вычислением. Bounded PASS не означает full-suite PASS.

```sh
make test                 # собирает seq, проверяет уже собранные доступные backend
make test-serial          # строгий seq subset
make test-omp             # строгий seq+OMP subset
make test-mpi             # строгий seq+MPI+hybrid, нужен OpenMP и launcher
make test-all             # строгие все четыре
make test-all TEST_PROFILE=bounded  # строгие четыре, ограниченная матрица
make qa-local CXX_OMP=/opt/homebrew/opt/llvm/bin/clang++
```

Все test targets сначала проверяют interpreter через `scripts/check-python.sh`, **до любой своей сборки**, в том числе с parallel make. `PYTHON` — имя либо путь одного executable, не строка shell-команд и не adapter, игнорирующий unittest arguments. Например `make test-serial PYTHON=/path/to/python3`. Неподдерживаемый Python дает явное сообщение и ненулевой status; нет downport, установки или silent fallback на Python3.4. При прямом запуске unittest profile выбирается через `WAVE_TEST_PROFILE=bounded|full`; Make передает `TEST_PROFILE`.

`make test` **не** пытается угадать/установить отсутствующий MPI compiler или OpenMP runtime. Недоступные backends явно помечаются SKIPPED; общий unittest OK со skips не доказывает корректность этих режимов. Строгие targets требуют все выбранные executable и launcher. Не выбранные fixture в subsets также отмечаются skip, это не недоступность выбранного backend. По умолчанию launcher `mpiexec`; пример настройки: `make test-all MPIEXEC=mpiexec MPIEXEC_FLAGS='--bind-to none'`. Не разрешайте oversubscription молча: full profile требует до18 одновременных solver workers (рекомендуемый allocation20 slots), bounded — до6. Для Python unittest версии 3.6+ установки pytest не требуется.

## Polus: только очередь, bounded jobs

Никаких вычислений или тестов на frontend. Подготовленные scripts не используют SSH и сами не передают файлы. После согласованного upload проекта на Polus из корня:

```sh
make submit-smoke
make submit-qa
WAVE_QA_PYTHON=/verified/shared/path/python3 make submit-qa
```

Каждая команда выполняет **только bsub** и подготовку каталога logs, немедленно возвращает ответ планировщика `Job <ID> ...`. Она не ждет запуска/окончания, не poll'ит и не запускает solver локально. Успешный bsub — это submission, не успешный QA.

`short`, walltime 00:10, один host; smoke и bounded QA запрашивают по6 slots. Передается буквально `rusage[mem=1024]`; units и per-job/per-slot semantics зависят от конфигурации LSF. Для ранее проверенного 6-slot allocation scheduler summary сообщил **Total Requested Memory:1024MB**, не6144MB. Умножение на slots не предполагается; фактический total request смотрите в summary своего job. stdout/stderr — отдельные `logs/{smoke|qa}-timestamp-pid.%J.{out|err}`. `bsub` rejection возвращается ненулевым кодом, не маскируется. Лимит make-этапа внутри job 480 секунд, LSF — окончательный внешний предел.

Default interpreter для Polus QA — shared path `/polusfs/modules/anaconda/anaconda-3/bin/python3` из установки `Anaconda3/2019.07`, без module load Anaconda и без conda activation/install. Явный `WAVE_QA_PYTHON` передается как один аргумент submit→job→Make `PYTHON`. Выбирайте Python≥3.6, доступный на compute, а не только frontend: наличие executable и его версия на frontend не гарантируют такую же среду на compute. Доступность среды может меняться, поэтому runtime preflight обязателен при каждом QA-запуске.

В allocation job сначала отказывается работать без LSB_JOBID; для QA затем проверяет Python≥3.6 и stdlib **до module setup, clean и build**. При отсутствии/несовместимости executable — ранний отказ с диагностикой, штатные tests не стартуют и не объявляются PASS. После preflight job загружает OpenMPI/4.0.0 через module в login shell, фиксирует metadata, выполняет `make clean` и сборку с GNU. **Smoke вообще не требует Python**: shell запускает все четыре C++ backend (MPI P=5, hybrid P=3×2) и дополнительный MPI P4 `(2,2,1)`. Это ограниченная execution/exit-status проверка, не замена full-field integration suite. QA выполняет `make qa-polus` → исходный строгий `test-all TEST_PROFILE=bounded`, без portable Python3.4 adapter. `--bind-to none` в проверках намеренно отключает binding для простого single-host correctness QA, **не является рекомендованной performance affinity**. Если module/Python/timeout недоступны или site allocation policy не допускает запрос, job должен завершиться с диагностикой; скрытых установок/fallback нет.

Для наблюдения после submission используйте свой job ID: `bjobs ID`, затем сохраненные `.out/.err`; не считайте отсутствие RUN или ожидание очереди ошибкой решателя. Не запускайте submit-smoke и submit-qa одновременно в одном каталоге: каждый job делает clean. Повторяемые targets `smoke-polus`, `qa-polus` (bounded), `qa-polus-full` предназначены исключительно для уже выделенного allocation и выполняют guard **до recursive build**, также при `make -j`. Для `qa-polus-full` нужны отдельное разрешение полной матрицы, соответствующие ресурсы и явный compute `PYTHON`; `submit-qa` его не запускает. Локальные общие seq/omp targets остаются без LSF guard. Результаты и границы покрытия конкретных QA-запусков фиксируются в отдельных QA artifacts, а не в статусах этого руководства.
