# Устойчивые соглашения

- Учебное волновое уравнение, вариант 1; solver только C++11. Python >=3.6 stdlib используется исключительно для integration tests.
- N — число физических узлов по каждой оси, включая границы; N>=3, h=L/(N-1). Все физические грани строго нулевые.
- Один исходник `src/main.cpp` компилируется отдельно в sequential/OpenMP/MPI/hybrid через WAVE_OMP/WAVE_MPI. Sequential не требует MPI/OpenMP; MPI не требует OpenMP.
- MPI разбивает внутренние узлы на непериодические Cartesian blocks с остатками, без пустых блоков; hybrid использует MPI_THREAD_FUNNELED.
- Сборка GNU: `make all`; standalone sequential: `make seq`. Локальный LLVM OpenMP: override `CXX_OMP` и при необходимости `OMPFLAGS`.
- `make test` проверяет доступные собранные backend с явными skips; `make test-all` требует весь набор. Строгие subsets: test-serial, test-omp, test-mpi.
- Test targets проверяют Python>=3.6 до сборки; PYTHON — один executable. Штатный Polus QA выбирает shared interpreter через WAVE_QA_PYTHON и проверяет его внутри allocation до clean/build; smoke от Python не зависит.
- TEST_PROFILE=bounded запускает исходные integration tests с N<=33, K<=40, ranks<=5 и hybrid<=6 workers, включая 2D MPI layout P4. Default локальных tests — full; qa-polus/submit-qa используют bounded, full QA требует отдельного разрешения/ресурсов.
- На Polus любые вычисления и QA запускаются только в LSF allocation. `make submit-smoke` / `make submit-qa` только отправляют bounded задания и возвращают ответ bsub с job ID; сами не ждут.
- Timing: сумма compute+halo интервалов переходов, max по MPI ranks, без аналитических ошибок, их collectives, initialization и I/O. Не путать error_final с error_max_time.
- При изменении compiler/flags пересобирать через `make clean`: Make не отслеживает значения command-line переменных.
