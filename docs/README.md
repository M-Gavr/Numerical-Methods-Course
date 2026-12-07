# Учебные материалы

Лекции и дополнительная литература по курсу «Численные методы» (ФПМИ БГУ, 2026).
Конспекты лекций принадлежат преподавателю, Лиходеду Н. А.

Большинство PDF сконвертированы из оригинальных `.docx`, поэтому формулы в них местами смещены. Оригиналы лежат в [`lectures/docx/`](./lectures/docx).
К ряду лекций есть короткие дополнения о применении метода в задачах искусственного интеллекта (столбец «ИИ»).

## Лекции

| № | Тема | Конспект | ИИ |
|---|---|---|---|
| 0 | Искусственный интеллект, машинное обучение, нейросети, глубокое обучение | [pdf](./lectures/lecture-00-ai-ml-intro.pdf) · [docx](./lectures/docx/lecture-00-ai-ml-intro.docx) | — |
| 1 | Элементы теории погрешностей | [pdf](./lectures/lecture-01-errors.pdf) · [docx](./lectures/docx/lecture-01-errors.docx) | [pdf](./lectures/lecture-01-errors-ai.pdf) |
| 2 | Нормы векторов и матриц. Устойчивость. Обусловленность | [pdf](./lectures/lecture-02-norms-conditioning.pdf) · [docx](./lectures/docx/lecture-02-norms-conditioning.docx) | [pdf](./lectures/lecture-02-norms-conditioning-ai.pdf) |
| 3 | О задаче решения СЛАУ | [pdf](./lectures/lecture-03-linear-systems-intro.pdf) · [docx](./lectures/docx/lecture-03-linear-systems-intro.docx) | — |
| 4 | Блочные матрицы. Блочное перемножение. Локальность алгоритма | [pdf](./lectures/lecture-04-block-matrices.pdf) | — |
| 5 | Метод исключения Гаусса. LU-разложение | [pdf](./lectures/lecture-05-gauss.pdf) · [docx](./lectures/docx/lecture-05-gauss.docx) | [pdf](./lectures/lecture-05-gauss-ai.pdf) |
| 6 | Разложения симметричных матриц: LDLᵀ, Холецкого | [pdf](./lectures/lecture-06-ldlt-cholesky.pdf) | [pdf](./lectures/lecture-06-ldlt-cholesky-ai.pdf) |
| 7 | Метод прогонки для трёхдиагональных СЛАУ | [pdf](./lectures/lecture-07-tridiagonal.pdf) · [docx](./lectures/docx/lecture-07-tridiagonal.docx) | [pdf](./lectures/lecture-07-tridiagonal-ai.pdf) |
| 8 | Метод Хаусхолдера (отражений): QR-разложение и решение СЛАУ | [pdf](./lectures/lecture-08-householder.pdf) · [docx](./lectures/docx/lecture-08-householder.docx) · [рисунок](./lectures/lecture-08-householder-fig.pdf) | [pdf](./lectures/lecture-08-householder-ai.pdf) |
| 9 | Метод Гивенса (вращений): QR-разложение и решение СЛАУ | [pdf](./lectures/lecture-09-givens.pdf) · [docx](./lectures/docx/lecture-09-givens.docx) | [pdf](./lectures/lecture-09-givens-ai.pdf) |
| 10 | Метод простой итерации для СЛАУ | [pdf](./lectures/lecture-10-simple-iteration.pdf) · [docx](./lectures/docx/lecture-10-simple-iteration.docx) | см. 11 |
| 11 | Метод Зейделя. Метод верхней релаксации (SOR) | [pdf](./lectures/lecture-11-seidel-sor.pdf) · [docx](./lectures/docx/lecture-11-seidel-sor.docx) | [pdf](./lectures/lecture-11-jacobi-seidel-ai.pdf) |
| 12 | Методы крыловского типа: FOM, GMRES, CG, MINRES, BiCGStab | [pdf](./lectures/lecture-12-krylov-methods.pdf) · [docx](./lectures/docx/lecture-12-krylov-methods.docx) · [рисунок](./lectures/lecture-12-krylov-methods-fig.pdf) | CG, MINRES: [pdf](./lectures/lecture-12-cg-minres-ai.pdf)<br>BiCGStab, GMRES: [pdf](./lectures/lecture-12-bicgstab-gmres-ai.pdf) |
| 13 | Предобусловливание | [pdf](./lectures/lecture-13-preconditioning.pdf) · [docx](./lectures/docx/lecture-13-preconditioning.docx) | [pdf](./lectures/lecture-13-preconditioning-ai.pdf) |
| 14 | О проблеме собственных значений | [pdf](./lectures/lecture-14-eigenvalue-problem-intro.pdf) · [docx](./lectures/docx/lecture-14-eigenvalue-problem-intro.docx) | — |
| 15 | Метод Данилевского | [pdf](./lectures/lecture-15-danilevsky.pdf) · [docx](./lectures/docx/lecture-15-danilevsky.docx) | см. 16 |
| 16 | Метод Крылова | [pdf](./lectures/lecture-16-krylov-method.pdf) · [docx](./lectures/docx/lecture-16-krylov-method.docx) | [pdf](./lectures/lecture-16-danilevsky-krylov-ai.pdf) |
| 17 | Методы отражений и вращений получения формы Хессенберга | [pdf](./lectures/lecture-17-hessenberg.pdf) · [docx](./lectures/docx/lecture-17-hessenberg.docx) | — |
| 18 | Итерационный степенной метод | [pdf](./lectures/lecture-18-power-method.pdf) · [docx](./lectures/docx/lecture-18-power-method.docx) | [pdf](./lectures/lecture-18-power-method-ai.pdf) |
| 19 | Метод Рэлея–Ритца | [pdf](./lectures/lecture-19-rayleigh-ritz.pdf) · [docx](./lectures/docx/lecture-19-rayleigh-ritz.docx) | в самой лекции |
| 20 | Метод вращений Якоби. QR-алгоритм. Обратные итерации | [pdf](./lectures/lecture-20-qr-algorithm.pdf) · [docx](./lectures/docx/lecture-20-qr-algorithm.docx) | [pdf](./lectures/lecture-20-qr-algorithm-ai.pdf) |
| 21 | Сингулярные числа. Сингулярное разложение | [pdf](./lectures/lecture-21-singular-values.pdf) · [docx](./lectures/docx/lecture-21-singular-values.docx) | — |
| 22 | Отделение корней нелинейного уравнения. Метод деления отрезка пополам | [pdf](./lectures/lecture-22-root-separation-bisection.pdf) · [docx](./lectures/docx/lecture-22-root-separation-bisection.docx) · [рисунок](./lectures/lecture-22-root-separation-bisection-fig.pdf) | см. 25 |
| 23 | Метод простой итерации для нелинейных уравнений | [pdf](./lectures/lecture-23-nonlinear-simple-iteration.pdf) · [docx](./lectures/docx/lecture-23-nonlinear-simple-iteration.docx) | см. 25 |
| 24 | Метод Ньютона для нелинейных уравнений | [pdf](./lectures/lecture-24-newton.pdf) · [docx](./lectures/docx/lecture-24-newton.docx) | см. 25 |
| 25 | Приближённое решение систем нелинейных уравнений | [pdf](./lectures/lecture-25-nonlinear-systems.pdf) · [docx](./lectures/docx/lecture-25-nonlinear-systems.docx) | [pdf](./lectures/lecture-25-nonlinear-equations-ai.pdf) |
| 26 | Ускорение сходимости итерационных процессов (Эйткен, Стеффенсен) | [pdf](./lectures/lecture-26-convergence-acceleration.pdf) · [docx](./lectures/docx/lecture-26-convergence-acceleration.docx) | [pdf](./lectures/lecture-26-convergence-acceleration-ai.pdf) |

Дополнения «в задачах ИИ» в формате `.docx` также лежат в [`lectures/docx/`](./lectures/docx).

---

## Дополнительная литература

| Файл | Описание | Что полезно для курса |
|---|---|---|
| [eumk-numerical-methods.pdf](./literature/eumk-numerical-methods.pdf) | ЭУМК «Численные методы», БГУ (Мандрик П. А., Репников В. И., Фалейчик Б. В.) | гл. 1–4: машинные вычисления, СЛАУ, собственные значения, нелинейные уравнения |
| [budnik-numerical-methods-notes.pdf](./literature/budnik-numerical-methods-notes.pdf) | Конспект лекций Будника А. М., 3 курс ПМ | гл. 1: нелинейные уравнения и системы |
| [repnikov-numerical-analysis-part-1.pdf](./literature/repnikov-numerical-analysis-part-1.pdf) | Репников В. И. «Методы численного анализа», ч. 1 (V семестр, 2009) | гл. I–II: нелинейные уравнения и системы; далее приближение функций |
