# Numerical Methods Course

Лабораторные работы по курсу «Численные методы» (ФПМИ БГУ, 2026).

**Студент:** Гавриленко Матвей Андреевич, группа 3  
**Преподаватель:** Лиходед Николай Александрович, профессор, доктор физико-математических наук

---

## Лабораторные работы

| № | Тема | Технологии |
|---|---|---|
| 1 | [Блочное умножение матриц (последовательное)](./lab-01-block-matrix-multiplication) | C++17, Python (matplotlib) |
| 2 | [Блочное умножение матриц (параллельное, OpenMP)](./lab-02-parallel-block-matrix-multiplication) | C++17, OpenMP, Python (matplotlib) |
| 3 | [Метод Гаусса](./lab-03-gauss) | C++17, Python (matplotlib) |
| 4 | [СЛАУ с симметричными матрицами: LDLᵀ-разложение](./lab-04-symmetric-systems) | C++17, Python (matplotlib) |
| 5 | [Метод прогонки](./lab-05-tridiagonal) | C++17, Python (matplotlib) |
| 6 | [Классические итерационные методы: Якоби, Гаусс–Зейдель, релаксация](./lab-06-classic-iterative) | C++17, Python (numpy, matplotlib) |
| 7 | [Метод сопряжённых градиентов (CG), OpenMP](./lab-07-conjugate-gradient) | C++17, OpenMP, Python (numpy, matplotlib) |
| 8 | [Предобусловливание: PCG с предобусловливателем Якоби](./lab-08-preconditioning) | C++17, Python (numpy, matplotlib) |
| 9 | [Итерационный степенной метод](./lab-09-power-method) | C++17, Python (numpy, matplotlib) |

В каждой папке — решение, README с описанием и инструкцией по запуску, графики и исходник отчёта (LaTeX).

---

## Учебные материалы

Конспекты лекций и дополнительная литература лежат в папке [`docs/`](./docs).  
Оглавление с темами: [`docs/README.md`](./docs/README.md).

---

## Структура репозитория

```
lab-NN-<тема>/
├── README.md                    — описание, параметры, формулы, сборка и запуск
├── lab-NN-<тема>.pdf            — текст задания
├── lab-NN-<тема>.cpp            — решение (C++17, в лабораторных 2 и 7 — с OpenMP)
├── Makefile                     — make (сборка), make run (расчёт), make plots (графики)
├── plot.py                      — графики и спектральный анализ (Python)
├── results/                     — результаты расчётов (CSV) и полный вывод программы
├── img/                         — графики для отчёта
├── report-lab-NN-<тема>.tex     — исходник отчёта (LaTeX)
└── report-lab-NN-<тема>.pdf     — отчёт
docs/
├── README.md                    — оглавление лекций и литературы
├── lectures/
│   ├── lecture-NN-<тема>.pdf    — конспект лекции
│   ├── lecture-NN-<тема>-ai.pdf — дополнение «в задачах ИИ»
│   ├── lecture-NN-<тема>-fig.pdf — поясняющий рисунок к лекции
│   └── docx/                    — оригиналы конспектов (.docx)
└── literature/                  — дополнительная литература
```

Инструкции по сборке, описание методов и формулы — в `README.md` внутри каждой папки.

---

## Требования

| Что | Для чего |
|---|---|
| g++ ≥ 9 (C++17), make | сборка программ; для лабораторных 2 и 7 — с поддержкой OpenMP (`-fopenmp`) |
| Python 3, `numpy`, `matplotlib` | графики и спектральный анализ (`make plots`): `pip install numpy matplotlib` |
| LaTeX (`pdflatex`, пакеты `extarticle`, `babel` с русским языком, `listings`) | сборка отчётов: `pdflatex report-….tex` дважды |

Быстрый старт для любой лабораторной:

    cd lab-NN-<тема>
    make && make run
