// Лабораторная работа 2. Параллельный блочный алгоритм перемножения матриц (OpenMP).
//
// Исследуется влияние числа потоков p и выбора параллельных циклов на время
// выполнения блочного алгоритма перемножения матриц из лекции «Блочные матрицы»:
//   (3) dopar по igl                — #pragma omp parallel for
//   (4) dopar по igl и по jgl       — #pragma omp parallel for collapse(2)
// Время сравнивается с последовательным блочным алгоритмом (2).
//
// Сборка:  g++ -std=c++17 -O3 -march=native -fopenmp -o build/lab2 lab-02-parallel-block-matrix-multiplication.cpp
// Запуск:  OMP_PLACES=cores OMP_PROC_BIND=spread ./build/lab2   — полный эксперимент, CSV в results/
//          ./build/lab2 --quick                                   — сокращённый эксперимент
//          ./build/lab2 --single p r                              — один замер для p потоков и блока r
//          ./build/lab2 --seed S ...                              — другое зерно генератора (по умолчанию 2026)

#include <omp.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

using Matrix = std::vector<double>;  // квадратная матрица N×N, хранение по строкам: a(i,k) = a[i*N + k]

// ---------------------------------------------------------------------------
// Заполнение матрицы
// ---------------------------------------------------------------------------

// Случайные целые числа из [-100, 100], записанные в double. Все произведения
// и частичные суммы по модулю меньше 2^53, поэтому вычисления точны и результаты
// разных вариантов алгоритма можно сравнивать на побитовое равенство.
void fill_random(Matrix& m, std::mt19937& gen) {
    std::uniform_int_distribution<int> dist(-100, 100);
    for (double& x : m) x = static_cast<double>(dist(gen));
}

// ---------------------------------------------------------------------------
// Макрооперация C(igl,jgl) += A(igl,kgl) · B(kgl,jgl)
//
// Общая для всех вариантов, поэтому варианты различаются только способом
// распределения макроопераций между потоками. Границы блока i0..i1, j0..j1,
// k0..k1 вычисляются вызывающим кодом один раз. Внутри: указатели на строки A и C
// вычисляются один раз на строку, адрес b(k,j) сдвигается на n, c(i,j)
// накапливается в регистре (повторяющихся вычислений нет).
// ---------------------------------------------------------------------------
inline void block_multiply_add(const double* a, const double* b, double* c, std::size_t n,
                               std::size_t i0, std::size_t i1,
                               std::size_t j0, std::size_t j1,
                               std::size_t k0, std::size_t k1) {
    for (std::size_t i = i0; i < i1; ++i) {
        const double* a_row = a + i * n;
        double* c_row = c + i * n;
        for (std::size_t j = j0; j < j1; ++j) {
            const double* b_kj = b + k0 * n + j;  // b(k0, j)
            double s = c_row[j];
            for (std::size_t k = k0; k < k1; ++k, b_kj += n) {
                s += a_row[k] * *b_kj;
            }
            c_row[j] = s;
        }
    }
}

// Число блоков по одному измерению: Q = ceil(N / r).
inline std::size_t blocks(std::size_t n, std::size_t r) { return (n + r - 1) / r; }

// ---------------------------------------------------------------------------
// Последовательный блочный алгоритм (2) — эталон по времени и по результату.
// ---------------------------------------------------------------------------
void multiply_sequential(const Matrix& A, const Matrix& B, Matrix& C, std::size_t n, std::size_t r) {
    const double* a = A.data();
    const double* b = B.data();
    double* c = C.data();
    const std::size_t q = blocks(n, r);

    std::fill(C.begin(), C.end(), 0.0);
    for (std::size_t ig = 0; ig < q; ++ig) {
        const std::size_t i0 = ig * r, i1 = std::min(i0 + r, n);
        for (std::size_t jg = 0; jg < q; ++jg) {
            const std::size_t j0 = jg * r, j1 = std::min(j0 + r, n);
            for (std::size_t kg = 0; kg < q; ++kg) {
                const std::size_t k0 = kg * r, k1 = std::min(k0 + r, n);
                block_multiply_add(a, b, c, n, i0, i1, j0, j1, k0, k1);
            }
        }
    }
}

// Обнуление C параллельно по строкам (тем же числом потоков, что и вычисления).
void zero_parallel(Matrix& C, std::size_t n, int p) {
    double* c = C.data();
#pragma omp parallel for num_threads(p) schedule(static)
    for (std::size_t i = 0; i < n; ++i) {
        std::fill(c + i * n, c + (i + 1) * n, 0.0);
    }
}

// ---------------------------------------------------------------------------
// Алгоритм (3): потоки образуются циклом по igl.
//
//   dopar igl = 0, Q-1
//     do jgl = 0, Q-1
//       do kgl = 0, Q-1
//         C(igl,jgl) += A(igl,kgl) · B(kgl,jgl)
//
// Итерации igl независимы: каждая вычисляет свою блочную строку C, разные потоки
// пишут в непересекающиеся части C, синхронизация не нужна. Q итераций делятся
// между p потоками статически (по ceil(Q/p) или floor(Q/p) итераций на поток).
// ---------------------------------------------------------------------------
void multiply_parallel_outer(const Matrix& A, const Matrix& B, Matrix& C, std::size_t n, std::size_t r, int p) {
    const double* a = A.data();
    const double* b = B.data();
    double* c = C.data();
    const std::size_t q = blocks(n, r);

    zero_parallel(C, n, p);
#pragma omp parallel for num_threads(p) schedule(static)
    for (std::size_t ig = 0; ig < q; ++ig) {
        const std::size_t i0 = ig * r, i1 = std::min(i0 + r, n);
        for (std::size_t jg = 0; jg < q; ++jg) {
            const std::size_t j0 = jg * r, j1 = std::min(j0 + r, n);
            for (std::size_t kg = 0; kg < q; ++kg) {
                const std::size_t k0 = kg * r, k1 = std::min(k0 + r, n);
                block_multiply_add(a, b, c, n, i0, i1, j0, j1, k0, k1);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Алгоритм (4): потоки образуются циклами по igl и по jgl.
//
//   dopar igl = 0, Q-1
//     dopar jgl = 0, Q-1
//       do kgl = 0, Q-1
//         C(igl,jgl) += A(igl,kgl) · B(kgl,jgl)
//
// collapse(2) объединяет два цикла в один из Q^2 итераций (пар (igl, jgl)),
// которые делятся между потоками. Каждая итерация вычисляет свой блок C.
// Цикл по kgl параллелить нельзя: все его итерации пишут в один и тот же блок
// C(igl,jgl), это была бы гонка данных.
// ---------------------------------------------------------------------------
void multiply_parallel_collapse(const Matrix& A, const Matrix& B, Matrix& C, std::size_t n, std::size_t r, int p) {
    const double* a = A.data();
    const double* b = B.data();
    double* c = C.data();
    const std::size_t q = blocks(n, r);

    zero_parallel(C, n, p);
#pragma omp parallel for collapse(2) num_threads(p) schedule(static)
    for (std::size_t ig = 0; ig < q; ++ig) {
        for (std::size_t jg = 0; jg < q; ++jg) {
            // Границы вычисляются один раз на итерацию (igl, jgl): после collapse
            // тело выполняется один раз на пару, отдельного уровня igl нет.
            const std::size_t i0 = ig * r, i1 = std::min(i0 + r, n);
            const std::size_t j0 = jg * r, j1 = std::min(j0 + r, n);
            for (std::size_t kg = 0; kg < q; ++kg) {
                const std::size_t k0 = kg * r, k1 = std::min(k0 + r, n);
                block_multiply_add(a, b, c, n, i0, i1, j0, j1, k0, k1);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Дополнительно (не требуется заданием): вариант (4) с порядком i-k-j внутри
// макрооперации. Внутренний цикл идёт по j с шагом 1 и векторизуется (AVX2).
// ---------------------------------------------------------------------------
void multiply_parallel_collapse_ikj(const Matrix& A, const Matrix& B, Matrix& C, std::size_t n, std::size_t r, int p) {
    const double* a = A.data();
    const double* b = B.data();
    double* c = C.data();
    const std::size_t q = blocks(n, r);

    zero_parallel(C, n, p);
#pragma omp parallel for collapse(2) num_threads(p) schedule(static)
    for (std::size_t ig = 0; ig < q; ++ig) {
        for (std::size_t jg = 0; jg < q; ++jg) {
            const std::size_t i0 = ig * r, i1 = std::min(i0 + r, n);
            const std::size_t j0 = jg * r, j1 = std::min(j0 + r, n);
            for (std::size_t kg = 0; kg < q; ++kg) {
                const std::size_t k0 = kg * r, k1 = std::min(k0 + r, n);
                for (std::size_t i = i0; i < i1; ++i) {
                    const double* a_row = a + i * n;
                    double* c_row = c + i * n;
                    for (std::size_t k = k0; k < k1; ++k) {
                        const double a_ik = a_row[k];
                        const double* b_row = b + k * n;
                        for (std::size_t j = j0; j < j1; ++j) c_row[j] += a_ik * b_row[j];
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Замер времени
// ---------------------------------------------------------------------------

struct Timing {
    double median;  // медиана по повторам, с
    double min;     // минимум по повторам, с
    int reps;       // число повторов
};

// Выполняет f() не менее 3 раз (и до 10 раз, пока суммарное время меньше 2 с),
// возвращает медиану и минимум. Время — настенное (wall-clock): для параллельной
// программы важно именно оно, а не суммарное процессорное время потоков.
template <class F>
Timing measure(F&& f) {
    std::vector<double> t;
    double total = 0.0;
    do {
        const double start = omp_get_wtime();
        f();
        const double dt = omp_get_wtime() - start;
        t.push_back(dt);
        total += dt;
    } while (t.size() < 3 || (t.size() < 10 && total < 2.0));

    std::sort(t.begin(), t.end());
    const std::size_t m = t.size();
    const double median = (m % 2) ? t[m / 2] : 0.5 * (t[m / 2 - 1] + t[m / 2]);
    return {median, t.front(), static_cast<int>(m)};
}

double gflops(std::size_t n, double seconds) {
    const double nd = static_cast<double>(n);
    return 2.0 * nd * nd * nd / seconds * 1e-9;  // 2N^3 операций
}

bool same(const Matrix& x, const Matrix& y) {
    return std::memcmp(x.data(), y.data(), x.size() * sizeof(double)) == 0;
}

// ---------------------------------------------------------------------------
// Эксперименты
// ---------------------------------------------------------------------------

struct Row {
    std::size_t r;
    std::string variant;  // sequential | outer | collapse | collapse-ikj
    int p;
    Timing time;
    double speedup;       // T_посл / T_p
};

void write_csv(const std::string& path, std::size_t n, const std::vector<Row>& rows) {
    std::ofstream out(path);
    out << "N,r,variant,p,time_median_s,time_min_s,reps,speedup,efficiency,gflops\n";
    for (const Row& row : rows) {
        char line[200];
        std::snprintf(line, sizeof line, "%zu,%zu,%s,%d,%.6f,%.6f,%d,%.4f,%.4f,%.3f\n",
                      n, row.r, row.variant.c_str(), row.p, row.time.median, row.time.min,
                      row.time.reps, row.speedup, row.speedup / row.p, gflops(n, row.time.median));
        out << line;
    }
}

void print_row(std::size_t n, const Row& row) {
    // Названия дополнены пробелами вручную: printf считает ширину в байтах, а не в символах UTF-8.
    const char* name = row.variant == "sequential" ? "последовательный (2)"
                     : row.variant == "outer"      ? "(3) igl             "
                     : row.variant == "collapse"   ? "(4) igl, jgl        "
                                                   : "(4) i-k-j           ";
    std::printf("  %s  p=%2d  %8.4f с  (min %.4f, повторов %2d)  %6.2f GFLOP/s  "
                "ускорение %5.2f  эффективность %5.1f%%\n",
                name, row.p, row.time.median, row.time.min, row.time.reps,
                gflops(n, row.time.median), row.speedup, 100.0 * row.speedup / row.p);
    std::fflush(stdout);
}

// Для одного r: последовательный эталон, затем варианты (3) и (4) для каждого p.
void run_for_block(const Matrix& A, const Matrix& B, std::size_t n, std::size_t r,
                   const std::vector<int>& threads, bool with_ikj, std::vector<Row>& rows) {
    Matrix C_ref(n * n), C(n * n);

    std::printf("N = %zu, r = %zu, Q = %zu блоков по каждому измерению\n", n, r, blocks(n, r));
    Row seq{r, "sequential", 1, measure([&] { multiply_sequential(A, B, C_ref, n, r); }), 1.0};
    rows.push_back(seq);
    print_row(n, seq);
    const double t_seq = seq.time.median;

    // t_base — время, относительно которого считается ускорение.
    auto run = [&](const char* variant, auto&& fn, int p, double t_base) {
        Row row{r, variant, p, measure([&] { fn(A, B, C, n, r, p); }), 0.0};
        row.speedup = t_base > 0.0 ? t_base / row.time.median : 1.0;  // t_base = 0: замер сам является базой
        if (!same(C, C_ref)) {
            std::fprintf(stderr, "ОШИБКА: вариант %s, p=%d, r=%zu — результат не совпал с последовательным\n",
                         variant, p, r);
            std::exit(1);
        }
        rows.push_back(row);
        print_row(n, row);
        return row.time.median;
    };

    // Для варианта i-k-j ускорение считается относительно него же на одном потоке:
    // сравнивать его с (2) некорректно, у них разный порядок обхода памяти.
    double t_ikj1 = 0.0;
    if (with_ikj) t_ikj1 = run("collapse-ikj", multiply_parallel_collapse_ikj, 1, 0.0);

    for (int p : threads) {
        run("outer", multiply_parallel_outer, p, t_seq);
        run("collapse", multiply_parallel_collapse, p, t_seq);
        if (with_ikj && p != 1) run("collapse-ikj", multiply_parallel_collapse_ikj, p, t_ikj1);
    }
    std::printf("\n");
}

// Самопроверка: параллельные варианты совпадают с последовательным для разных
// N, r (в том числе r, не делящих N, и r > N) и p (в том числе p > Q).
void self_test(std::mt19937& gen) {
    for (std::size_t n : {1, 7, 31, 64, 100, 130}) {
        Matrix A(n * n), B(n * n), C_ref(n * n), C(n * n);
        fill_random(A, gen);
        fill_random(B, gen);
        for (std::size_t r : {1, 3, 8, 30, 128}) {
            multiply_sequential(A, B, C_ref, n, r);
            for (int p : {1, 2, 3, 5, 12}) {
                multiply_parallel_outer(A, B, C, n, r, p);
                if (!same(C, C_ref)) { std::fprintf(stderr, "self-test: outer N=%zu r=%zu p=%d\n", n, r, p); std::exit(1); }
                multiply_parallel_collapse(A, B, C, n, r, p);
                if (!same(C, C_ref)) { std::fprintf(stderr, "self-test: collapse N=%zu r=%zu p=%d\n", n, r, p); std::exit(1); }
                multiply_parallel_collapse_ikj(A, B, C, n, r, p);
                if (!same(C, C_ref)) { std::fprintf(stderr, "self-test: ikj N=%zu r=%zu p=%d\n", n, r, p); std::exit(1); }
            }
        }
    }
    // Последовательный алгоритм на примере, посчитанном вручную.
    Matrix A{1, 2, 3, 4}, B{5, 6, 7, 8}, C(4);
    multiply_sequential(A, B, C, 2, 1);
    if (C != Matrix{19, 22, 43, 50}) { std::fprintf(stderr, "self-test: 2x2\n"); std::exit(1); }
    std::printf("Самопроверка пройдена: варианты (3), (4) совпадают с (2) для N=1..130, r=1..128, p=1..12\n\n");
}

void print_environment() {
    const char* places = std::getenv("OMP_PLACES");
    const char* bind = std::getenv("OMP_PROC_BIND");
    std::printf("OpenMP %d, omp_get_num_procs() = %d, omp_get_max_threads() = %d\n",
                _OPENMP, omp_get_num_procs(), omp_get_max_threads());
    std::printf("OMP_PLACES = %s, OMP_PROC_BIND = %s\n\n", places ? places : "(не задано)", bind ? bind : "(не задано)");
}

int main(int argc, char** argv) {
    unsigned seed = 2026;
    bool quick = false;
    int single_p = 0;
    std::size_t single_r = 0;

    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--quick")) quick = true;
        else if (!std::strcmp(argv[i], "--seed") && i + 1 < argc) seed = std::strtoul(argv[++i], nullptr, 10);
        else if (!std::strcmp(argv[i], "--single") && i + 2 < argc) {
            single_p = std::atoi(argv[++i]);
            single_r = std::strtoul(argv[++i], nullptr, 10);
        } else {
            std::fprintf(stderr, "Использование: %s [--quick] [--seed S] [--single p r]\n", argv[0]);
            return 2;
        }
    }

    print_environment();
    std::mt19937 gen(seed);
    self_test(gen);

    const std::size_t n = 2000;  // порядок матриц (задан в условии)
    Matrix A(n * n), B(n * n);
    fill_random(A, gen);
    fill_random(B, gen);

    // Прогрев: создание пула потоков OpenMP до замеров, чтобы его стоимость
    // не попала в первый замер.
#pragma omp parallel num_threads(omp_get_num_procs())
    { (void)omp_get_thread_num(); }

    if (single_p > 0) {
        std::vector<Row> rows;
        run_for_block(A, B, n, single_r, {single_p}, true, rows);
        return 0;
    }

    // Число потоков: от 1 до числа логических процессоров (на тестовой машине
    // 6 физических ядер, 12 логических).
    const int max_p = omp_get_num_procs();
    std::vector<int> threads;
    if (quick) threads = {1, 2, 4, 6, max_p};
    else for (int p = 1; p <= max_p; ++p) threads.push_back(p);

    std::filesystem::create_directories("results");
    std::vector<Row> rows;

    // Основной эксперимент: r = 50 (Q = 40).
    std::printf("=== Основной эксперимент: r = 50 ===\n\n");
    run_for_block(A, B, n, 50, threads, true, rows);

    // Дополнительно: r = 100 (Q = 20) — меньше итераций внешнего цикла,
    // сильнее проявляется неравномерность распределения между потоками.
    if (!quick) {
        std::printf("=== Дополнительно: r = 100 ===\n\n");
        run_for_block(A, B, n, 100, threads, false, rows);
    }

    write_csv(quick ? "results/threads-quick.csv" : "results/threads.csv", n, rows);
    std::printf("Готово. Результаты сохранены в results/\n");
    return 0;
}
