// Лабораторная работа 1. Блочный последовательный алгоритм перемножения матриц.
//
// Сравнивается время выполнения точечного алгоритма (1) и блочного алгоритма (2)
// из лекции «Блочные матрицы» для разных порядков матриц N и размеров блоков r.
//
// Сборка:  g++ -std=c++17 -O3 -march=native -o build/lab1 lab-01-block-matrix-multiplication.cpp
// Запуск:  ./build/lab1                 — полный эксперимент, CSV пишутся в results/
//          ./build/lab1 --quick         — сокращённый эксперимент (около минуты)
//          ./build/lab1 --single N r    — один замер для заданных N и r
//          ./build/lab1 --seed S ...    — другое зерно генератора (по умолчанию 2026)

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

// Заполняет матрицу случайными целыми числами из [-100, 100], записанными в double.
// Целые значения выбраны намеренно: любое произведение не превосходит 10^4 по модулю,
// а любая частичная сумма — N·10^4 ≤ 2.1·10^7 < 2^53. Поэтому все вычисления в double
// выполняются ТОЧНО, без ошибок округления, и результат не зависит от порядка
// суммирования. Это позволяет сравнивать результаты точечного и блочного алгоритмов
// на побитовое равенство.
void fill_random(Matrix& m, std::mt19937& gen) {
    std::uniform_int_distribution<int> dist(-100, 100);
    for (double& x : m) x = static_cast<double>(dist(gen));
}

// ---------------------------------------------------------------------------
// Точечный алгоритм (1)
//
//   do i = 1, N
//     do j = 1, N
//       c(i,j) = 0
//       do k = 1, N
//         c(i,j) = c(i,j) + a(i,k)·b(k,j)
// ---------------------------------------------------------------------------
void multiply_pointwise(const Matrix& A, const Matrix& B, Matrix& C, std::size_t n) {
    const double* a = A.data();
    const double* b = B.data();
    double* c = C.data();

    for (std::size_t i = 0; i < n; ++i) {
        const double* a_row = a + i * n;   // строка i матрицы A — вычисляется один раз на строку
        double* c_row = c + i * n;
        for (std::size_t j = 0; j < n; ++j) {
            const double* b_col = b + j;   // столбец j матрицы B: элементы идут с шагом n
            double s = 0.0;                // c(i,j) накапливается в регистре
            for (std::size_t k = 0; k < n; ++k) {
                s += a_row[k] * b_col[k * n];
            }
            c_row[j] = s;
        }
    }
}

// ---------------------------------------------------------------------------
// Блочный алгоритм (2)
//
//   c = 0
//   do igl = 0, Q-1
//     do jgl = 0, Q-1
//       do kgl = 0, Q-1                          ! макрооперация C(igl,jgl) += A(igl,kgl)·B(kgl,jgl)
//         do i = 1 + igl·r, (igl+1)·r
//           do j = 1 + jgl·r, (jgl+1)·r
//             do k = 1 + kgl·r, (kgl+1)·r
//               c(i,j) = c(i,j) + a(i,k)·b(k,j)
//
// Q = ceil(N / r). Если r не делит N, последние блоки неполные: их границы
// обрезаются по N.
//
// Чтобы не повторять одни и те же вычисления (требование задания):
//  * границы блока i0, i1 вычисляются один раз в цикле по igl (аналогично j0, j1 и k0, k1),
//    а не пересчитываются как 1 + igl·r и (igl+1)·r на каждой итерации внутренних циклов;
//  * указатели на строку i матриц A и C вычисляются один раз на строку блока;
//  * адрес элемента b(k,j) не вычисляется заново умножением k·n, а сдвигается на n;
//  * c(i,j) накапливается в регистре s и записывается в память один раз на макрооперацию.
// ---------------------------------------------------------------------------
void multiply_blocked(const Matrix& A, const Matrix& B, Matrix& C, std::size_t n, std::size_t r) {
    const double* a = A.data();
    const double* b = B.data();
    double* c = C.data();

    std::fill(C.begin(), C.end(), 0.0);

    for (std::size_t i0 = 0; i0 < n; i0 += r) {                 // igl
        const std::size_t i1 = std::min(i0 + r, n);
        for (std::size_t j0 = 0; j0 < n; j0 += r) {             // jgl
            const std::size_t j1 = std::min(j0 + r, n);
            for (std::size_t k0 = 0; k0 < n; k0 += r) {         // kgl
                const std::size_t k1 = std::min(k0 + r, n);

                // Макрооперация: C(igl,jgl) += A(igl,kgl) · B(kgl,jgl)
                for (std::size_t i = i0; i < i1; ++i) {
                    const double* a_row = a + i * n;
                    double* c_row = c + i * n;
                    for (std::size_t j = j0; j < j1; ++j) {
                        const double* b_kj = b + k0 * n + j;    // b(k0, j)
                        double s = c_row[j];
                        for (std::size_t k = k0; k < k1; ++k, b_kj += n) {
                            s += a_row[k] * *b_kj;
                        }
                        c_row[j] = s;
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Дополнительно (не требуется заданием): блочный алгоритм с порядком i-k-j
// во внутренней макрооперации. Множество операций то же, что в (2), но самый
// внутренний цикл идёт по j: элементы b(k,j) и c(i,j) читаются подряд, с шагом 1.
// Такой цикл компилятор векторизует (AVX2 обрабатывает 4 double за инструкцию).
// ---------------------------------------------------------------------------
void multiply_blocked_ikj(const Matrix& A, const Matrix& B, Matrix& C, std::size_t n, std::size_t r) {
    const double* a = A.data();
    const double* b = B.data();
    double* c = C.data();

    std::fill(C.begin(), C.end(), 0.0);

    for (std::size_t i0 = 0; i0 < n; i0 += r) {
        const std::size_t i1 = std::min(i0 + r, n);
        for (std::size_t j0 = 0; j0 < n; j0 += r) {
            const std::size_t j1 = std::min(j0 + r, n);
            for (std::size_t k0 = 0; k0 < n; k0 += r) {
                const std::size_t k1 = std::min(k0 + r, n);
                for (std::size_t i = i0; i < i1; ++i) {
                    const double* a_row = a + i * n;
                    double* c_row = c + i * n;
                    for (std::size_t k = k0; k < k1; ++k) {
                        const double a_ik = a_row[k];
                        const double* b_row = b + k * n;
                        for (std::size_t j = j0; j < j1; ++j) {
                            c_row[j] += a_ik * b_row[j];
                        }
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

// Выполняет f() несколько раз и возвращает медиану и минимум времени.
// Короткие запуски повторяются, пока суммарное время не достигнет ~1 с
// (не менее 3 и не более 15 повторов): так уменьшается влияние шума ОС
// и изменения частоты процессора. Запуски дольше 3 с выполняются один раз.
template <class F>
Timing measure(F&& f) {
    using clock = std::chrono::steady_clock;
    std::vector<double> t;
    double total = 0.0;
    do {
        const auto start = clock::now();
        f();
        const auto stop = clock::now();
        const double dt = std::chrono::duration<double>(stop - start).count();
        t.push_back(dt);
        total += dt;
        if (dt > 3.0) break;
    } while (t.size() < 15 && (t.size() < 3 || total < 1.0));

    std::sort(t.begin(), t.end());
    const std::size_t m = t.size();
    const double median = (m % 2) ? t[m / 2] : 0.5 * (t[m / 2 - 1] + t[m / 2]);
    return {median, t.front(), static_cast<int>(m)};
}

// Производительность в GFLOP/s: умножение матриц порядка N требует 2N^3 операций
// (N^3 умножений и N^3 сложений).
double gflops(std::size_t n, double seconds) {
    const double nd = static_cast<double>(n);
    return 2.0 * nd * nd * nd / seconds * 1e-9;
}

// Проверка корректности: побитовое совпадение с эталоном (см. комментарий к fill_random).
bool same(const Matrix& x, const Matrix& y) {
    return std::memcmp(x.data(), y.data(), x.size() * sizeof(double)) == 0;
}

// ---------------------------------------------------------------------------
// Эксперименты
// ---------------------------------------------------------------------------

struct Row {
    std::size_t n;
    std::string algorithm;  // pointwise | blocked | blocked-ikj
    std::size_t r;          // 0 для точечного алгоритма
    Timing time;
};

void write_csv(const std::string& path, const std::vector<Row>& rows) {
    std::ofstream out(path);
    out << "N,algorithm,r,time_median_s,time_min_s,reps,gflops\n";
    for (const Row& row : rows) {
        char line[160];
        std::snprintf(line, sizeof line, "%zu,%s,%zu,%.6f,%.6f,%d,%.3f\n",
                      row.n, row.algorithm.c_str(), row.r, row.time.median, row.time.min,
                      row.time.reps, gflops(row.n, row.time.median));
        out << line;
    }
}

void print_row(const Row& row, double t_pointwise) {
    // Названия дополнены пробелами вручную: printf считает ширину в байтах, а не в символах UTF-8.
    const char* name = row.algorithm == "pointwise" ? "точечный     "
                     : row.algorithm == "blocked"   ? "блочный      "
                                                    : "блочный i-k-j";
    std::printf("  %s  r=%4zu  %10.4f с  (min %.4f, повторов %2d)  %6.2f GFLOP/s  ускорение %6.2f\n",
                name, row.r, row.time.median, row.time.min, row.time.reps,
                gflops(row.n, row.time.median), t_pointwise / row.time.median);
    std::fflush(stdout);
}

// Для одного порядка N: точечный алгоритм, затем блочный для каждого r.
// Каждый результат проверяется на совпадение с точечным.
void run_for_size(std::size_t n, const std::vector<std::size_t>& block_sizes, bool with_ikj,
                  std::mt19937& gen, std::vector<Row>& rows) {
    Matrix A(n * n), B(n * n), C_ref(n * n), C(n * n);
    fill_random(A, gen);
    fill_random(B, gen);

    std::printf("N = %zu\n", n);
    Row ref{n, "pointwise", 0, measure([&] { multiply_pointwise(A, B, C_ref, n); })};
    rows.push_back(ref);
    print_row(ref, ref.time.median);

    for (std::size_t r : block_sizes) {
        if (r > n) continue;
        Row row{n, "blocked", r, measure([&] { multiply_blocked(A, B, C, n, r); })};
        if (!same(C, C_ref)) {
            std::fprintf(stderr, "ОШИБКА: блочный результат (N=%zu, r=%zu) не совпал с точечным\n", n, r);
            std::exit(1);
        }
        rows.push_back(row);
        print_row(row, ref.time.median);

        if (with_ikj) {
            Row row2{n, "blocked-ikj", r, measure([&] { multiply_blocked_ikj(A, B, C, n, r); })};
            if (!same(C, C_ref)) {
                std::fprintf(stderr, "ОШИБКА: блочный i-k-j (N=%zu, r=%zu) не совпал с точечным\n", n, r);
                std::exit(1);
            }
            rows.push_back(row2);
            print_row(row2, ref.time.median);
        }
    }
    std::printf("\n");
}

// Быстрая самопроверка на маленьких матрицах, включая случаи, когда r не делит N
// и когда r > N.
void self_test(std::mt19937& gen) {
    for (std::size_t n : {1, 2, 3, 7, 16, 31, 64, 100}) {
        Matrix A(n * n), B(n * n), C_ref(n * n), C(n * n);
        fill_random(A, gen);
        fill_random(B, gen);
        multiply_pointwise(A, B, C_ref, n);
        for (std::size_t r : {1, 2, 3, 5, 8, 30, 128}) {
            multiply_blocked(A, B, C, n, r);
            if (!same(C, C_ref)) { std::fprintf(stderr, "self-test: blocked N=%zu r=%zu\n", n, r); std::exit(1); }
            multiply_blocked_ikj(A, B, C, n, r);
            if (!same(C, C_ref)) { std::fprintf(stderr, "self-test: ikj N=%zu r=%zu\n", n, r); std::exit(1); }
        }
    }
    // Проверка самого точечного алгоритма на примере, посчитанном вручную.
    Matrix A{1, 2, 3, 4}, B{5, 6, 7, 8}, C(4);
    multiply_pointwise(A, B, C, 2);
    if (C != Matrix{19, 22, 43, 50}) { std::fprintf(stderr, "self-test: pointwise 2x2\n"); std::exit(1); }
    std::printf("Самопроверка пройдена: блочные алгоритмы совпадают с точечным для N=1..100, r=1..128\n\n");
}

int main(int argc, char** argv) {
    unsigned seed = 2026;
    bool quick = false;
    std::size_t single_n = 0, single_r = 0;

    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--quick")) quick = true;
        else if (!std::strcmp(argv[i], "--seed") && i + 1 < argc) seed = std::strtoul(argv[++i], nullptr, 10);
        else if (!std::strcmp(argv[i], "--single") && i + 2 < argc) {
            single_n = std::strtoul(argv[++i], nullptr, 10);
            single_r = std::strtoul(argv[++i], nullptr, 10);
        } else {
            std::fprintf(stderr, "Использование: %s [--quick] [--seed S] [--single N r]\n", argv[0]);
            return 2;
        }
    }

    std::mt19937 gen(seed);
    self_test(gen);

    if (single_n) {
        std::vector<Row> rows;
        run_for_size(single_n, {single_r}, true, gen, rows);
        return 0;
    }

    // Размеры блоков: единицы, десятки, сотни (по заданию), плюс промежуточные значения
    // и степени двойки для более подробной кривой.
    const std::vector<std::size_t> block_sizes = quick
        ? std::vector<std::size_t>{1, 2, 5, 30, 50, 300, 500}
        : std::vector<std::size_t>{1, 2, 5, 8, 10, 16, 20, 30, 32, 50, 64, 100, 128, 200, 256, 300, 500};

    // Порядки матриц: 500, 1000, 2000 и соседние с ними степени двойки 512, 1024, 2048.
    const std::vector<std::size_t> sizes = quick
        ? std::vector<std::size_t>{500, 512, 1000, 1024}
        : std::vector<std::size_t>{500, 512, 1000, 1024, 2000, 2048};

    std::filesystem::create_directories("results");

    // Эксперимент 1: время от размера блока для разных N.
    std::printf("=== Эксперимент 1: влияние размера блока r ===\n\n");
    std::vector<Row> rows;
    for (std::size_t n : sizes) run_for_size(n, block_sizes, true, gen, rows);
    write_csv(quick ? "results/block-sizes-quick.csv" : "results/block-sizes.csv", rows);

    // Эксперимент 2: время от N с мелким шагом вокруг степеней двойки 512 и 1024.
    // Точечный алгоритм и блочный с r = 50 (r не является степенью двойки).
    std::printf("=== Эксперимент 2: порядки матриц вблизи степеней двойки ===\n\n");
    std::vector<Row> sweep;
    std::vector<std::size_t> sweep_sizes;
    const std::size_t step = quick ? 16 : 4;
    for (std::size_t n = 480; n <= 544; n += step) sweep_sizes.push_back(n);
    for (std::size_t n = 992; n <= 1056; n += step) sweep_sizes.push_back(n);
    for (std::size_t n : sweep_sizes) {
        Matrix A(n * n), B(n * n), C_ref(n * n), C(n * n);
        fill_random(A, gen);
        fill_random(B, gen);
        Row p{n, "pointwise", 0, measure([&] { multiply_pointwise(A, B, C_ref, n); })};
        Row q{n, "blocked", 50, measure([&] { multiply_blocked(A, B, C, n, 50); })};
        if (!same(C, C_ref)) { std::fprintf(stderr, "ОШИБКА: N=%zu\n", n); return 1; }
        std::printf("N = %4zu  точечный %8.4f с   блочный r=50 %8.4f с\n", n, p.time.median, q.time.median);
        std::fflush(stdout);
        sweep.push_back(p);
        sweep.push_back(q);
    }
    write_csv(quick ? "results/size-sweep-quick.csv" : "results/size-sweep.csv", sweep);

    std::printf("\nГотово. Результаты сохранены в results/\n");
    return 0;
}
