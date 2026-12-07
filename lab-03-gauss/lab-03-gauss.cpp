// Лабораторная работа 3. Метод Гаусса.
//
// Решение СЛАУ Ax = b методом Гаусса без выбора ведущего элемента (прямой ход —
// формулы (6)–(8) лекции «Метод Гаусса», обратный ход — формулы (9)) и методом
// Гаусса с выбором ведущего элемента по столбцу (псевдокод со стр. 14 лекции).
// Сравниваются вычислительная погрешность и время.
//
// Матрица A порядка n — случайные числа из [-100, 100], точное решение
// x = (m, m+1, ..., n+m-1), правая часть b = Ax.
//
// Сборка:  g++ -std=c++17 -O3 -march=native -o build/lab3 lab-03-gauss.cpp
// Запуск:  ./build/lab3                — основной расчёт (n = 2000, m = 5) и доп. эксперименты
//          ./build/lab3 --quick        — без дополнительных экспериментов
//          ./build/lab3 --n N --m M    — другие n и m
//          ./build/lab3 --seed S       — другое зерно генератора (по умолчанию 2026)
//
// Индексация, как в формулах лекции и во «Вспомогательных материалах», — с единицы:
// массивы имеют размер n+1 (вектор) и (n+1)×(n+1) (матрица), элементы с индексом 0
// избыточны и не используются.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

// ---------------------------------------------------------------------------
// Матрица и вектор с индексацией от 1
// ---------------------------------------------------------------------------

using Vector = std::vector<double>;  // элементы x[1..n], x[0] избыточен

struct Matrix {
    std::size_t n = 0;
    std::vector<double> data;  // хранение по строкам: a(i,j) = data[i*(n+1) + j]

    explicit Matrix(std::size_t order) : n(order), data((order + 1) * (order + 1), 0.0) {}
    double& operator()(std::size_t i, std::size_t j) { return data[i * (n + 1) + j]; }
    double operator()(std::size_t i, std::size_t j) const { return data[i * (n + 1) + j]; }
    double* row(std::size_t i) { return data.data() + i * (n + 1); }  // указатель на a(i,0)
    const double* row(std::size_t i) const { return data.data() + i * (n + 1); }
};

// ---------------------------------------------------------------------------
// Входные данные
// ---------------------------------------------------------------------------

// Случайная матрица: элементы равномерно распределены на [-100, 100].
Matrix random_matrix(std::size_t n, std::mt19937& gen) {
    std::uniform_real_distribution<double> dist(-100.0, 100.0);
    Matrix A(n);
    for (std::size_t i = 1; i <= n; ++i)
        for (std::size_t j = 1; j <= n; ++j) A(i, j) = dist(gen);
    return A;
}

// Точное решение x = (m, m+1, ..., n+m-1).
Vector exact_solution(std::size_t n, double m) {
    Vector x(n + 1, 0.0);
    for (std::size_t i = 1; i <= n; ++i) x[i] = m + static_cast<double>(i - 1);
    return x;
}

// Произведение Ax. Суммы накапливаются в long double (64-битная мантисса на x86),
// поэтому каждая компонента — правильно округлённое к double точное значение
// (с точностью до последнего разряда). Так погрешность самого вычисления b = Ax
// и невязки не смешивается с погрешностью метода Гаусса.
Vector multiply(const Matrix& A, const Vector& x) {
    const std::size_t n = A.n;
    Vector y(n + 1, 0.0);
    for (std::size_t i = 1; i <= n; ++i) {
        const double* a_i = A.row(i);
        long double s = 0.0L;
        for (std::size_t j = 1; j <= n; ++j) s += static_cast<long double>(a_i[j]) * x[j];
        y[i] = static_cast<double>(s);
    }
    return y;
}

// ---------------------------------------------------------------------------
// Нормы
// ---------------------------------------------------------------------------

double norm2(const Vector& v) {  // евклидова норма, ||v||_2 = sqrt(sum v_i^2)
    long double s = 0.0L;
    for (std::size_t i = 1; i < v.size(); ++i) s += static_cast<long double>(v[i]) * v[i];
    return static_cast<double>(std::sqrt(s));
}

double norm_inf(const Vector& v) {  // максимум-норма, ||v||_inf = max |v_i|
    double s = 0.0;
    for (std::size_t i = 1; i < v.size(); ++i) s = std::max(s, std::fabs(v[i]));
    return s;
}

double norm_inf(const Matrix& A) {  // ||A||_inf = max_i sum_j |a_ij|
    double s = 0.0;
    for (std::size_t i = 1; i <= A.n; ++i) {
        double row = 0.0;
        for (std::size_t j = 1; j <= A.n; ++j) row += std::fabs(A(i, j));
        s = std::max(s, row);
    }
    return s;
}

double max_abs(const Matrix& A) {
    double s = 0.0;
    for (std::size_t i = 1; i <= A.n; ++i)
        for (std::size_t j = 1; j <= A.n; ++j) s = std::max(s, std::fabs(A(i, j)));
    return s;
}

// ---------------------------------------------------------------------------
// Метод Гаусса
// ---------------------------------------------------------------------------

// Характеристики прямого хода, важные для анализа устойчивости.
struct EliminationInfo {
    double min_pivot = INFINITY;  // наименьший по модулю ведущий элемент
    double max_element = 0.0;     // max |a_ij^(k)| по всем шагам (для коэффициента роста)
    std::size_t swaps = 0;        // число перестановок строк
};

// Один шаг k прямого хода: исключение x_k из уравнений k+1..n (формулы (6)–(8)).
// Шаблонный параметр Track включает подсчёт max |a_ij^(k)|; в замеряемых запусках
// он выключен, чтобы не замедлять внутренний цикл.
template <bool Track>
inline void eliminate_column(Matrix& A, Vector& b, std::size_t k, EliminationInfo& info) {
    const std::size_t n = A.n;
    const double* a_k = A.row(k);
    const double a_kk = a_k[k];
    if (a_kk == 0.0) throw std::runtime_error("нулевой ведущий элемент на шаге " + std::to_string(k));
    info.min_pivot = std::min(info.min_pivot, std::fabs(a_kk));

    const double b_k = b[k];
    for (std::size_t i = k + 1; i <= n; ++i) {
        double* a_i = A.row(i);
        const double l_ik = a_i[k] / a_kk;            // (6)  l_ik = a_ik / a_kk
        b[i] -= l_ik * b_k;                           // (7)  b_i = b_i - l_ik b_k
        double row_max = 0.0;
        for (std::size_t j = k + 1; j <= n; ++j) {    // (8)  a_ij = a_ij - l_ik a_kj
            a_i[j] -= l_ik * a_k[j];
            if constexpr (Track) row_max = std::max(row_max, std::fabs(a_i[j]));
        }
        if constexpr (Track) info.max_element = std::max(info.max_element, row_max);
    }
}

// Прямой ход без выбора ведущего элемента: k = 1, ..., n-1.
template <bool Track = false>
EliminationInfo forward_no_pivoting(Matrix& A, Vector& b) {
    EliminationInfo info;
    if constexpr (Track) info.max_element = max_abs(A);
    for (std::size_t k = 1; k + 1 <= A.n; ++k) eliminate_column<Track>(A, b, k, info);
    info.min_pivot = std::min(info.min_pivot, std::fabs(A(A.n, A.n)));
    return info;
}

// Прямой ход с выбором ведущего элемента по столбцу (псевдокод со стр. 14 лекции):
// на шаге k среди элементов a_kk, ..., a_nk k-го столбца выбирается наибольший по
// модулю, строка с ним меняется местами с k-й строкой, затем выполняется обычное
// исключение. Переставляются только элементы a_kj..a_nj (j >= k) и b: элементы
// с j < k уже обнулены и в дальнейших вычислениях не участвуют.
template <bool Track = false>
EliminationInfo forward_partial_pivoting(Matrix& A, Vector& b) {
    const std::size_t n = A.n;
    EliminationInfo info;
    if constexpr (Track) info.max_element = max_abs(A);
    for (std::size_t k = 1; k + 1 <= n; ++k) {
        // Выбор наибольшего по модулю элемента в k-м столбце подматрицы
        std::size_t p = k;
        double best = std::fabs(A(k, k));
        for (std::size_t i = k + 1; i <= n; ++i) {
            const double v = std::fabs(A(i, k));
            if (v > best) { best = v; p = i; }
        }
        // Перестановка строк k и p — ведущим становится наибольший элемент
        if (p != k) {
            std::swap_ranges(A.row(k) + k, A.row(k) + n + 1, A.row(p) + k);
            std::swap(b[k], b[p]);
            ++info.swaps;
        }
        eliminate_column<Track>(A, b, k, info);
    }
    info.min_pivot = std::min(info.min_pivot, std::fabs(A(n, n)));
    return info;
}

// Обратный ход (формулы (9)):
//   x_n = b_n / a_nn,
//   x_i = (b_i - sum_{j=i+1}^{n} a_ij x_j) / a_ii,  i = n-1, ..., 1.
Vector back_substitution(const Matrix& U, const Vector& b) {
    const std::size_t n = U.n;
    Vector x(n + 1, 0.0);
    x[n] = b[n] / U(n, n);
    for (std::size_t i = n - 1; i >= 1; --i) {
        const double* u_i = U.row(i);
        double s = b[i];
        for (std::size_t j = i + 1; j <= n; ++j) s -= u_i[j] * x[j];
        x[i] = s / u_i[i];
    }
    return x;
}

enum class Pivoting { None, Column };

// Решение системы. A и b передаются по значению: исходные данные не портятся.
Vector solve(Matrix A, Vector b, Pivoting pivoting, EliminationInfo* info = nullptr) {
    EliminationInfo r = pivoting == Pivoting::None ? forward_no_pivoting(A, b) : forward_partial_pivoting(A, b);
    if (info) *info = r;
    return back_substitution(A, b);
}

// Тот же прямой ход с подсчётом max |a_ij^(k)| — для коэффициента роста g(A).
EliminationInfo analyse(Matrix A, Vector b, Pivoting pivoting) {
    return pivoting == Pivoting::None ? forward_no_pivoting<true>(A, b) : forward_partial_pivoting<true>(A, b);
}

// ---------------------------------------------------------------------------
// Число обусловленности cond_inf(A) = ||A||_inf ||A^{-1}||_inf
//
// A^{-1} вычисляется по столбцам: X e_j решает A x = e_j. Используется LU-разложение
// с выбором ведущего элемента по столбцу (PA = LU, L хранится на месте нулевых
// элементов — компактная схема (13)), затем для каждого e_j решаются Ly = P e_j
// и Ux = y. Строки |A^{-1}| суммируются по мере вычисления столбцов.
// ---------------------------------------------------------------------------
double inverse_norm_inf(Matrix A) {
    const std::size_t n = A.n;
    std::vector<std::size_t> perm(n + 1);
    for (std::size_t i = 1; i <= n; ++i) perm[i] = i;

    for (std::size_t k = 1; k + 1 <= n; ++k) {
        std::size_t p = k;
        for (std::size_t i = k + 1; i <= n; ++i)
            if (std::fabs(A(i, k)) > std::fabs(A(p, k))) p = i;
        if (p != k) {
            std::swap_ranges(A.row(k) + 1, A.row(k) + n + 1, A.row(p) + 1);  // вместе с L
            std::swap(perm[k], perm[p]);
        }
        const double* a_k = A.row(k);
        for (std::size_t i = k + 1; i <= n; ++i) {
            double* a_i = A.row(i);
            const double l = a_i[k] / a_k[k];
            a_i[k] = l;  // l_ik на месте a_ik
            for (std::size_t j = k + 1; j <= n; ++j) a_i[j] -= l * a_k[j];
        }
    }

    // inv_perm[r] — строка PA, в которую попала исходная строка r
    std::vector<std::size_t> inv_perm(n + 1);
    for (std::size_t i = 1; i <= n; ++i) inv_perm[perm[i]] = i;

    std::vector<double> row_sum(n + 1, 0.0);
    Vector y(n + 1);
    for (std::size_t col = 1; col <= n; ++col) {
        // Ly = P e_col: единица стоит в позиции inv_perm[col], выше неё y = 0
        std::fill(y.begin(), y.end(), 0.0);
        const std::size_t start = inv_perm[col];
        y[start] = 1.0;
        for (std::size_t i = start + 1; i <= n; ++i) {
            const double* a_i = A.row(i);
            double s = 0.0;
            for (std::size_t j = start; j < i; ++j) s += a_i[j] * y[j];
            y[i] = -s;
        }
        // Ux = y
        for (std::size_t i = n; i >= 1; --i) {
            const double* a_i = A.row(i);
            double s = y[i];
            for (std::size_t j = i + 1; j <= n; ++j) s -= a_i[j] * y[j];
            y[i] = s / a_i[i];
            row_sum[i] += std::fabs(y[i]);
        }
    }
    return *std::max_element(row_sum.begin() + 1, row_sum.end());
}

// ---------------------------------------------------------------------------
// Оценка результата
// ---------------------------------------------------------------------------

struct Report {
    Vector x;                 // приближённое решение x*
    double time = 0.0;        // время решения (прямой и обратный ход), с
    double residual_2 = 0.0, residual_inf = 0.0;  // ||b - Ax*||
    double error_2 = 0.0, error_inf = 0.0;        // ||x - x*|| / ||x||
    EliminationInfo info;
    double growth = 0.0;      // g(A) = max_k max|a_ij^(k)| / max|a_ij|
};

template <class F>
double median_time(F&& f, int reps) {
    std::vector<double> t;
    for (int r = 0; r < reps; ++r) {
        const auto start = std::chrono::steady_clock::now();
        f();
        const auto stop = std::chrono::steady_clock::now();
        t.push_back(std::chrono::duration<double>(stop - start).count());
    }
    std::sort(t.begin(), t.end());
    return t[t.size() / 2];
}

Report evaluate(const Matrix& A, const Vector& b, const Vector& x_exact, Pivoting pivoting, int reps) {
    Report rep;
    rep.time = median_time([&] { rep.x = solve(A, b, pivoting, &rep.info); }, reps);

    const Vector Ax = multiply(A, rep.x);
    Vector r(A.n + 1, 0.0), e(A.n + 1, 0.0);
    for (std::size_t i = 1; i <= A.n; ++i) {
        r[i] = b[i] - Ax[i];
        e[i] = x_exact[i] - rep.x[i];
    }
    rep.residual_2 = norm2(r);
    rep.residual_inf = norm_inf(r);
    rep.error_2 = norm2(e) / norm2(x_exact);
    rep.error_inf = norm_inf(e) / norm_inf(x_exact);

    const EliminationInfo full = analyse(A, b, pivoting);
    rep.growth = full.max_element / max_abs(A);
    return rep;
}

void print_report(const char* title, const Report& rep, const Vector& x_exact) {
    std::printf("%s\n", title);
    std::printf("  Первые 5 координат x*:\n");
    for (std::size_t i = 1; i <= 5 && i < rep.x.size(); ++i)
        std::printf("    x*[%zu] = %.15f   (точное %g, отклонение %.3e)\n",
                    i, rep.x[i], x_exact[i], rep.x[i] - x_exact[i]);
    std::printf("  ||b - Ax*||_2   = %.6e\n", rep.residual_2);
    std::printf("  ||b - Ax*||_inf = %.6e\n", rep.residual_inf);
    std::printf("  ||x - x*||_2   / ||x||_2   = %.6e\n", rep.error_2);
    std::printf("  ||x - x*||_inf / ||x||_inf = %.6e\n", rep.error_inf);
    std::printf("  Время (прямой + обратный ход) = %.3f с\n", rep.time);
    std::printf("  Наименьший |ведущий элемент| = %.6e, перестановок строк = %zu\n",
                rep.info.min_pivot, rep.info.swaps);
    std::printf("  Коэффициент роста g(A) = %.3f\n\n", rep.growth);
    std::fflush(stdout);
}

// ---------------------------------------------------------------------------
// Эксперименты
// ---------------------------------------------------------------------------

// Основной расчёт по заданию: n = 2000, m = 5.
void main_experiment(std::size_t n, double m, unsigned seed) {
    std::mt19937 gen(seed);
    const Matrix A = random_matrix(n, gen);
    const Vector x = exact_solution(n, m);
    const Vector b = multiply(A, x);

    std::printf("=== Основной расчёт: n = %zu, m = %g, зерно %u ===\n\n", n, m, seed);
    const Report no = evaluate(A, b, x, Pivoting::None, 3);
    print_report("Метод Гаусса без выбора ведущего элемента", no, x);
    const Report col = evaluate(A, b, x, Pivoting::Column, 3);
    print_report("Метод Гаусса с выбором ведущего элемента по столбцу", col, x);

    // Число обусловленности и проверка оценки ||x - x*|| / ||x|| <= cond(A) ||r|| / ||b||
    const auto t0 = std::chrono::steady_clock::now();
    const double normA = norm_inf(A);
    const double cond = normA * inverse_norm_inf(A);
    const double t_cond = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    const double norm_b = norm_inf(b);
    std::printf("Обусловленность: ||A||_inf = %.6e, cond_inf(A) = %.6e (вычислено за %.1f с)\n",
                normA, cond, t_cond);
    std::printf("  Оценка cond(A)·||r||/||b|| (inf-нормы): без выбора %.3e, с выбором %.3e\n",
                cond * no.residual_inf / norm_b, cond * col.residual_inf / norm_b);
    std::printf("  Фактическая погрешность:                без выбора %.3e, с выбором %.3e\n\n",
                no.error_inf, col.error_inf);

    std::ofstream out("results/main.csv");
    out << "method,x1,x2,x3,x4,x5,residual_2,residual_inf,error_2,error_inf,time_s,min_pivot,swaps,growth\n";
    for (const auto& [name, rep] : {std::pair<const char*, const Report&>{"no-pivoting", no},
                                    std::pair<const char*, const Report&>{"column-pivoting", col}}) {
        char line[512];
        std::snprintf(line, sizeof line, "%s,%.15f,%.15f,%.15f,%.15f,%.15f,%.6e,%.6e,%.6e,%.6e,%.4f,%.6e,%zu,%.4f\n",
                      name, rep.x[1], rep.x[2], rep.x[3], rep.x[4], rep.x[5], rep.residual_2, rep.residual_inf,
                      rep.error_2, rep.error_inf, rep.time, rep.info.min_pivot, rep.info.swaps, rep.growth);
        out << line;
    }
    std::ofstream c("results/condition.csv");
    c << "n,norm_A_inf,cond_inf\n" << n << "," << normA << "," << cond << "\n";
}

// Зависимость погрешности и коэффициента роста от n (несколько случайных матриц на каждое n).
void size_experiment(double m, unsigned seed) {
    std::printf("=== Зависимость от порядка n (по 5 случайных матриц на каждое n) ===\n\n");
    std::ofstream out("results/errors-vs-n.csv");
    out << "n,trial,method,error_inf,error_2,residual_inf,growth,min_pivot,time_s\n";
    const int trials = 5;
    for (std::size_t n : {50, 100, 200, 300, 500, 700, 1000, 1500, 2000}) {
        std::mt19937 gen(seed + static_cast<unsigned>(n));
        for (int t = 1; t <= trials; ++t) {
            const Matrix A = random_matrix(n, gen);
            const Vector x = exact_solution(n, m);
            const Vector b = multiply(A, x);
            for (Pivoting p : {Pivoting::None, Pivoting::Column}) {
                const Report rep = evaluate(A, b, x, p, 1);
                char line[256];
                std::snprintf(line, sizeof line, "%zu,%d,%s,%.6e,%.6e,%.6e,%.4f,%.6e,%.4f\n", n, t,
                              p == Pivoting::None ? "no-pivoting" : "column-pivoting", rep.error_inf, rep.error_2,
                              rep.residual_inf, rep.growth, rep.info.min_pivot, rep.time);
                out << line;
                std::printf("  n = %4zu  матрица %d  %-11s  погрешность %.3e  g(A) = %9.2f  min|ведущий| = %.2e  %.3f с\n",
                            n, t, p == Pivoting::None ? "без выбора" : "с выбором", rep.error_inf, rep.growth,
                            rep.info.min_pivot, rep.time);
                std::fflush(stdout);
            }
        }
    }
    std::printf("\n");
}

// Матрица с малым первым ведущим элементом: a_11 заменяется на delta.
// Демонстрирует неустойчивость схемы без выбора ведущего элемента.
void small_pivot_experiment(std::size_t n, double m, unsigned seed) {
    std::printf("=== Малый ведущий элемент: a_11 = delta, n = %zu ===\n\n", n);
    std::mt19937 gen(seed);
    Matrix A = random_matrix(n, gen);
    const Vector x = exact_solution(n, m);
    std::ofstream out("results/small-pivot.csv");
    out << "delta,method,error_inf,residual_inf,growth\n";
    for (double delta : {1e1, 1e-1, 1e-3, 1e-5, 1e-7, 1e-9, 1e-11, 1e-13, 1e-15}) {
        A(1, 1) = delta;
        const Vector b = multiply(A, x);
        for (Pivoting p : {Pivoting::None, Pivoting::Column}) {
            const Report rep = evaluate(A, b, x, p, 1);
            char line[200];
            std::snprintf(line, sizeof line, "%.0e,%s,%.6e,%.6e,%.6e\n", delta,
                          p == Pivoting::None ? "no-pivoting" : "column-pivoting",
                          rep.error_inf, rep.residual_inf, rep.growth);
            out << line;
            std::printf("  delta = %.0e  %-11s  погрешность %.3e  невязка %.3e  g(A) = %.3e\n", delta,
                        p == Pivoting::None ? "без выбора" : "с выбором", rep.error_inf, rep.residual_inf,
                        rep.growth);
            std::fflush(stdout);
        }
    }
    std::printf("\n");
}

// Классический пример 2×2: [[eps, 1], [1, 1]] x = [1 + eps, 2], точное решение (1, 1).
void two_by_two_example() {
    std::printf("=== Пример 2x2: [[eps, 1], [1, 1]], точное решение (1, 1) ===\n\n");
    for (double eps : {1e-4, 1e-8, 1e-12, 1e-16, 1e-20}) {
        Matrix A(2);
        A(1, 1) = eps; A(1, 2) = 1.0;
        A(2, 1) = 1.0; A(2, 2) = 1.0;
        Vector b{0.0, 1.0 + eps, 2.0};
        const Vector x1 = solve(A, b, Pivoting::None);
        const Vector x2 = solve(A, b, Pivoting::Column);
        std::printf("  eps = %.0e:  без выбора x* = (%.15f, %.15f),  с выбором x* = (%.15f, %.15f)\n",
                    eps, x1[1], x1[2], x2[1], x2[2]);
    }
    std::printf("\n");
}

// Самопроверка на системах, решение которых известно.
void self_test() {
    // Пример, где без перестановки нельзя: a_11 = 0
    Matrix A(3);
    const double a[3][3] = {{0, 2, 1}, {1, 1, 1}, {2, 1, 3}};
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) A(i + 1, j + 1) = a[i][j];
    const Vector x{0, 1, 2, 3};
    const Vector b = multiply(A, x);  // (7, 6, 13)
    const Vector y = solve(A, b, Pivoting::Column);
    bool ok = std::fabs(y[1] - 1) < 1e-14 && std::fabs(y[2] - 2) < 1e-14 && std::fabs(y[3] - 3) < 1e-14;
    bool threw = false;
    try { solve(A, b, Pivoting::None); } catch (const std::runtime_error&) { threw = true; }
    ok = ok && threw;

    // Небольшие случайные системы: оба метода дают решение с погрешностью ~1e-12
    std::mt19937 gen(1);
    for (std::size_t n : {1, 2, 5, 20, 100}) {
        const Matrix B = random_matrix(n, gen);
        const Vector xe = exact_solution(n, 5);
        const Vector f = multiply(B, xe);
        for (Pivoting p : {Pivoting::None, Pivoting::Column}) {
            const Vector z = solve(B, f, p);
            Vector e(n + 1, 0.0);
            for (std::size_t i = 1; i <= n; ++i) e[i] = z[i] - xe[i];
            ok = ok && norm_inf(e) / norm_inf(xe) < 1e-9;
        }
    }
    // cond(A) для диагональной матрицы diag(1, 2, 4) равно 4
    Matrix D(3);
    D(1, 1) = 1; D(2, 2) = 2; D(3, 3) = 4;
    ok = ok && std::fabs(norm_inf(D) * inverse_norm_inf(D) - 4.0) < 1e-14;

    if (!ok) { std::fprintf(stderr, "Самопроверка не пройдена\n"); std::exit(1); }
    std::printf("Самопроверка пройдена\n\n");
}

int main(int argc, char** argv) {
    std::size_t n = 2000;  // порядок системы (задан в условии)
    double m = 5;          // номер в списке студенческой группы
    unsigned seed = 2026;
    bool quick = false;

    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--quick")) quick = true;
        else if (!std::strcmp(argv[i], "--n") && i + 1 < argc) n = std::strtoul(argv[++i], nullptr, 10);
        else if (!std::strcmp(argv[i], "--m") && i + 1 < argc) m = std::atof(argv[++i]);
        else if (!std::strcmp(argv[i], "--seed") && i + 1 < argc) seed = std::strtoul(argv[++i], nullptr, 10);
        else {
            std::fprintf(stderr, "Использование: %s [--quick] [--n N] [--m M] [--seed S]\n", argv[0]);
            return 2;
        }
    }

    std::filesystem::create_directories("results");
    self_test();
    main_experiment(n, m, seed);
    if (!quick) {
        two_by_two_example();
        small_pivot_experiment(n, m, seed);
        size_experiment(m, seed);
    }
    std::printf("Готово. Результаты сохранены в results/\n");
    return 0;
}
