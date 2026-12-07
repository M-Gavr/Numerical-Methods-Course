// Лабораторная работа 4. Решение систем на основе разложения симметричных матриц.
//
// Решение СЛАУ Ax = b с симметричной матрицей на основе LDL^T-разложения
// (алгоритм (5) лекции «LDLt_RtR разложения»): хранится только нижний
// треугольник матрицы, L (без единичной диагонали) записывается на место
// нижнего треугольника A, D — на место главной диагонали. Время сравнивается
// с методом Гаусса (лабораторная работа 3) на той же матрице.
//
// Матрица порядка n:
//   a_ij, i < j — случайные числа из [-100, 0];  a_ij = a_ji при i > j;
//   a_ii = -sum_{j != i} a_ij + 10^(-3),  2 <= i <= n;
//   a_11 = -sum_{j = 2..n} a_1j + 10^(2-k).
// Точное решение x = (m, m+1, ..., n+m-1), правая часть b = Ax.
//
// Сборка:  g++ -std=c++17 -O3 -march=native -o build/lab4 lab-04-symmetric-systems.cpp
// Запуск:  ./build/lab4                     — основной расчёт (n = 2000, m = 5, k = 3) и доп. эксперимент
//          ./build/lab4 --quick             — только основной расчёт
//          ./build/lab4 --n N --m M --k K   — другие параметры
//          ./build/lab4 --seed S            — другое зерно генератора (по умолчанию 2026)
//
// Индексация — с единицы, как в формулах лекции; элементы с индексом 0 избыточны.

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

using Vector = std::vector<double>;  // элементы x[1..n], x[0] избыточен

// ---------------------------------------------------------------------------
// Симметричная матрица: хранится только нижний треугольник
//
// Строки нижнего треугольника записаны подряд (упакованное хранение):
// a(i,j), j <= i, лежит по индексу i(i-1)/2 + j - 1. Всего n(n+1)/2 элементов —
// вдвое меньше, чем у полной матрицы. Строка i — непрерывный участок памяти.
// ---------------------------------------------------------------------------
struct SymmetricMatrix {
    std::size_t n = 0;
    std::vector<double> data;
    std::vector<std::size_t> row_start;  // row_start[i] — индекс a(i,1) в data

    explicit SymmetricMatrix(std::size_t order) : n(order), data(order * (order + 1) / 2), row_start(order + 1) {
        for (std::size_t i = 1; i <= n; ++i) row_start[i] = (i - 1) * i / 2;
    }
    // Указатель, при котором row(i)[j] = a(i,j) для j = 1..i
    double* row(std::size_t i) { return data.data() + row_start[i] - 1; }
    const double* row(std::size_t i) const { return data.data() + row_start[i] - 1; }
    double& lower(std::size_t i, std::size_t j) { return row(i)[j]; }  // j <= i
    double operator()(std::size_t i, std::size_t j) const {            // любые i, j
        return i >= j ? row(i)[j] : row(j)[i];
    }
};

// Полная матрица (для сравнения с методом Гаусса из лабораторной 3).
struct Matrix {
    std::size_t n = 0;
    std::vector<double> data;  // a(i,j) = data[i*(n+1) + j]
    explicit Matrix(std::size_t order) : n(order), data((order + 1) * (order + 1), 0.0) {}
    double& operator()(std::size_t i, std::size_t j) { return data[i * (n + 1) + j]; }
    double* row(std::size_t i) { return data.data() + i * (n + 1); }
    const double* row(std::size_t i) const { return data.data() + i * (n + 1); }
};

// ---------------------------------------------------------------------------
// Входные данные
// ---------------------------------------------------------------------------

// Матрица из условия. Генерируются только элементы нижнего треугольника
// a_ij, i > j (это то же, что выбрать a_ji, j < i, и положить a_ij = a_ji).
SymmetricMatrix task_matrix(std::size_t n, int k, std::mt19937& gen) {
    std::uniform_real_distribution<double> dist(-100.0, 0.0);
    SymmetricMatrix A(n);
    std::vector<double> off_sum(n + 1, 0.0);  // sum_{j != i} a_ij для каждой строки
    for (std::size_t i = 2; i <= n; ++i) {
        for (std::size_t j = 1; j < i; ++j) {
            const double v = dist(gen);
            A.lower(i, j) = v;
            off_sum[i] += v;  // a_ij входит в строку i
            off_sum[j] += v;  // и (как a_ji) в строку j
        }
    }
    A.lower(1, 1) = -off_sum[1] + std::pow(10.0, 2 - k);
    for (std::size_t i = 2; i <= n; ++i) A.lower(i, i) = -off_sum[i] + 1e-3;
    return A;
}

Vector exact_solution(std::size_t n, double m) {
    Vector x(n + 1, 0.0);
    for (std::size_t i = 1; i <= n; ++i) x[i] = m + static_cast<double>(i - 1);
    return x;
}

// y = Ax для симметричной матрицы, заданной нижним треугольником.
// Суммы накапливаются в long double, чтобы погрешность вычисления b и невязки
// не смешивалась с погрешностью метода.
Vector multiply(const SymmetricMatrix& A, const Vector& x) {
    const std::size_t n = A.n;
    std::vector<long double> y(n + 1, 0.0L);
    for (std::size_t i = 1; i <= n; ++i) {
        const double* a_i = A.row(i);
        for (std::size_t j = 1; j < i; ++j) {
            y[i] += static_cast<long double>(a_i[j]) * x[j];  // a_ij x_j
            y[j] += static_cast<long double>(a_i[j]) * x[i];  // a_ji x_i
        }
        y[i] += static_cast<long double>(a_i[i]) * x[i];
    }
    Vector r(n + 1, 0.0);
    for (std::size_t i = 1; i <= n; ++i) r[i] = static_cast<double>(y[i]);
    return r;
}

Matrix to_full(const SymmetricMatrix& S) {
    Matrix A(S.n);
    for (std::size_t i = 1; i <= S.n; ++i)
        for (std::size_t j = 1; j <= S.n; ++j) A(i, j) = S(i, j);
    return A;
}

// ---------------------------------------------------------------------------
// Нормы
// ---------------------------------------------------------------------------

double norm2(const Vector& v) {
    long double s = 0.0L;
    for (std::size_t i = 1; i < v.size(); ++i) s += static_cast<long double>(v[i]) * v[i];
    return static_cast<double>(std::sqrt(s));
}

double norm_inf(const Vector& v) {
    double s = 0.0;
    for (std::size_t i = 1; i < v.size(); ++i) s = std::max(s, std::fabs(v[i]));
    return s;
}

double norm_inf(const SymmetricMatrix& A) {  // max_i sum_j |a_ij|
    double s = 0.0;
    for (std::size_t i = 1; i <= A.n; ++i) {
        double row = 0.0;
        for (std::size_t j = 1; j <= A.n; ++j) row += std::fabs(A(i, j));
        s = std::max(s, row);
    }
    return s;
}

// ---------------------------------------------------------------------------
// LDL^T-разложение — алгоритм (5) лекции
//
//   k = 1, 2, ..., n-1:
//     i = k+1, ..., n:
//       t_i  = a_ik                  // сохраняем a_ik^(k-1), оно ещё понадобится
//       a_ik = a_ik / a_kk           // = l_ik, записывается на место a_ik
//       j = k+1, ..., i:
//         a_ij = a_ij - a_ik t_j     // только нижний треугольник: j <= i
//
// Вместо элементов верхнего треугольника a_kj^(k-1) используются равные им
// a_jk^(k-1) (лемма лекции); они хранятся во временном массиве t, потому что
// на шаге k ячейки a_jk перезаписываются значениями l_jk.
// После завершения: a_ik (i > k) = l_ik, a_kk = d_kk.
// ---------------------------------------------------------------------------
void ldlt_factorize(SymmetricMatrix& A) {
    const std::size_t n = A.n;
    Vector t(n + 1, 0.0);
    for (std::size_t k = 1; k + 1 <= n; ++k) {
        const double a_kk = A.row(k)[k];
        if (a_kk == 0.0) throw std::runtime_error("d_kk = 0 на шаге " + std::to_string(k));
        const double inv_akk = 1.0 / a_kk;  // деление заменено умножением на обратное: одно деление на шаг
        for (std::size_t i = k + 1; i <= n; ++i) {
            double* a_i = A.row(i);
            t[i] = a_i[k];                   // t_i = a_ik^(k-1)
            const double l_ik = a_i[k] * inv_akk;
            a_i[k] = l_ik;                   // a_ik^(k) = l_ik
            for (std::size_t j = k + 1; j <= i; ++j) {
                a_i[j] -= l_ik * t[j];       // a_ij^(k) = a_ij^(k-1) - a_ik^(k) t_j
            }
        }
    }
    if (A.row(n)[n] == 0.0) throw std::runtime_error("d_nn = 0");
}

// Решение LDL^T x = b по готовому разложению (хранится в F):
//   Ly = b    — прямая подстановка (L — нижняя треугольная с единичной диагональю),
//   Dz = y    — деление на d_ii,
//   L^T x = z — обратная подстановка.
Vector ldlt_solve(const SymmetricMatrix& F, const Vector& b) {
    const std::size_t n = F.n;
    Vector y = b;
    // Ly = b: y_i = b_i - sum_{j<i} l_ij y_j (строка i хранится подряд)
    for (std::size_t i = 2; i <= n; ++i) {
        const double* l_i = F.row(i);
        double s = y[i];
        for (std::size_t j = 1; j < i; ++j) s -= l_i[j] * y[j];
        y[i] = s;
    }
    // Dz = y
    for (std::size_t i = 1; i <= n; ++i) y[i] /= F.row(i)[i];
    // L^T x = z: x_j = z_j - sum_{i>j} l_ij x_i. Обход по строкам L (по столбцам L^T):
    // как только x_i найден, он вычитается из всех z_j, j < i.
    for (std::size_t i = n; i >= 2; --i) {
        const double* l_i = F.row(i);
        const double x_i = y[i];
        for (std::size_t j = 1; j < i; ++j) y[j] -= l_i[j] * x_i;
    }
    return y;
}

// ---------------------------------------------------------------------------
// Метод Гаусса без выбора ведущего элемента (как в лабораторной 3) — для сравнения
// ---------------------------------------------------------------------------
Vector gauss_solve(Matrix A, Vector b) {
    const std::size_t n = A.n;
    for (std::size_t k = 1; k + 1 <= n; ++k) {
        const double* a_k = A.row(k);
        const double a_kk = a_k[k];
        for (std::size_t i = k + 1; i <= n; ++i) {
            double* a_i = A.row(i);
            const double l_ik = a_i[k] / a_kk;                             // (6)
            b[i] -= l_ik * b[k];                                           // (7)
            for (std::size_t j = k + 1; j <= n; ++j) a_i[j] -= l_ik * a_k[j];  // (8)
        }
    }
    Vector x(n + 1, 0.0);
    for (std::size_t i = n; i >= 1; --i) {                                 // (9)
        const double* a_i = A.row(i);
        double s = b[i];
        for (std::size_t j = i + 1; j <= n; ++j) s -= a_i[j] * x[j];
        x[i] = s / a_i[i];
    }
    return x;
}

// ---------------------------------------------------------------------------
// Оценка результата
// ---------------------------------------------------------------------------

struct Quality {
    double residual_2, residual_inf, error_2, error_inf;
};

Quality quality(const SymmetricMatrix& A, const Vector& b, const Vector& x_exact, const Vector& x) {
    const Vector Ax = multiply(A, x);
    Vector r(A.n + 1, 0.0), e(A.n + 1, 0.0);
    for (std::size_t i = 1; i <= A.n; ++i) {
        r[i] = b[i] - Ax[i];
        e[i] = x_exact[i] - x[i];
    }
    return {norm2(r), norm_inf(r), norm2(e) / norm2(x_exact), norm_inf(e) / norm_inf(x_exact)};
}

template <class F>
double median_time(F&& f, int reps) {
    std::vector<double> t;
    for (int r = 0; r < reps; ++r) {
        const auto start = std::chrono::steady_clock::now();
        f();
        t.push_back(std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
    }
    std::sort(t.begin(), t.end());
    return t[t.size() / 2];
}

// ||A^{-1}||_inf: столбцы A^{-1} находятся решением A x = e_j по готовому
// LDL^T-разложению. A^{-1} симметрична, поэтому сумма модулей строки i равна
// сумме модулей столбца i — её и накапливаем.
double inverse_norm_inf(const SymmetricMatrix& F) {
    const std::size_t n = F.n;
    double best = 0.0;
    Vector e(n + 1, 0.0);
    for (std::size_t j = 1; j <= n; ++j) {
        std::fill(e.begin(), e.end(), 0.0);
        e[j] = 1.0;
        const Vector col = ldlt_solve(F, e);
        double s = 0.0;
        for (std::size_t i = 1; i <= n; ++i) s += std::fabs(col[i]);
        best = std::max(best, s);
    }
    return best;
}

void print_solution(const char* title, const Vector& x, const Vector& x_exact, const Quality& q, double time) {
    std::printf("%s\n", title);
    std::printf("  Первые 5 координат x*:\n");
    for (std::size_t i = 1; i <= 5 && i < x.size(); ++i)
        std::printf("    x*[%zu] = %.15f   (точное %g, отклонение %.3e)\n", i, x[i], x_exact[i], x[i] - x_exact[i]);
    std::printf("  ||b - Ax*||_2   = %.6e\n", q.residual_2);
    std::printf("  ||b - Ax*||_inf = %.6e\n", q.residual_inf);
    std::printf("  ||x - x*||_2   / ||x||_2   = %.6e\n", q.error_2);
    std::printf("  ||x - x*||_inf / ||x||_inf = %.6e\n", q.error_inf);
    std::printf("  Время = %.3f с\n\n", time);
    std::fflush(stdout);
}

// ---------------------------------------------------------------------------
// Эксперименты
// ---------------------------------------------------------------------------

void main_experiment(std::size_t n, double m, int k, unsigned seed) {
    std::mt19937 gen(seed);
    const SymmetricMatrix A = task_matrix(n, k, gen);
    const Vector x = exact_solution(n, m);
    const Vector b = multiply(A, x);

    std::printf("=== Основной расчёт: n = %zu, m = %g, k = %d, зерно %u ===\n\n", n, m, k, seed);
    std::printf("Память: нижний треугольник %.1f МБ, полная матрица %.1f МБ\n\n",
                A.data.size() * 8.0 / 1048576.0, (n + 1.0) * (n + 1.0) * 8.0 / 1048576.0);

    // LDL^T: разложение и решение (время — медиана трёх запусков)
    SymmetricMatrix F(n);
    Vector x_ldlt;
    // Время разложения и решения треугольных систем замеряется отдельно (медианы трёх запусков);
    // копирование A в F в замер не входит.
    std::vector<double> tf, ts;
    for (int rep = 0; rep < 3; ++rep) {
        F = A;
        const auto s0 = std::chrono::steady_clock::now();
        ldlt_factorize(F);
        const auto s1 = std::chrono::steady_clock::now();
        x_ldlt = ldlt_solve(F, b);
        const auto s2 = std::chrono::steady_clock::now();
        tf.push_back(std::chrono::duration<double>(s1 - s0).count());
        ts.push_back(std::chrono::duration<double>(s2 - s1).count());
    }
    std::sort(tf.begin(), tf.end());
    std::sort(ts.begin(), ts.end());
    const double t_factor = tf[1], t_solve = ts[1];
    const double t_ldlt = t_factor + t_solve;
    const Quality q_ldlt = quality(A, b, x, x_ldlt);
    print_solution("Решение на основе LDL^T-разложения", x_ldlt, x, q_ldlt, t_ldlt);
    std::printf("  из них: разложение %.3f с, решение треугольных систем %.4f с (медианы)\n", t_factor, t_solve);

    // Диагональ D: все d_ii > 0 => A положительно определена (замечание 2 лекции)
    double d_min = INFINITY, d_max = 0.0;
    std::size_t d_min_i = 0;
    for (std::size_t i = 1; i <= n; ++i) {
        const double d = F.row(i)[i];
        if (d < d_min) { d_min = d; d_min_i = i; }
        d_max = std::max(d_max, d);
    }
    std::printf("  d_ii: min = %.6e (i = %zu), max = %.6e — все d_ii > 0, A положительно определена\n\n",
                d_min, d_min_i, d_max);

    // Метод Гаусса (лаб. 3) на той же матрице, хранимой полностью
    const Matrix Afull = to_full(A);
    Vector x_gauss;
    const double t_gauss = median_time([&] { x_gauss = gauss_solve(Afull, b); }, 3);
    const Quality q_gauss = quality(A, b, x, x_gauss);
    print_solution("Метод Гаусса без выбора ведущего элемента (лаб. 3), та же матрица", x_gauss, x, q_gauss, t_gauss);
    std::printf("Отношение времени: Гаусс / LDL^T = %.2f\n\n", t_gauss / t_ldlt);

    // Число обусловленности
    const double normA = norm_inf(A);
    const double cond = normA * inverse_norm_inf(F);
    std::printf("Обусловленность: ||A||_inf = %.6e, cond_inf(A) = %.6e\n", normA, cond);
    std::printf("  Оценка cond(A)·||r||_inf/||b||_inf = %.3e, фактическая погрешность %.3e\n\n",
                cond * q_ldlt.residual_inf / norm_inf(b), q_ldlt.error_inf);

    // Структура ошибки. Суммы строк A равны 10^(2-k) (первая) и 10^(-3) (остальные),
    // поэтому A e ≈ 0 для e = (1, ..., 1): вектор e почти собственный с малым собственным
    // значением lambda ≈ e^T A e / e^T e. Ошибка x* - x = A^{-1}(Ax* - b) усиливается
    // именно вдоль этого направления, и все её компоненты должны быть почти равны.
    long double sum_rows = 0.0L;
    for (std::size_t i = 1; i <= n; ++i)
        for (std::size_t j = 1; j <= n; ++j) sum_rows += A(i, j);
    const double lambda_e = static_cast<double>(sum_rows / static_cast<long double>(n));
    double dev_mean = 0.0;
    for (std::size_t i = 1; i <= n; ++i) dev_mean += x_ldlt[i] - x[i];
    dev_mean /= static_cast<double>(n);
    double dev_spread = 0.0;
    for (std::size_t i = 1; i <= n; ++i) dev_spread = std::max(dev_spread, std::fabs(x_ldlt[i] - x[i] - dev_mean));
    std::printf("Структура ошибки: e^T A e / e^T e = %.6e (оценка наименьшего собственного значения)\n", lambda_e);
    std::printf("  x*_i - x_i: среднее %.6e, max отклонение от среднего %.3e\n\n", dev_mean, dev_spread);

    std::ofstream out("results/main.csv");
    out << "method,x1,x2,x3,x4,x5,residual_2,residual_inf,error_2,error_inf,time_s\n";
    auto line = [&](const char* name, const Vector& v, const Quality& q, double t) {
        char buf[512];
        std::snprintf(buf, sizeof buf, "%s,%.15f,%.15f,%.15f,%.15f,%.15f,%.6e,%.6e,%.6e,%.6e,%.4f\n", name,
                      v[1], v[2], v[3], v[4], v[5], q.residual_2, q.residual_inf, q.error_2, q.error_inf, t);
        out << buf;
    };
    line("ldlt", x_ldlt, q_ldlt, t_ldlt);
    line("gauss", x_gauss, q_gauss, t_gauss);
    std::ofstream info("results/matrix-info.csv");
    info << "n,m,k,norm_A_inf,cond_inf,d_min,d_min_index,d_max,t_factor_s,t_solve_s,lambda_e,dev_mean,dev_spread\n";
    char buf[320];
    std::snprintf(buf, sizeof buf, "%zu,%g,%d,%.6e,%.6e,%.6e,%zu,%.6e,%.4f,%.5f,%.6e,%.6e,%.3e\n", n, m, k, normA,
                  cond, d_min, d_min_i, d_max, t_factor, t_solve, lambda_e, dev_mean, dev_spread);
    info << buf;
}

// Время LDL^T и метода Гаусса в зависимости от n.
void size_experiment(double m, int k, unsigned seed) {
    std::printf("=== Время в зависимости от n ===\n\n");
    std::ofstream out("results/time-vs-n.csv");
    out << "n,t_ldlt_s,t_gauss_s,ratio,error2_ldlt,error2_gauss\n";
    for (std::size_t n : {250, 500, 750, 1000, 1250, 1500, 1750, 2000}) {
        std::mt19937 gen(seed + static_cast<unsigned>(n));
        const SymmetricMatrix A = task_matrix(n, k, gen);
        const Vector x = exact_solution(n, m);
        const Vector b = multiply(A, x);
        const Matrix Afull = to_full(A);
        Vector x1, x2;
        const int reps = n <= 1000 ? 5 : 3;
        const double t1 = median_time([&] { SymmetricMatrix F = A; ldlt_factorize(F); x1 = ldlt_solve(F, b); }, reps);
        const double t2 = median_time([&] { x2 = gauss_solve(Afull, b); }, reps);
        const double e1 = quality(A, b, x, x1).error_2, e2 = quality(A, b, x, x2).error_2;
        char buf[200];
        std::snprintf(buf, sizeof buf, "%zu,%.5f,%.5f,%.3f,%.3e,%.3e\n", n, t1, t2, t2 / t1, e1, e2);
        out << buf;
        std::printf("  n = %4zu  LDL^T %8.4f с   Гаусс %8.4f с   отношение %.2f   погрешность %.2e / %.2e\n",
                    n, t1, t2, t2 / t1, e1, e2);
        std::fflush(stdout);
    }
    std::printf("\n");
}

// Самопроверка: пример 3×3, посчитанный вручную, и малые случайные системы.
void self_test() {
    // A = [[4,2,2],[2,5,3],[2,3,6]] = L D L^T, L = [[1,0,0],[0.5,1,0],[0.5,0.5,1]], D = diag(4,4,4)
    SymmetricMatrix A(3);
    A.lower(1, 1) = 4;
    A.lower(2, 1) = 2; A.lower(2, 2) = 5;
    A.lower(3, 1) = 2; A.lower(3, 2) = 3; A.lower(3, 3) = 6;
    const Vector x{0, 1, 2, 3};
    const Vector b = multiply(A, x);  // (14, 21, 26)
    SymmetricMatrix F = A;
    ldlt_factorize(F);
    bool ok = F.lower(1, 1) == 4 && F.lower(2, 2) == 4 && F.lower(3, 3) == 4 &&
              F.lower(2, 1) == 0.5 && F.lower(3, 1) == 0.5 && F.lower(3, 2) == 0.5;
    const Vector y = ldlt_solve(F, b);
    ok = ok && b[1] == 14 && b[2] == 21 && b[3] == 26;
    for (int i = 1; i <= 3; ++i) ok = ok && std::fabs(y[i] - x[i]) < 1e-14;

    // Матрицы из условия малых порядков: LDL^T и Гаусс дают одно и то же решение
    std::mt19937 gen(7);
    for (std::size_t n : {1, 2, 3, 10, 50}) {
        const SymmetricMatrix S = task_matrix(n, 3, gen);
        const Vector xe = exact_solution(n, 5);
        const Vector f = multiply(S, xe);
        SymmetricMatrix G = S;
        ldlt_factorize(G);
        const Vector z1 = ldlt_solve(G, f);
        const Vector z2 = gauss_solve(to_full(S), f);
        for (std::size_t i = 1; i <= n; ++i) ok = ok && std::fabs(z1[i] - z2[i]) < 1e-8 * std::fabs(xe[i]);
        // Проверка симметрии и диагонального преобладания
        for (std::size_t i = 1; i <= n; ++i) {
            double off = 0.0;
            for (std::size_t j = 1; j <= n; ++j) if (j != i) off += std::fabs(S(i, j));
            ok = ok && S(i, i) > off;
        }
    }
    if (!ok) { std::fprintf(stderr, "Самопроверка не пройдена\n"); std::exit(1); }
    std::printf("Самопроверка пройдена\n\n");
}

int main(int argc, char** argv) {
    std::size_t n = 2000;  // порядок системы
    double m = 5;          // номер в списке студенческой группы
    int k = 3;             // номер студенческой группы
    unsigned seed = 2026;
    bool quick = false;

    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--quick")) quick = true;
        else if (!std::strcmp(argv[i], "--n") && i + 1 < argc) n = std::strtoul(argv[++i], nullptr, 10);
        else if (!std::strcmp(argv[i], "--m") && i + 1 < argc) m = std::atof(argv[++i]);
        else if (!std::strcmp(argv[i], "--k") && i + 1 < argc) k = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--seed") && i + 1 < argc) seed = std::strtoul(argv[++i], nullptr, 10);
        else {
            std::fprintf(stderr, "Использование: %s [--quick] [--n N] [--m M] [--k K] [--seed S]\n", argv[0]);
            return 2;
        }
    }

    std::filesystem::create_directories("results");
    self_test();
    main_experiment(n, m, k, seed);
    if (!quick) size_experiment(m, k, seed);
    std::printf("Готово. Результаты сохранены в results/\n");
    return 0;
}
