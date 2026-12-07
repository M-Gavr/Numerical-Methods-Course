// Лабораторная работа 7. Решение СЛАУ методом сопряжённых градиентов.
//
// Задание 1: решение системы Ax = f методом сопряжённых градиентов (CG) и сравнение
// с решением на основе LDL^T-разложения (лабораторная 4) при примерно одинаковой
// вычислительной погрешности.
// Задание 2: OpenMP-реализация метода сопряжённых градиентов.
//
// Матрица — как в лабораторной 4 (симметричная, положительно определённая):
//   a_ij, i < j — случайные числа из [-100, 0];  a_ij = a_ji при i > j;
//   a_ii = -sum_{j != i} a_ij + 10^(-3),  2 <= i <= n;   a_11 = -sum_{j >= 2} a_1j + 10^(2-k).
// Точное решение x = (m, m+1, ..., n+m-1), правая часть f = Ax. Тип double.
//
// CG: x^0 = 0; выход, если ||r_{l+1}||_2 < eps, либо если l > l_max (l_max = 2000).
// eps = ||f - Ax*||_2, где x* — решение, ещё раз вычисленное на основе LDL^T-разложения.
//
// Сборка:  g++ -std=c++17 -O3 -march=native -fopenmp -o build/lab7 lab-07-conjugate-gradient.cpp
// Запуск:  OMP_PLACES=cores OMP_PROC_BIND=spread ./build/lab7   — всё (около минуты)
//          ./build/lab7 --quick              — без замеров для разного числа потоков
//          ./build/lab7 --n N --m M --k K    — другие параметры
//
// Индексация — с единицы, как в формулах; элементы с индексом 0 избыточны.

#include <omp.h>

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

using Vector = std::vector<double>;  // x[1..n], x[0] избыточен

// ---------------------------------------------------------------------------
// Матрицы
// ---------------------------------------------------------------------------

// Нижний треугольник симметричной матрицы (упакованное хранение по строкам, как в
// лабораторной 4): a(i,j), j <= i, лежит по индексу i(i-1)/2 + j - 1. Используется для LDL^T.
struct SymmetricMatrix {
    std::size_t n = 0;
    std::vector<double> data;
    std::vector<std::size_t> row_start;
    explicit SymmetricMatrix(std::size_t order) : n(order), data(order * (order + 1) / 2), row_start(order + 1) {
        for (std::size_t i = 1; i <= n; ++i) row_start[i] = (i - 1) * i / 2;
    }
    double* row(std::size_t i) { return data.data() + row_start[i] - 1; }
    const double* row(std::size_t i) const { return data.data() + row_start[i] - 1; }
    double operator()(std::size_t i, std::size_t j) const { return i >= j ? row(i)[j] : row(j)[i]; }
};

// Полная матрица — для CG: умножение матрицы на вектор идёт по строкам подряд и
// легко распараллеливается по строкам (dopar i), как во «Вспомогательных материалах».
struct DenseMatrix {
    std::size_t n = 0;
    std::vector<double> data;  // a(i,j) = data[i*(n+1) + j]
    explicit DenseMatrix(std::size_t order) : n(order), data((order + 1) * (order + 1), 0.0) {}
    double* row(std::size_t i) { return data.data() + i * (n + 1); }
    const double* row(std::size_t i) const { return data.data() + i * (n + 1); }
};

// Матрица из условия (та же, что в лабораторной 4).
SymmetricMatrix task_matrix(std::size_t n, int k, unsigned seed) {
    std::mt19937 gen(seed);
    std::uniform_real_distribution<double> dist(-100.0, 0.0);
    SymmetricMatrix A(n);
    std::vector<double> off_sum(n + 1, 0.0);
    for (std::size_t i = 2; i <= n; ++i) {
        for (std::size_t j = 1; j < i; ++j) {
            const double v = dist(gen);
            A.row(i)[j] = v;
            off_sum[i] += v;
            off_sum[j] += v;
        }
    }
    A.row(1)[1] = -off_sum[1] + std::pow(10.0, 2 - k);
    for (std::size_t i = 2; i <= n; ++i) A.row(i)[i] = -off_sum[i] + 1e-3;
    return A;
}

DenseMatrix to_dense(const SymmetricMatrix& S) {
    DenseMatrix A(S.n);
    for (std::size_t i = 1; i <= S.n; ++i)
        for (std::size_t j = 1; j <= S.n; ++j) A.row(i)[j] = S(i, j);
    return A;
}

Vector exact_solution(std::size_t n, double m) {
    Vector x(n + 1, 0.0);
    for (std::size_t i = 1; i <= n; ++i) x[i] = m + static_cast<double>(i - 1);
    return x;
}

// Ax с накоплением в long double: так вычисляются правая часть f и «истинные»
// невязки f - Ax*, чтобы ошибки самого умножения не влияли на сравнение методов.
Vector multiply_exact(const DenseMatrix& A, const Vector& x) {
    Vector y(A.n + 1, 0.0);
    for (std::size_t i = 1; i <= A.n; ++i) {
        const double* a = A.row(i);
        long double s = 0.0L;
        for (std::size_t j = 1; j <= A.n; ++j) s += static_cast<long double>(a[j]) * x[j];
        y[i] = static_cast<double>(s);
    }
    return y;
}

double residual_norm2(const DenseMatrix& A, const Vector& f, const Vector& x) {  // ||f - Ax||_2
    const Vector Ax = multiply_exact(A, x);
    long double s = 0.0L;
    for (std::size_t i = 1; i <= A.n; ++i) {
        const long double r = static_cast<long double>(f[i]) - Ax[i];
        s += r * r;
    }
    return static_cast<double>(std::sqrt(s));
}

double rel_error2(const Vector& x, const Vector& xs) {  // ||x - x*||_2 / ||x||_2
    long double e = 0, s = 0;
    for (std::size_t i = 1; i < x.size(); ++i) {
        e += static_cast<long double>(x[i] - xs[i]) * (x[i] - xs[i]);
        s += static_cast<long double>(x[i]) * x[i];
    }
    return static_cast<double>(std::sqrt(e / s));
}

// ---------------------------------------------------------------------------
// LDL^T-разложение (алгоритм (5), лабораторная 4) и решение по нему
// ---------------------------------------------------------------------------
void ldlt_factorize(SymmetricMatrix& A) {
    const std::size_t n = A.n;
    Vector t(n + 1, 0.0);
    for (std::size_t k = 1; k + 1 <= n; ++k) {
        const double inv = 1.0 / A.row(k)[k];
        for (std::size_t i = k + 1; i <= n; ++i) {
            double* a_i = A.row(i);
            t[i] = a_i[k];                                          // t_i = a_ik
            const double l = a_i[k] * inv;
            a_i[k] = l;                                             // a_ik = l_ik
            for (std::size_t j = k + 1; j <= i; ++j) a_i[j] -= l * t[j];  // a_ij -= a_ik t_j
        }
    }
}

Vector ldlt_solve(const SymmetricMatrix& F, const Vector& b) {
    const std::size_t n = F.n;
    Vector y = b;
    for (std::size_t i = 2; i <= n; ++i) {                  // Ly = b
        const double* l = F.row(i);
        double s = y[i];
        for (std::size_t j = 1; j < i; ++j) s -= l[j] * y[j];
        y[i] = s;
    }
    for (std::size_t i = 1; i <= n; ++i) y[i] /= F.row(i)[i];  // Dz = y
    for (std::size_t i = n; i >= 2; --i) {                  // L^T x = z
        const double* l = F.row(i);
        for (std::size_t j = 1; j < i; ++j) y[j] -= l[j] * y[i];
    }
    return y;
}

// ---------------------------------------------------------------------------
// Метод сопряжённых градиентов (алгоритм CG лекции «Методы крыловского типа»)
//
//   x^0 = 0,  r_0 = f - A x^0,  p_0 = r_0
//   l = 0, 1, 2, ...:
//     alpha_l   = (r_l, r_l) / (A p_l, p_l)
//     x^{l+1}   = x^l + alpha_l p_l
//     r_{l+1}   = r_l - alpha_l A p_l
//     если ||r_{l+1}||_2 < eps — выход
//     beta_l    = (r_{l+1}, r_{l+1}) / (r_l, r_l)
//     p_{l+1}   = r_{l+1} + beta_l p_l
//
// Массивы — как в псевдокоде «Вспомогательных материалов»: x, f, r, p и Ap = A p_l.
// ---------------------------------------------------------------------------

struct CGResult {
    Vector x;
    int iterations = 0;            // номер итерации, на которой достигнута точность
    bool converged = false;        // false — выход по l > l_max
    double residual_recursive = 0; // ||r_{l+1}||_2 — невязка, вычисленная рекуррентно
    std::vector<double> history;   // ||r_l||_2 на каждой итерации (l = 0, 1, ...)
};

// Последовательная версия (задание 1).
CGResult cg_sequential(const DenseMatrix& A, const Vector& f, double eps, int l_max, bool keep_history) {
    const std::size_t n = A.n;
    CGResult res;
    Vector x(n + 1, 0.0), r = f, p = f, Ap(n + 1, 0.0);  // x^0 = 0 => r_0 = f, p_0 = r_0
    double rr = 0.0;                                      // (r_l, r_l)
    for (std::size_t i = 1; i <= n; ++i) rr += r[i] * r[i];
    if (keep_history) res.history.push_back(std::sqrt(rr));

    for (int l = 0; l <= l_max; ++l) {
        double pAp = 0.0;                                 // (A p_l, p_l)
        for (std::size_t i = 1; i <= n; ++i) {            // Ap = A p_l
            const double* a = A.row(i);
            double s = 0.0;
            for (std::size_t j = 1; j <= n; ++j) s += a[j] * p[j];
            Ap[i] = s;
            pAp += s * p[i];
        }
        const double alpha = rr / pAp;
        double rr_new = 0.0;
        for (std::size_t i = 1; i <= n; ++i) {
            x[i] += alpha * p[i];                         // x^{l+1} = x^l + alpha p_l
            r[i] -= alpha * Ap[i];                        // r_{l+1} = r_l - alpha A p_l
            rr_new += r[i] * r[i];
        }
        const double norm_r = std::sqrt(rr_new);
        if (keep_history) res.history.push_back(norm_r);
        res.iterations = l + 1;
        res.residual_recursive = norm_r;
        if (norm_r < eps) { res.converged = true; break; }
        const double beta = rr_new / rr;
        for (std::size_t i = 1; i <= n; ++i) p[i] = r[i] + beta * p[i];  // p_{l+1} = r_{l+1} + beta p_l
        rr = rr_new;
    }
    res.x = std::move(x);
    return res;
}

// OpenMP-версия (задание 2).
//
// Как рекомендуют «Вспомогательные материалы»:
//  * параллельная область #pragma omp parallel открывается один раз, за пределами
//    итерационного цикла по l, — пул потоков создаётся один раз;
//  * внутри итераций циклы по i распределяются между потоками директивой #pragma omp for:
//    умножение матрицы на вектор (dopar i), сложение вектора с вектором, умноженным на константу;
//  * скалярные произведения — «параллельно-последовательные»: n элементов делятся на Q
//    отрезков по n/Q элементов, частичные суммы по отрезкам считаются параллельно,
//    затем суммируются последовательно (одним потоком, #pragma omp single).
// Порядок сложения в таком скалярном произведении не зависит от числа потоков, поэтому
// результат (и число итераций) одинаков при любом p — это проверяется программой.
CGResult cg_openmp(const DenseMatrix& A, const Vector& f, double eps, int l_max, int p_threads, int Q) {
    const std::size_t n = A.n;
    const std::size_t chunk = n / static_cast<std::size_t>(Q);  // n должно делиться на Q
    CGResult res;
    Vector x(n + 1, 0.0), r = f, p = f, Ap(n + 1, 0.0);
    std::vector<double> part(Q);    // частичные скалярные произведения
    double rr = 0.0, rr_new = 0.0, pAp = 0.0, alpha = 0.0, beta = 0.0;
    bool stop = false;
    int iterations = 0;

#pragma omp parallel num_threads(p_threads)
    {
        // (r_0, r_0)
#pragma omp for schedule(static)
        for (int q = 0; q < Q; ++q) {
            double s = 0.0;
            for (std::size_t i = 1 + q * chunk; i <= (q + 1) * chunk; ++i) s += r[i] * r[i];
            part[q] = s;
        }
#pragma omp single
        {
            rr = 0.0;
            for (int q = 0; q < Q; ++q) rr += part[q];
        }

        for (int l = 0; l <= l_max; ++l) {
            // Ap = A p_l — итерации по строкам распределяются между потоками
#pragma omp for schedule(static)
            for (std::size_t i = 1; i <= n; ++i) {
                const double* a = A.row(i);
                double s = 0.0;
                for (std::size_t j = 1; j <= n; ++j) s += a[j] * p[j];
                Ap[i] = s;
            }
            // (A p_l, p_l)
#pragma omp for schedule(static)
            for (int q = 0; q < Q; ++q) {
                double s = 0.0;
                for (std::size_t i = 1 + q * chunk; i <= (q + 1) * chunk; ++i) s += Ap[i] * p[i];
                part[q] = s;
            }
#pragma omp single
            {
                pAp = 0.0;
                for (int q = 0; q < Q; ++q) pAp += part[q];
                alpha = rr / pAp;
            }
            // x^{l+1} = x^l + alpha p_l,  r_{l+1} = r_l - alpha A p_l
#pragma omp for schedule(static)
            for (std::size_t i = 1; i <= n; ++i) {
                x[i] += alpha * p[i];
                r[i] -= alpha * Ap[i];
            }
            // (r_{l+1}, r_{l+1})
#pragma omp for schedule(static)
            for (int q = 0; q < Q; ++q) {
                double s = 0.0;
                for (std::size_t i = 1 + q * chunk; i <= (q + 1) * chunk; ++i) s += r[i] * r[i];
                part[q] = s;
            }
#pragma omp single
            {
                rr_new = 0.0;
                for (int q = 0; q < Q; ++q) rr_new += part[q];
                iterations = l + 1;
                stop = std::sqrt(rr_new) < eps;
                beta = rr_new / rr;
            }
            // implicit barrier после single: все потоки видят stop и beta
            if (stop) break;
#pragma omp for schedule(static)
            for (std::size_t i = 1; i <= n; ++i) p[i] = r[i] + beta * p[i];
#pragma omp single
            rr = rr_new;
        }
    }
    res.iterations = iterations;
    res.converged = stop;
    res.residual_recursive = std::sqrt(rr_new);
    res.x = std::move(x);
    return res;
}

// Вариант CG с подсчётом истинной невязки ||f - Ax^l||_2 и ошибки на каждой итерации
// (для анализа сходимости; в замеры времени не входит).
void cg_history(const DenseMatrix& A, const Vector& f, const Vector& x_exact, int l_max, const char* path) {
    const std::size_t n = A.n;
    Vector x(n + 1, 0.0), r = f, p = f, Ap(n + 1, 0.0);
    double rr = 0.0;
    for (std::size_t i = 1; i <= n; ++i) rr += r[i] * r[i];
    std::ofstream out(path);
    out << "l,residual_recursive,residual_true,rel_error\n";
    auto log = [&](int l, double rec) {
        char buf[160];
        std::snprintf(buf, sizeof buf, "%d,%.6e,%.6e,%.6e\n", l, rec, residual_norm2(A, f, x), rel_error2(x_exact, x));
        out << buf;
    };
    log(0, std::sqrt(rr));
    for (int l = 0; l < l_max; ++l) {
        double pAp = 0.0;
        for (std::size_t i = 1; i <= n; ++i) {
            const double* a = A.row(i);
            double s = 0.0;
            for (std::size_t j = 1; j <= n; ++j) s += a[j] * p[j];
            Ap[i] = s;
            pAp += s * p[i];
        }
        const double alpha = rr / pAp;
        double rr_new = 0.0;
        for (std::size_t i = 1; i <= n; ++i) {
            x[i] += alpha * p[i];
            r[i] -= alpha * Ap[i];
            rr_new += r[i] * r[i];
        }
        log(l + 1, std::sqrt(rr_new));
        if (std::sqrt(rr_new) < 1e-10) break;  // далее — только шум округления
        const double beta = rr_new / rr;
        for (std::size_t i = 1; i <= n; ++i) p[i] = r[i] + beta * p[i];
        rr = rr_new;
    }
}

// ---------------------------------------------------------------------------
// Вспомогательное
// ---------------------------------------------------------------------------

template <class F>
double median_time(F&& f, int reps) {
    std::vector<double> t;
    for (int i = 0; i < reps; ++i) {
        const double s = omp_get_wtime();
        f();
        t.push_back(omp_get_wtime() - s);
    }
    std::sort(t.begin(), t.end());
    return t[t.size() / 2];
}

void print_solution(const char* title, const Vector& x, const Vector& x_exact) {
    std::printf("%s\n  Первые 5 координат x*:\n", title);
    for (std::size_t i = 1; i <= 5; ++i)
        std::printf("    x*[%zu] = %.15f   (точное %g, отклонение %.3e)\n", i, x[i], x_exact[i], x[i] - x_exact[i]);
}

// Наибольшее и наименьшее собственные значения A: степенной метод для lambda_max и
// обратные итерации (через готовое LDL^T-разложение) для lambda_min. Нужны, чтобы
// объяснить скорость сходимости CG.
void extreme_eigenvalues(const DenseMatrix& A, const SymmetricMatrix& F, double& lmax, double& lmin) {
    const std::size_t n = A.n;
    Vector v(n + 1, 1.0), w(n + 1);
    v[0] = 0;
    auto normalize = [&](Vector& u) {
        double s = 0;
        for (std::size_t i = 1; i <= n; ++i) s += u[i] * u[i];
        s = std::sqrt(s);
        for (std::size_t i = 1; i <= n; ++i) u[i] /= s;
    };
    for (std::size_t i = 1; i <= n; ++i) v[i] = (i % 2) ? 1.0 : -1.0;  // начальный вектор, не близкий к e
    normalize(v);
    for (int it = 0; it < 300; ++it) {
        for (std::size_t i = 1; i <= n; ++i) {
            const double* a = A.row(i);
            double s = 0;
            for (std::size_t j = 1; j <= n; ++j) s += a[j] * v[j];
            w[i] = s;
        }
        double rq = 0;
        for (std::size_t i = 1; i <= n; ++i) rq += w[i] * v[i];
        lmax = rq;
        v = w;
        normalize(v);
    }
    for (std::size_t i = 1; i <= n; ++i) v[i] = 1.0;
    normalize(v);
    for (int it = 0; it < 50; ++it) {
        w = ldlt_solve(F, v);
        double rq = 0;
        for (std::size_t i = 1; i <= n; ++i) rq += w[i] * v[i];
        lmin = 1.0 / rq;
        v = w;
        normalize(v);
    }
}

// ---------------------------------------------------------------------------
// Самопроверка
// ---------------------------------------------------------------------------
void self_test() {
    // CG на системе 3×3 с решением (1, 2, 3) сходится не более чем за 3 итерации
    SymmetricMatrix S(3);
    S.row(1)[1] = 4;
    S.row(2)[1] = 1; S.row(2)[2] = 3;
    S.row(3)[1] = 0; S.row(3)[2] = 1; S.row(3)[3] = 2;
    const DenseMatrix A = to_dense(S);
    const Vector x = exact_solution(3, 1);
    const Vector f = multiply_exact(A, x);  // (6, 10, 8)
    bool ok = f[1] == 6 && f[2] == 10 && f[3] == 8;
    const CGResult r = cg_sequential(A, f, 1e-12, 100, false);
    ok = ok && r.converged && r.iterations <= 3 && rel_error2(x, r.x) < 1e-13;
    for (int p : {1, 2, 3}) ok = ok && rel_error2(x, cg_openmp(A, f, 1e-12, 100, p, 3).x) < 1e-13;
    SymmetricMatrix F = S;
    ldlt_factorize(F);
    ok = ok && rel_error2(x, ldlt_solve(F, f)) < 1e-14;
    // Выход по l_max
    ok = ok && !cg_sequential(A, f, 0.0, 1, false).converged;
    if (!ok) { std::fprintf(stderr, "Самопроверка не пройдена\n"); std::exit(1); }
    std::printf("Самопроверка пройдена\n\n");
}

// ---------------------------------------------------------------------------
// main
// ---------------------------------------------------------------------------
int main(int argc, char** argv) {
    std::size_t n = 2000;  // порядок системы
    double m = 5;          // номер в списке студенческой группы
    int k = 3;             // номер студенческой группы
    unsigned seed = 2026;  // то же зерно, что в лабораторной 4: матрица та же
    const int l_max = 2000;
    const int Q = 40;      // число частичных скалярных произведений (n делится на Q)
    bool quick = false;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--quick")) quick = true;
        else if (!std::strcmp(argv[i], "--n") && i + 1 < argc) n = std::strtoul(argv[++i], nullptr, 10);
        else if (!std::strcmp(argv[i], "--m") && i + 1 < argc) m = std::atof(argv[++i]);
        else if (!std::strcmp(argv[i], "--k") && i + 1 < argc) k = std::atoi(argv[++i]);
        else {
            std::fprintf(stderr, "Использование: %s [--quick] [--n N] [--m M] [--k K]\n", argv[0]);
            return 2;
        }
    }
    if (n % Q != 0) { std::fprintf(stderr, "n должно делиться на Q = %d\n", Q); return 2; }

    std::filesystem::create_directories("results");
    self_test();

    const SymmetricMatrix S = task_matrix(n, k, seed);
    const DenseMatrix A = to_dense(S);
    const Vector x = exact_solution(n, m);
    const Vector f = multiply_exact(A, x);
    std::printf("=== n = %zu, m = %g, k = %d, l_max = %d, тип double ===\n\n", n, m, k, l_max);

    // ---- LDL^T (лабораторная 4): ещё раз вычисляем x* и eps = ||f - Ax*||_2
    SymmetricMatrix F(n);
    Vector x_ldlt;
    const double t_ldlt = median_time([&] { F = S; ldlt_factorize(F); x_ldlt = ldlt_solve(F, f); }, 3);
    const double eps = residual_norm2(A, f, x_ldlt);
    print_solution("Решение на основе LDL^T-разложения (лаб. 4)", x_ldlt, x);
    std::printf("  ||f - Ax*||_2 = %.6e  =>  eps = %.6e\n", eps, eps);
    std::printf("  ||x - x*||_2 / ||x||_2 = %.6e\n", rel_error2(x, x_ldlt));
    std::printf("  Время = %.3f с\n\n", t_ldlt);

    // ---- CG, последовательная версия (задание 1)
    CGResult cg;
    const double t_cg = median_time([&] { cg = cg_sequential(A, f, eps, l_max, false); }, 5);
    const double res_cg = residual_norm2(A, f, cg.x);
    print_solution("Метод сопряжённых градиентов (последовательный)", cg.x, x);
    if (cg.converged)
        std::printf("  Требуемая точность достигнута на итерации l = %d\n", cg.iterations);
    else
        std::printf("  ВНИМАНИЕ: выход из итерационного процесса из-за превышения l_max = %d итераций\n", l_max);
    std::printf("  ||f - Ax*||_2 = %.6e,   ||r_{l+1}||_2 = %.6e\n", res_cg, cg.residual_recursive);
    std::printf("  ||x - x*||_2 / ||x||_2 = %.6e\n", rel_error2(x, cg.x));
    std::printf("  Время = %.4f с  (%.3f мс на итерацию)\n", t_cg, t_cg / cg.iterations * 1e3);
    std::printf("Отношение времени: LDL^T / CG = %.1f\n\n", t_ldlt / t_cg);

    // ---- CG, OpenMP (задание 2), все логические процессоры
    const int p_max = omp_get_num_procs();
    CGResult cgp;
    const double t_cgp = median_time([&] { cgp = cg_openmp(A, f, eps, l_max, p_max, Q); }, 5);
    print_solution("Метод сопряжённых градиентов (OpenMP)", cgp.x, x);
    std::printf("  Потоков p = %d, частичных скалярных произведений Q = %d\n", p_max, Q);
    if (cgp.converged)
        std::printf("  Требуемая точность достигнута на итерации l = %d\n", cgp.iterations);
    else
        std::printf("  ВНИМАНИЕ: выход из итерационного процесса из-за превышения l_max = %d итераций\n", l_max);
    std::printf("  ||f - Ax*||_2 = %.6e,   ||r_{l+1}||_2 = %.6e\n", residual_norm2(A, f, cgp.x), cgp.residual_recursive);
    std::printf("  Время = %.4f с\n\n", t_cgp);

    // ---- Спектр: почему CG сходится быстро
    double lmax = 0, lmin = 0;
    extreme_eigenvalues(A, F, lmax, lmin);
    std::printf("Собственные значения: lambda_max = %.6e, lambda_min = %.6e, cond_2 = %.3e\n\n", lmax, lmin, lmax / lmin);

    std::ofstream out("results/main.csv");
    out << "method,p,x1,x2,x3,x4,x5,residual_true,residual_recursive,rel_error2,iterations,time_s\n";
    auto line = [&](const char* name, int p, const Vector& v, double rt, double rr, int it, double t) {
        char buf[400];
        std::snprintf(buf, sizeof buf, "%s,%d,%.15f,%.15f,%.15f,%.15f,%.15f,%.6e,%.6e,%.6e,%d,%.5f\n", name, p, v[1], v[2],
                      v[3], v[4], v[5], rt, rr, rel_error2(x, v), it, t);
        out << buf;
    };
    line("ldlt", 1, x_ldlt, eps, NAN, 0, t_ldlt);
    line("cg-sequential", 1, cg.x, res_cg, cg.residual_recursive, cg.iterations, t_cg);
    line("cg-openmp", p_max, cgp.x, residual_norm2(A, f, cgp.x), cgp.residual_recursive, cgp.iterations, t_cgp);
    std::ofstream ev("results/eigenvalues.csv");
    ev << "lambda_max,lambda_min,cond2\n" << lmax << "," << lmin << "," << lmax / lmin << "\n";

    // ---- История сходимости (истинная и рекуррентная невязки, ошибка)
    cg_history(A, f, x, l_max, "results/history.csv");

    // Матрица для спектрального анализа в plot.py (numpy): n и элементы a(i,j) в double.
    // Файл большой (32 МБ), поэтому пишется в build/, который не хранится в репозитории.
    {
        std::filesystem::create_directories("build");
        std::FILE* mf = std::fopen("build/matrix.bin", "wb");
        if (mf) {
            const unsigned long long nn = n;
            std::fwrite(&nn, sizeof nn, 1, mf);
            for (std::size_t i = 1; i <= n; ++i) std::fwrite(A.row(i) + 1, sizeof(double), n, mf);
            std::fclose(mf);
        }
    }

    if (!quick) {
        // ---- Время CG в зависимости от числа потоков
        std::printf("=== OpenMP: время в зависимости от числа потоков ===\n\n");
        std::ofstream o2("results/threads.csv");
        o2 << "p,iterations,time_s,speedup,identical_to_p1\n";
        CGResult base;
        double t1 = 0;
        for (int p = 1; p <= p_max; ++p) {
            CGResult r;
            const double t = median_time([&] { r = cg_openmp(A, f, eps, l_max, p, Q); }, 7);
            if (p == 1) { base = r; t1 = t; }
            const bool same = std::memcmp(r.x.data(), base.x.data(), r.x.size() * sizeof(double)) == 0 &&
                              r.iterations == base.iterations;
            char buf[120];
            std::snprintf(buf, sizeof buf, "%d,%d,%.5f,%.3f,%d\n", p, r.iterations, t, t1 / t, same ? 1 : 0);
            o2 << buf;
            std::printf("  p = %2d  итераций %d  время %.4f с  ускорение %.2f  результат совпадает с p = 1: %s\n", p,
                        r.iterations, t, t1 / t, same ? "да (побитово)" : "НЕТ");
            std::fflush(stdout);
        }
        std::printf("\n");
    }
    std::printf("Готово. Результаты сохранены в results/\n");
    return 0;
}
