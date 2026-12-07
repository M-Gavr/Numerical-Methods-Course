// Лабораторная работа 8. Предобусловливание.
//
// Исследуется влияние диагонального предобусловливателя (предобусловливателя Якоби,
// M = diag(A)) на скорость сходимости метода сопряжённых градиентов. Сравниваются
// алгоритм CG (лабораторная 7) и предобусловленный алгоритм PCG.
//
// Входные данные — как в лабораторной 7 (матрица лабораторной 4):
//   a_ij, i < j — случайные числа из [-100, 0];  a_ij = a_ji;
//   a_ii = -sum_{j != i} a_ij + 10^(-3),  2 <= i <= n;   a_11 = -sum_{j >= 2} a_1j + 10^(2-k).
// Точное решение x = (m, ..., n+m-1), правая часть f = Ax. Тип double. x^0 = 0.
//
// Критерии остановки (по условию):
//   CG:  ||r_{l+1}||_2 < eps, r — невязка исходной системы;
//   PCG: ||z_{l+1}||_2 < eps, z = M^{-1} r — невязка предобусловленной системы;
//   либо l > l_max = 2000.
// eps задаётся как в лабораторной 7: eps = ||f - Ax*||_2 для решения на основе LDL^T.
//
// Сборка:  g++ -std=c++17 -O3 -march=native -o build/lab8 lab-08-preconditioning.cpp
// Запуск:  ./build/lab8               — всё (около 30 секунд)
//          ./build/lab8 --quick       — без эксперимента с масштабированной матрицей
//
// Индексация — с единицы, как в формулах; элементы с индексом 0 избыточны.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

using Vector = std::vector<double>;  // x[1..n], x[0] избыточен

// ---------------------------------------------------------------------------
// Матрицы
// ---------------------------------------------------------------------------

// Нижний треугольник симметричной матрицы (как в лабораторных 4 и 7) — для LDL^T.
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

// Полная матрица — для CG и PCG (умножение матрицы на вектор по строкам).
struct DenseMatrix {
    std::size_t n = 0;
    std::vector<double> data;  // a(i,j) = data[i*(n+1) + j]
    explicit DenseMatrix(std::size_t order) : n(order), data((order + 1) * (order + 1), 0.0) {}
    double* row(std::size_t i) { return data.data() + i * (n + 1); }
    const double* row(std::size_t i) const { return data.data() + i * (n + 1); }
    double diag(std::size_t i) const { return data[i * (n + 1) + i]; }
};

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

// Ax с накоплением в long double — для правой части и «истинной» невязки.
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

double rel_error2(const Vector& x, const Vector& xs) {
    long double e = 0, s = 0;
    for (std::size_t i = 1; i < x.size(); ++i) {
        e += static_cast<long double>(x[i] - xs[i]) * (x[i] - xs[i]);
        s += static_cast<long double>(x[i]) * x[i];
    }
    return static_cast<double>(std::sqrt(e / s));
}

// LDL^T (лабораторная 4) — чтобы задать eps так же, как в лабораторной 7.
void ldlt_factorize(SymmetricMatrix& A) {
    const std::size_t n = A.n;
    Vector t(n + 1, 0.0);
    for (std::size_t k = 1; k + 1 <= n; ++k) {
        const double inv = 1.0 / A.row(k)[k];
        for (std::size_t i = k + 1; i <= n; ++i) {
            double* a_i = A.row(i);
            t[i] = a_i[k];
            const double l = a_i[k] * inv;
            a_i[k] = l;
            for (std::size_t j = k + 1; j <= i; ++j) a_i[j] -= l * t[j];
        }
    }
}

Vector ldlt_solve(const SymmetricMatrix& F, const Vector& b) {
    const std::size_t n = F.n;
    Vector y = b;
    for (std::size_t i = 2; i <= n; ++i) {
        const double* l = F.row(i);
        double s = y[i];
        for (std::size_t j = 1; j < i; ++j) s -= l[j] * y[j];
        y[i] = s;
    }
    for (std::size_t i = 1; i <= n; ++i) y[i] /= F.row(i)[i];
    for (std::size_t i = n; i >= 2; --i) {
        const double* l = F.row(i);
        for (std::size_t j = 1; j < i; ++j) y[j] -= l[j] * y[i];
    }
    return y;
}

// ---------------------------------------------------------------------------
// CG и PCG
// ---------------------------------------------------------------------------

enum class Stop { Residual, Preconditioned };  // по ||r||_2 или по ||z||_2

struct SolveResult {
    Vector x;
    int iterations = 0;
    bool converged = false;
    double r_norm = 0;         // ||r_{l+1}||_2 (рекуррентная невязка исходной системы)
    double z_norm = 0;         // ||z_{l+1}||_2 (невязка предобусловленной системы; для CG z = r)
    std::vector<double> r_hist, z_hist;  // ||r_l||_2, ||z_l||_2 на каждой итерации
};

// y = A p
inline void matvec(const DenseMatrix& A, const Vector& p, Vector& y) {
    for (std::size_t i = 1; i <= A.n; ++i) {
        const double* a = A.row(i);
        double s = 0.0;
        for (std::size_t j = 1; j <= A.n; ++j) s += a[j] * p[j];
        y[i] = s;
    }
}

inline double dot(const Vector& a, const Vector& b) {
    double s = 0.0;
    for (std::size_t i = 1; i < a.size(); ++i) s += a[i] * b[i];
    return s;
}

// Алгоритм CG (лабораторная 7):
//   x^0 = 0, r_0 = f, p_0 = r_0;
//   alpha = (r_l, r_l)/(A p_l, p_l), x += alpha p_l, r -= alpha A p_l,
//   выход, если ||r_{l+1}||_2 < eps; beta = (r_{l+1}, r_{l+1})/(r_l, r_l), p = r + beta p.
SolveResult cg(const DenseMatrix& A, const Vector& f, double eps, int l_max) {
    const std::size_t n = A.n;
    SolveResult res;
    Vector x(n + 1, 0.0), r = f, p = f, Ap(n + 1, 0.0);
    double rr = dot(r, r);
    res.r_hist.push_back(std::sqrt(rr));
    res.z_hist.push_back(std::sqrt(rr));
    for (int l = 0; l <= l_max; ++l) {
        matvec(A, p, Ap);
        const double alpha = rr / dot(Ap, p);
        for (std::size_t i = 1; i <= n; ++i) {
            x[i] += alpha * p[i];
            r[i] -= alpha * Ap[i];
        }
        const double rr_new = dot(r, r);
        res.iterations = l + 1;
        res.r_norm = res.z_norm = std::sqrt(rr_new);
        res.r_hist.push_back(res.r_norm);
        res.z_hist.push_back(res.r_norm);
        if (res.r_norm < eps) { res.converged = true; break; }
        const double beta = rr_new / rr;
        for (std::size_t i = 1; i <= n; ++i) p[i] = r[i] + beta * p[i];
        rr = rr_new;
    }
    res.x = std::move(x);
    return res;
}

// Алгоритм PCG с предобусловливателем Якоби M = diag(A) («Вспомогательные материалы»):
//   x^0 = 0, r_0 = f - A x^0, z_0 = M^{-1} r_0, p_0 = z_0;
//   l = 0, 1, 2, ...:
//     alpha_l = (r_l, z_l) / (A p_l, p_l)
//     x^{l+1} = x^l + alpha_l p_l
//     r_{l+1} = r_l - alpha_l A p_l          // невязка исходной системы
//     z_{l+1} = M^{-1} r_{l+1}               // невязка предобусловленной системы: z_i = r_i / a_ii
//     выход, если ||z_{l+1}||_2 < eps (или ||r_{l+1}||_2 < eps — для сравнения с CG)
//     beta_l  = (r_{l+1}, z_{l+1}) / (r_l, z_l)
//     p_{l+1} = z_{l+1} + beta_l p_l
// Вместо деления на a_ii используется умножение на заранее вычисленные 1/a_ii.
SolveResult pcg_jacobi(const DenseMatrix& A, const Vector& f, double eps, int l_max, Stop stop) {
    const std::size_t n = A.n;
    SolveResult res;
    Vector inv_diag(n + 1, 0.0);
    for (std::size_t i = 1; i <= n; ++i) inv_diag[i] = 1.0 / A.diag(i);  // M^{-1} = diag(1/a_ii)

    Vector x(n + 1, 0.0), r = f, z(n + 1, 0.0), p(n + 1, 0.0), Ap(n + 1, 0.0);
    for (std::size_t i = 1; i <= n; ++i) z[i] = r[i] * inv_diag[i];  // z_0 = M^{-1} r_0
    p = z;                                                            // p_0 = z_0
    double rz = dot(r, z);                                            // (r_l, z_l)
    res.r_hist.push_back(std::sqrt(dot(r, r)));
    res.z_hist.push_back(std::sqrt(dot(z, z)));
    for (int l = 0; l <= l_max; ++l) {
        matvec(A, p, Ap);
        const double alpha = rz / dot(Ap, p);
        for (std::size_t i = 1; i <= n; ++i) {
            x[i] += alpha * p[i];
            r[i] -= alpha * Ap[i];
            z[i] = r[i] * inv_diag[i];
        }
        res.iterations = l + 1;
        res.r_norm = std::sqrt(dot(r, r));
        res.z_norm = std::sqrt(dot(z, z));
        res.r_hist.push_back(res.r_norm);
        res.z_hist.push_back(res.z_norm);
        const double crit = stop == Stop::Preconditioned ? res.z_norm : res.r_norm;
        if (crit < eps) { res.converged = true; break; }
        const double rz_new = dot(r, z);
        const double beta = rz_new / rz;
        for (std::size_t i = 1; i <= n; ++i) p[i] = z[i] + beta * p[i];
        rz = rz_new;
    }
    res.x = std::move(x);
    return res;
}

template <class F>
double median_time(F&& f, int reps) {
    std::vector<double> t;
    for (int i = 0; i < reps; ++i) {
        const auto s = std::chrono::steady_clock::now();
        f();
        t.push_back(std::chrono::duration<double>(std::chrono::steady_clock::now() - s).count());
    }
    std::sort(t.begin(), t.end());
    return t[t.size() / 2];
}

// ---------------------------------------------------------------------------
// Вывод
// ---------------------------------------------------------------------------

void report(const char* title, const SolveResult& r, const DenseMatrix& A, const Vector& f, const Vector& x,
            double t, bool pcg, int l_max) {
    std::printf("%s\n  Первые 5 координат x*:\n", title);
    for (std::size_t i = 1; i <= 5; ++i)
        std::printf("    x*[%zu] = %.15f   (точное %g, отклонение %.3e)\n", i, r.x[i], x[i], r.x[i] - x[i]);
    if (r.converged)
        std::printf("  Требуемая точность достигнута на итерации l = %d\n", r.iterations);
    else
        std::printf("  ВНИМАНИЕ: выход из итерационного процесса из-за превышения l_max = %d итераций\n", l_max);
    std::printf("  ||r_{l+1}||_2 = %.6e", r.r_norm);
    if (pcg) std::printf(",   ||z_{l+1}||_2 = %.6e", r.z_norm);
    std::printf("\n  ||f - Ax*||_2 = %.6e,   ||x - x*||_2 / ||x||_2 = %.6e\n", residual_norm2(A, f, r.x),
                rel_error2(x, r.x));
    std::printf("  Время = %.4f с\n\n", t);
    std::fflush(stdout);
}

void write_history(const char* path, const SolveResult& r) {
    std::ofstream out(path);
    out << "l,r_norm,z_norm\n";
    for (std::size_t l = 0; l < r.r_hist.size(); ++l) {
        char buf[100];
        std::snprintf(buf, sizeof buf, "%zu,%.6e,%.6e\n", l, r.r_hist[l], r.z_hist[l]);
        out << buf;
    }
}

// ---------------------------------------------------------------------------
// Самопроверка
// ---------------------------------------------------------------------------
void self_test() {
    // SPD-система 3×3 с решением (1, 2, 3): CG и PCG сходятся не более чем за 3 итерации
    DenseMatrix A(3);
    const double a[3][3] = {{4, 1, 0}, {1, 3, 1}, {0, 1, 2}};
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) A.row(i + 1)[j + 1] = a[i][j];
    const Vector x = exact_solution(3, 1);
    const Vector f = multiply_exact(A, x);
    bool ok = f[1] == 6 && f[2] == 10 && f[3] == 8;
    const SolveResult c = cg(A, f, 1e-12, 100);
    const SolveResult p = pcg_jacobi(A, f, 1e-12, 100, Stop::Preconditioned);
    ok = ok && c.converged && p.converged && c.iterations <= 3 && p.iterations <= 3;
    ok = ok && rel_error2(x, c.x) < 1e-13 && rel_error2(x, p.x) < 1e-13;
    // Диагональная матрица: PCG с M = diag(A) сходится за одну итерацию (M^{-1} A = E)
    DenseMatrix D(3);
    D.row(1)[1] = 2; D.row(2)[2] = 50; D.row(3)[3] = 7;
    const Vector fd = multiply_exact(D, x);
    ok = ok && pcg_jacobi(D, fd, 1e-12, 100, Stop::Residual).iterations == 1;
    if (!ok) { std::fprintf(stderr, "Самопроверка не пройдена\n"); std::exit(1); }
    std::printf("Самопроверка пройдена\n\n");
}

// ---------------------------------------------------------------------------
// main
// ---------------------------------------------------------------------------
int main(int argc, char** argv) {
    std::size_t n = 2000;
    double m = 5;
    int k = 3;
    const unsigned seed = 2026;  // та же матрица, что в лабораторных 4 и 7
    const int l_max = 2000;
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

    std::filesystem::create_directories("results");
    self_test();

    const SymmetricMatrix S = task_matrix(n, k, seed);
    const DenseMatrix A = to_dense(S);
    const Vector x = exact_solution(n, m);
    const Vector f = multiply_exact(A, x);

    // eps — как в лабораторной 7
    SymmetricMatrix F = S;
    ldlt_factorize(F);
    const double eps = residual_norm2(A, f, ldlt_solve(F, f));
    double dmin = 1e300, dmax = 0;
    for (std::size_t i = 1; i <= n; ++i) { dmin = std::min(dmin, A.diag(i)); dmax = std::max(dmax, A.diag(i)); }
    std::printf("=== n = %zu, m = %g, k = %d, l_max = %d, тип double ===\n", n, m, k, l_max);
    std::printf("eps = ||f - Ax*_LDLT||_2 = %.6e (как в лабораторной 7)\n", eps);
    std::printf("Диагональ A: min a_ii = %.1f, max a_ii = %.1f, max/min = %.4f\n\n", dmin, dmax, dmax / dmin);

    // CG: критерий ||r|| < eps
    SolveResult rc;
    const double tc = median_time([&] { rc = cg(A, f, eps, l_max); }, 5);
    report("Алгоритм CG (критерий ||r_{l+1}||_2 < eps)", rc, A, f, x, tc, false, l_max);

    // PCG-Якоби: критерий ||z|| < eps (по условию)
    SolveResult rp;
    const double tp = median_time([&] { rp = pcg_jacobi(A, f, eps, l_max, Stop::Preconditioned); }, 5);
    report("Алгоритм PCG с предобусловливанием Якоби (критерий ||z_{l+1}||_2 < eps)", rp, A, f, x, tp, true, l_max);

    // PCG-Якоби с тем же критерием, что у CG, — для честного сравнения числа итераций
    SolveResult rp2;
    const double tp2 = median_time([&] { rp2 = pcg_jacobi(A, f, eps, l_max, Stop::Residual); }, 5);
    report("Алгоритм PCG с предобусловливанием Якоби (критерий ||r_{l+1}||_2 < eps — как у CG)", rp2, A, f, x, tp2,
           true, l_max);

    write_history("results/history-cg.csv", rc);
    write_history("results/history-pcg.csv", pcg_jacobi(A, f, 1e-300, 40, Stop::Residual));  // 40 итераций для графика

    std::ofstream out("results/main.csv");
    out << "method,stop,x1,x2,x3,x4,x5,iterations,r_norm,z_norm,residual_true,rel_error2,time_s\n";
    auto line = [&](const char* name, const char* stop, const SolveResult& r, double t) {
        char buf[400];
        std::snprintf(buf, sizeof buf, "%s,%s,%.15f,%.15f,%.15f,%.15f,%.15f,%d,%.6e,%.6e,%.6e,%.6e,%.5f\n", name, stop,
                      r.x[1], r.x[2], r.x[3], r.x[4], r.x[5], r.iterations, r.r_norm, r.z_norm,
                      residual_norm2(A, f, r.x), rel_error2(x, r.x), t);
        out << buf;
    };
    line("cg", "r", rc, tc);
    line("pcg-jacobi", "z", rp, tp);
    line("pcg-jacobi", "r", rp2, tp2);
    std::ofstream di("results/diagonal.csv");
    di << "eps,diag_min,diag_max,diag_ratio\n" << eps << "," << dmin << "," << dmax << "," << dmax / dmin << "\n";

    // Матрица для спектрального анализа в plot.py (в build/, не в репозитории)
    {
        std::filesystem::create_directories("build");
        if (std::FILE* mf = std::fopen("build/matrix.bin", "wb")) {
            const unsigned long long nn = n;
            std::fwrite(&nn, sizeof nn, 1, mf);
            for (std::size_t i = 1; i <= n; ++i) std::fwrite(A.row(i) + 1, sizeof(double), n, mf);
            std::fclose(mf);
        }
    }

    if (!quick) {
        // Масштабированная матрица B = S A S, S = diag(s_i), s_i = 10^{t_i}, t_i ~ U[-a, a].
        // B симметрична и положительно определена, но её диагональ имеет разный масштаб.
        // Для PCG-Якоби D_B^{-1/2} B D_B^{-1/2} = D_A^{-1/2} A D_A^{-1/2}: масштабирование
        // полностью компенсируется предобусловливателем, а CG от него страдает.
        // Критерий — относительный: ||r_l||_2 / ||r_0||_2 < 1e-10 (масштабы систем различны).
        std::printf("=== Масштабированная матрица B = S A S (диагональ разного масштаба) ===\n\n");
        std::ofstream o2("results/scaled.csv");
        o2 << "a,diag_ratio,cg_iterations,cg_converged,cg_rel_error,pcg_iterations,pcg_converged,pcg_rel_error\n";
        std::mt19937 gen(7);
        for (double a : {0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0}) {
            std::uniform_real_distribution<double> ud(-a, a);
            Vector s(n + 1, 1.0);
            for (std::size_t i = 1; i <= n; ++i) s[i] = std::pow(10.0, ud(gen));
            DenseMatrix B(n);
            for (std::size_t i = 1; i <= n; ++i)
                for (std::size_t j = 1; j <= n; ++j) B.row(i)[j] = s[i] * A.row(i)[j] * s[j];
            const Vector fb = multiply_exact(B, x);
            const double tol = 1e-10 * std::sqrt(dot(fb, fb));
            const SolveResult c = cg(B, fb, tol, l_max);
            const SolveResult p = pcg_jacobi(B, fb, tol, l_max, Stop::Residual);
            double bmin = 1e300, bmax = 0;
            for (std::size_t i = 1; i <= n; ++i) { bmin = std::min(bmin, B.diag(i)); bmax = std::max(bmax, B.diag(i)); }
            char buf[200];
            std::snprintf(buf, sizeof buf, "%.1f,%.3e,%d,%d,%.3e,%d,%d,%.3e\n", a, bmax / bmin, c.iterations,
                          c.converged ? 1 : 0, rel_error2(x, c.x), p.iterations, p.converged ? 1 : 0, rel_error2(x, p.x));
            o2 << buf;
            std::printf("  a = %.1f  max/min a_ii = %9.2e   CG: %4d итер. %s погрешность %.2e   PCG: %4d итер. %s погрешность %.2e\n",
                        a, bmax / bmin, c.iterations, c.converged ? "    " : "(max)", rel_error2(x, c.x), p.iterations,
                        p.converged ? "    " : "(max)", rel_error2(x, p.x));
            std::fflush(stdout);
        }
        std::printf("\n");
    }
    std::printf("Готово. Результаты сохранены в results/\n");
    return 0;
}
