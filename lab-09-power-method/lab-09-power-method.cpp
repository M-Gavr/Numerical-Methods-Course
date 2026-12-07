// Лабораторная работа 9. Итерационный степенной метод.
//
// Приближённое вычисление наибольшего по модулю собственного значения lambda_1
// (случай 1: вещественное, не кратное) и соответствующего собственного вектора
// симметричной матрицы. Нормированные вычисления (4) лекции «Степенной метод»:
//     v^{k+1} = A u^k,   u^{k+1} = v^{k+1} / ||v^{k+1}||,   k = 0, 1, 2, ...
// Две нормировки:
//   * максимум-норма: lambda_1 ≈ v_i^{k+1} sign(u_i^k), i — номер, на котором |u_i^k| = 1 (максимален);
//   * евклидова норма: lambda_1 ≈ (v^{k+1}, u^k).
// На шагах k = 49 и k = 50 выводятся lambda_1, первые 5 координат u^k и нормы вектора
// невязки v^{k+1} - lambda_1 u^k (= A u^k - lambda_1 u^k) в максимум-норме и евклидовой норме.
//
// Матрица — как в лабораторной 4, но n = 1000 (xi — номер группы):
//   a_ij, i < j — случайные числа из [-100, 0];  a_ij = a_ji;
//   a_ii = -sum_{j != i} a_ij + 10^(-3),  2 <= i <= n;   a_11 = -sum_{j >= 2} a_1j + 10^(2-xi).
// Начальный вектор u^0 = (1, 0, ..., 0), как в лекции. Тип double.
//
// Сборка:  g++ -std=c++17 -O3 -march=native -o build/lab9 lab-09-power-method.cpp
// Запуск:  ./build/lab9                  — расчёт по заданию + история итераций до k = 10000
//          ./build/lab9 --n N --xi X     — другие параметры
//
// Индексация — с единицы, как в формулах; элементы с индексом 0 избыточны.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

using Vector = std::vector<double>;  // u[1..n], u[0] избыточен

// Полная симметричная матрица, хранение по строкам: a(i,j) = data[i*(n+1) + j].
struct Matrix {
    std::size_t n = 0;
    std::vector<double> data;
    explicit Matrix(std::size_t order) : n(order), data((order + 1) * (order + 1), 0.0) {}
    double& operator()(std::size_t i, std::size_t j) { return data[i * (n + 1) + j]; }
    const double* row(std::size_t i) const { return data.data() + i * (n + 1); }
};

// Матрица из условия (как в лабораторной 4). Генерируются элементы a_ij, i > j
// (это то же, что a_ji, j < i), и отражаются в верхний треугольник.
Matrix task_matrix(std::size_t n, int xi, unsigned seed) {
    std::mt19937 gen(seed);
    std::uniform_real_distribution<double> dist(-100.0, 0.0);
    Matrix A(n);
    std::vector<double> off_sum(n + 1, 0.0);
    for (std::size_t i = 2; i <= n; ++i)
        for (std::size_t j = 1; j < i; ++j) {
            const double v = dist(gen);
            A(i, j) = A(j, i) = v;
            off_sum[i] += v;
            off_sum[j] += v;
        }
    A(1, 1) = -off_sum[1] + std::pow(10.0, 2 - xi);
    for (std::size_t i = 2; i <= n; ++i) A(i, i) = -off_sum[i] + 1e-3;
    return A;
}

// v = A u
void multiply(const Matrix& A, const Vector& u, Vector& v) {
    for (std::size_t i = 1; i <= A.n; ++i) {
        const double* a = A.row(i);
        double s = 0.0;
        for (std::size_t j = 1; j <= A.n; ++j) s += a[j] * u[j];
        v[i] = s;
    }
}

double norm_inf(const Vector& v) {
    double s = 0.0;
    for (std::size_t i = 1; i < v.size(); ++i) s = std::max(s, std::fabs(v[i]));
    return s;
}

double norm2(const Vector& v) {
    double s = 0.0;
    for (std::size_t i = 1; i < v.size(); ++i) s += v[i] * v[i];
    return std::sqrt(s);
}

// ---------------------------------------------------------------------------
// Степенной метод
// ---------------------------------------------------------------------------

enum class Norm { Max, Euclid };

// Результат одного шага k: приближение lambda_1 по v^{k+1} = A u^k и u^k,
// невязка v^{k+1} - lambda_1 u^k.
struct Step {
    int k = 0;
    double lambda = 0.0;
    double res_inf = 0.0;  // ||v^{k+1} - lambda_1 u^k||_inf
    double res_2 = 0.0;    // ||v^{k+1} - lambda_1 u^k||_2
    Vector u;              // u^k (сохраняется только для выводимых шагов)
};

// Выполняет шаги k = 0, 1, ..., K и возвращает характеристики каждого шага.
// keep_u — номера шагов, для которых сохраняется вектор u^k.
std::vector<Step> power_method(const Matrix& A, Norm norm, int K, const std::vector<int>& keep_u) {
    const std::size_t n = A.n;
    std::vector<Step> steps;
    Vector u(n + 1, 0.0), v(n + 1, 0.0), r(n + 1, 0.0);
    u[1] = 1.0;  // u^0 = (1, 0, ..., 0): единичный вектор и в максимум-норме, и в евклидовой норме

    for (int k = 0; k <= K; ++k) {
        multiply(A, u, v);  // v^{k+1} = A u^k

        double lambda;
        if (norm == Norm::Max) {
            // i — номер координаты, на которой |u_i^k| максимален (= 1 после нормировки);
            // деление на u_i^k заменено умножением на sign(u_i^k), т.к. |u_i^k| = 1
            std::size_t i_max = 1;
            for (std::size_t i = 2; i <= n; ++i)
                if (std::fabs(u[i]) > std::fabs(u[i_max])) i_max = i;
            lambda = v[i_max] * (u[i_max] >= 0 ? 1.0 : -1.0);
        } else {
            // (v^{k+1}, u^k), ||u^k||_2 = 1 — отношение Рэлея
            lambda = 0.0;
            for (std::size_t i = 1; i <= n; ++i) lambda += v[i] * u[i];
        }

        for (std::size_t i = 1; i <= n; ++i) r[i] = v[i] - lambda * u[i];  // невязка A u^k - lambda u^k
        Step s;
        s.k = k;
        s.lambda = lambda;
        s.res_inf = norm_inf(r);
        s.res_2 = norm2(r);
        if (std::find(keep_u.begin(), keep_u.end(), k) != keep_u.end()) s.u = u;
        steps.push_back(std::move(s));

        // u^{k+1} = v^{k+1} / ||v^{k+1}||
        const double nv = norm == Norm::Max ? norm_inf(v) : norm2(v);
        for (std::size_t i = 1; i <= n; ++i) u[i] = v[i] / nv;
    }
    return steps;
}

void print_step(const Step& s) {
    std::printf("  k = %d:\n", s.k);
    std::printf("    lambda_1 ≈ %.15e\n", s.lambda);
    std::printf("    u^k: ");
    for (std::size_t i = 1; i <= 5; ++i) std::printf("%s%.12f", i > 1 ? ", " : "", s.u[i]);
    std::printf("\n    ||v^{k+1} - lambda_1 u^k||_inf = %.6e\n", s.res_inf);
    std::printf("    ||v^{k+1} - lambda_1 u^k||_2   = %.6e\n", s.res_2);
}

void write_history(const char* path, const std::vector<Step>& steps) {
    std::ofstream out(path);
    out << "k,lambda,res_inf,res_2\n";
    for (const Step& s : steps) {
        char buf[160];
        std::snprintf(buf, sizeof buf, "%d,%.17e,%.6e,%.6e\n", s.k, s.lambda, s.res_inf, s.res_2);
        out << buf;
    }
}

// ---------------------------------------------------------------------------
// Самопроверка
// ---------------------------------------------------------------------------
void self_test() {
    // diag(5, 2, 1) + симметричное возмущение не нужно: на диагональной матрице с u^0, имеющим
    // ненулевую первую координату, обе нормировки дают lambda_1 = 5. Используем симметричную
    // матрицу [[2,1,0],[1,3,1],[0,1,4]] с известным lambda_1 = 3 + sqrt(3).
    Matrix A(3);
    const double a[3][3] = {{2, 1, 0}, {1, 3, 1}, {0, 1, 4}};
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) A(i + 1, j + 1) = a[i][j];
    const double exact = 3.0 + std::sqrt(3.0);
    const auto sm = power_method(A, Norm::Max, 200, {});
    const auto se = power_method(A, Norm::Euclid, 200, {});
    bool ok = std::fabs(sm.back().lambda - exact) < 1e-10 && std::fabs(se.back().lambda - exact) < 1e-12;
    ok = ok && se.back().res_2 < 1e-10;
    // Матрица из условия симметрична
    const Matrix B = task_matrix(50, 3, 1);
    for (std::size_t i = 1; i <= 50; ++i)
        for (std::size_t j = 1; j <= 50; ++j) ok = ok && B.row(i)[j] == B.row(j)[i];
    if (!ok) { std::fprintf(stderr, "Самопроверка не пройдена\n"); std::exit(1); }
    std::printf("Самопроверка пройдена\n\n");
}

// ---------------------------------------------------------------------------
// main
// ---------------------------------------------------------------------------
int main(int argc, char** argv) {
    std::size_t n = 1000;  // порядок матрицы (по условию)
    int xi = 3;            // номер группы
    const unsigned seed = 2026;
    const int K_hist = 10000;  // для анализа сходимости
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--n") && i + 1 < argc) n = std::strtoul(argv[++i], nullptr, 10);
        else if (!std::strcmp(argv[i], "--xi") && i + 1 < argc) xi = std::atoi(argv[++i]);
        else {
            std::fprintf(stderr, "Использование: %s [--n N] [--xi XI]\n", argv[0]);
            return 2;
        }
    }

    std::filesystem::create_directories("results");
    self_test();

    const Matrix A = task_matrix(n, xi, seed);
    std::printf("=== n = %zu, xi = %d, u^0 = (1, 0, ..., 0), тип double ===\n\n", n, xi);

    const std::vector<int> show = {49, 50};
    const auto sm = power_method(A, Norm::Max, K_hist, show);
    const auto se = power_method(A, Norm::Euclid, K_hist, show);

    std::printf("Нормированные вычисления с максимум-нормой, lambda_1 ≈ v_i^{k+1} sign(u_i^k):\n");
    for (int k : show) print_step(sm[k]);
    std::printf("\nНормированные вычисления с евклидовой нормой, lambda_1 ≈ (v^{k+1}, u^k):\n");
    for (int k : show) print_step(se[k]);

    std::printf("\nДля сравнения — после %d шагов:\n", K_hist);
    std::printf("  максимум-норма: lambda_1 ≈ %.15e, ||невязка||_2 = %.3e\n", sm.back().lambda, sm.back().res_2);
    std::printf("  евклидова норма: lambda_1 ≈ %.15e, ||невязка||_2 = %.3e\n\n", se.back().lambda, se.back().res_2);

    // Требуемые выходные данные — в CSV
    std::ofstream out("results/main.csv");
    out << "norm,k,lambda,u1,u2,u3,u4,u5,res_inf,res_2\n";
    for (const auto& [name, steps] : {std::pair<const char*, const std::vector<Step>&>{"max", sm},
                                      std::pair<const char*, const std::vector<Step>&>{"euclid", se}})
        for (int k : show) {
            const Step& s = steps[k];
            char buf[400];
            std::snprintf(buf, sizeof buf, "%s,%d,%.15e,%.12f,%.12f,%.12f,%.12f,%.12f,%.6e,%.6e\n", name, k, s.lambda,
                          s.u[1], s.u[2], s.u[3], s.u[4], s.u[5], s.res_inf, s.res_2);
            out << buf;
        }
    write_history("results/history-max.csv", sm);
    write_history("results/history-euclid.csv", se);

    // Матрица для numpy (точные собственные значения) — в build/, не в репозитории
    std::filesystem::create_directories("build");
    if (std::FILE* mf = std::fopen("build/matrix.bin", "wb")) {
        const unsigned long long nn = n;
        std::fwrite(&nn, sizeof nn, 1, mf);
        for (std::size_t i = 1; i <= n; ++i) std::fwrite(A.row(i) + 1, sizeof(double), n, mf);
        std::fclose(mf);
    }
    std::printf("Готово. Результаты сохранены в results/\n");
    return 0;
}
