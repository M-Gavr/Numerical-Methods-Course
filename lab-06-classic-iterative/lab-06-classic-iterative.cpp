// Лабораторная работа 6. Классические итерационные методы решения СЛАУ.
//
// Решение системы Ax = f методами Якоби и релаксации (ω = 0.5; ω = 1 — метод
// Гаусса-Зейделя; ω = 1.5). Сравнивается число итераций, при котором достигнута
// требуемая точность.
//
// Матрица порядка n:
//   a_ij, i != j — случайные числа из {0, -1, -2, -3, -4};
//   a_ii = -sum_{j != i} a_ij, 2 <= i <= n;   a_11 = -sum_{j >= 2} a_1j + 1.
// Диагональное преобладание по строкам, строгое — только в первой строке.
// Матрица генерируется один раз и одна для всех методов.
// Точное решение x = (m, m+1, ..., n+m-1), правая часть f = Ax. Тип float.
//
// Начальное приближение x^0 = 0. Выход из итераций: max_i |x_i^{k+1} - x_i^k| < eps
// (eps = 1e-4) либо превышено k_max = 1000 итераций.
//
// Сборка:  g++ -std=c++17 -O2 -o build/lab6 lab-06-classic-iterative.cpp
// Запуск:  ./build/lab6                 — основной расчёт (n = 12, m = 5) и доп. эксперименты
//          ./build/lab6 --quick         — только основной расчёт
//          ./build/lab6 --n N --m M     — другие n (10..12 по условию) и m
//          ./build/lab6 --seed S        — другая матрица (зерно генератора, по умолчанию 2026)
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

using real = float;  // тип вычислений по условию

using Vector = std::vector<real>;  // x[1..n]

struct Matrix {
    std::size_t n = 0;
    std::vector<real> data;  // a(i,j) = data[i*(n+1) + j]
    explicit Matrix(std::size_t order) : n(order), data((order + 1) * (order + 1), 0) {}
    real& operator()(std::size_t i, std::size_t j) { return data[i * (n + 1) + j]; }
    real operator()(std::size_t i, std::size_t j) const { return data[i * (n + 1) + j]; }
};

// ---------------------------------------------------------------------------
// Входные данные
// ---------------------------------------------------------------------------

// Матрица из условия. Все элементы — целые числа, поэтому в float они точны.
Matrix task_matrix(std::size_t n, unsigned seed) {
    std::mt19937 gen(seed);
    std::uniform_int_distribution<int> dist(-4, 0);  // числа 0, -1, -2, -3, -4
    Matrix A(n);
    for (std::size_t i = 1; i <= n; ++i)
        for (std::size_t j = 1; j <= n; ++j)
            if (i != j) A(i, j) = static_cast<real>(dist(gen));
    for (std::size_t i = 1; i <= n; ++i) {
        real s = 0;
        for (std::size_t j = 1; j <= n; ++j)
            if (j != i) s += A(i, j);
        A(i, i) = -s;  // a_ii = -sum_{j != i} a_ij = sum_{j != i} |a_ij|
    }
    A(1, 1) += 1;  // a_11 = -sum_{j >= 2} a_1j + 1 — строгое преобладание в первой строке
    return A;
}

Vector exact_solution(std::size_t n, int m) {
    Vector x(n + 1, 0);
    for (std::size_t i = 1; i <= n; ++i) x[i] = static_cast<real>(m + static_cast<int>(i) - 1);
    return x;
}

// f = Ax. Элементы A и x — небольшие целые, поэтому f вычисляется в float точно.
Vector multiply(const Matrix& A, const Vector& x) {
    Vector y(A.n + 1, 0);
    for (std::size_t i = 1; i <= A.n; ++i) {
        real s = 0;
        for (std::size_t j = 1; j <= A.n; ++j) s += A(i, j) * x[j];
        y[i] = s;
    }
    return y;
}

real norm_inf(const Vector& v) {
    real s = 0;
    for (std::size_t i = 1; i < v.size(); ++i) s = std::max(s, std::fabs(v[i]));
    return s;
}

// Все ли компоненты конечны (не inf и не NaN). Важно для расходящихся процессов:
// std::max(d, NaN) вернул бы d, и NaN «спрятался» бы от критерия остановки.
bool finite(const Vector& v) {
    for (std::size_t i = 1; i < v.size(); ++i)
        if (!std::isfinite(v[i])) return false;
    return true;
}

real diff_inf(const Vector& u, const Vector& v) {  // max_i |u_i - v_i|
    real s = 0;
    for (std::size_t i = 1; i < u.size(); ++i) s = std::max(s, std::fabs(u[i] - v[i]));
    return s;
}

// Неразложимость: граф с рёбрами i -> j при a_ij != 0 сильно связен.
// Для неразложимой матрицы с диагональным преобладанием, строгим хотя бы в одной
// строке, методы Якоби и Гаусса-Зейделя сходятся (обобщение достаточного условия лекции).
bool irreducible(const Matrix& A) {
    const std::size_t n = A.n;
    for (int transpose = 0; transpose < 2; ++transpose) {
        std::vector<char> seen(n + 1, 0);
        std::vector<std::size_t> stack{1};
        seen[1] = 1;
        while (!stack.empty()) {
            const std::size_t i = stack.back();
            stack.pop_back();
            for (std::size_t j = 1; j <= n; ++j) {
                const real a = transpose ? A(j, i) : A(i, j);
                if (j != i && a != 0 && !seen[j]) { seen[j] = 1; stack.push_back(j); }
            }
        }
        for (std::size_t i = 1; i <= n; ++i)
            if (!seen[i]) return false;
    }
    return true;
}

// ---------------------------------------------------------------------------
// Итерационные методы
// ---------------------------------------------------------------------------

struct IterationResult {
    Vector x;                   // последнее приближение
    int iterations = 0;         // номер итерации k+1, на которой достигнута точность (или k_max)
    bool converged = false;     // false — выход по k > k_max или из-за расходимости
    bool diverged = false;      // приближения стали бесконечными/NaN или шаг > 1e20
    std::vector<real> step;     // max_i |x_i^{k+1} - x_i^k| на каждой итерации
    std::vector<real> error;    // max_i |x_i - x_i^{k+1}| на каждой итерации (для анализа)
};

// Метод Якоби:
//   x_i^{k+1} = (f_i - sum_{j<i} a_ij x_j^k - sum_{j>i} a_ij x_j^k) / a_ii,  i = 1..n.
// Используются два массива: x (приближение k) и x_new (приближение k+1).
IterationResult jacobi(const Matrix& A, const Vector& f, const Vector& x_exact, real eps, int k_max) {
    const std::size_t n = A.n;
    IterationResult res;
    Vector x(n + 1, 0), x_new(n + 1, 0);  // x^0 = 0
    for (int k = 0; k < k_max; ++k) {
        for (std::size_t i = 1; i <= n; ++i) {
            real s = f[i];
            for (std::size_t j = 1; j < i; ++j) s -= A(i, j) * x[j];      // sum_{j<i}, значения с шага k
            for (std::size_t j = i + 1; j <= n; ++j) s -= A(i, j) * x[j];  // sum_{j>i}, значения с шага k
            x_new[i] = s / A(i, i);
        }
        const real d = diff_inf(x_new, x);
        res.step.push_back(d);
        res.error.push_back(diff_inf(x_new, x_exact));
        x.swap(x_new);
        res.iterations = k + 1;
        if (!std::isfinite(d) || !finite(x) || d > 1e20f) { res.diverged = true; break; }  // процесс расходится
        if (d < eps) { res.converged = true; break; }
    }
    res.x = x;
    return res;
}

// Метод релаксации:
//   x_i^{k+1} = (1 - w) x_i^k + w / a_ii * (f_i - sum_{j<i} a_ij x_j^{k+1} - sum_{j>i} a_ij x_j^k).
// Вычисления зейделевского типа: x хранится в одном массиве, и при вычислении x_i^{k+1}
// элементы x_j, j < i, уже содержат новые значения x_j^{k+1}. При w = 1 — метод Гаусса-Зейделя.
IterationResult relaxation(const Matrix& A, const Vector& f, const Vector& x_exact, real w, real eps, int k_max) {
    const std::size_t n = A.n;
    IterationResult res;
    Vector x(n + 1, 0);  // x^0 = 0
    for (int k = 0; k < k_max; ++k) {
        real d = 0;
        for (std::size_t i = 1; i <= n; ++i) {
            real s = f[i];
            for (std::size_t j = 1; j < i; ++j) s -= A(i, j) * x[j];      // уже x_j^{k+1}
            for (std::size_t j = i + 1; j <= n; ++j) s -= A(i, j) * x[j];  // ещё x_j^k
            const real x_new = (1 - w) * x[i] + w * s / A(i, i);
            d = std::max(d, std::fabs(x_new - x[i]));
            x[i] = x_new;
        }
        res.step.push_back(d);
        res.error.push_back(diff_inf(x, x_exact));
        res.iterations = k + 1;
        if (!std::isfinite(d) || !finite(x) || d > 1e20f) { res.diverged = true; break; }  // процесс расходится
        if (d < eps) { res.converged = true; break; }
    }
    res.x = x;
    return res;
}

// Оценка спектрального радиуса матрицы перехода по последним итерациям:
// при сходимости шаг убывает как геометрическая прогрессия, ||x^{k+1}-x^k|| ≈ rho·||x^k-x^{k-1}||.
// Берётся среднее геометрическое отношение за последние 10 итераций.
double estimate_rho(const std::vector<real>& step) {
    const std::size_t m = step.size();
    if (m < 12) return NAN;
    const double a = step[m - 11], b = step[m - 1];
    if (a <= 0 || b <= 0) return NAN;
    return std::pow(b / a, 1.0 / 10.0);
}

// ---------------------------------------------------------------------------
// Вывод
// ---------------------------------------------------------------------------

void print_matrix(const Matrix& A, const Vector& f) {
    std::printf("Матрица A и правая часть f:\n");
    for (std::size_t i = 1; i <= A.n; ++i) {
        std::printf("  ");
        for (std::size_t j = 1; j <= A.n; ++j) std::printf("%4g", static_cast<double>(A(i, j)));
        std::printf("   | %6g\n", static_cast<double>(f[i]));
    }
    std::printf("\n");
}

void print_result(const char* title, const IterationResult& r, const Vector& x_exact, real eps, int k_max) {
    std::printf("%s\n", title);
    if (r.converged)
        std::printf("  Точность eps = %g достигнута на итерации k = %d\n", static_cast<double>(eps), r.iterations);
    else if (r.diverged)
        std::printf("  ВНИМАНИЕ: итерационный процесс расходится (остановлен на итерации %d)\n", r.iterations);
    else
        std::printf("  ВНИМАНИЕ: выход из итерационного процесса из-за превышения k_max = %d итераций\n"
                    "  (max|x^{k+1} - x^k| = %.3e на последней итерации). Приближение на итерации k_max:\n",
                    k_max, static_cast<double>(r.step.back()));
    std::printf("  x = (");
    for (std::size_t i = 1; i < r.x.size(); ++i) std::printf("%s%.6f", i > 1 ? ", " : "", static_cast<double>(r.x[i]));
    std::printf(")\n");
    std::printf("  Фактическая ошибка max|x_i - x*_i| = %.3e,  последний шаг max|x^{k+1} - x^k| = %.3e\n",
                static_cast<double>(diff_inf(r.x, x_exact)), static_cast<double>(r.step.back()));
    const double rho = estimate_rho(r.step);
    if (!std::isnan(rho)) std::printf("  Оценка спектрального радиуса матрицы перехода rho ≈ %.4f\n", rho);
    std::printf("\n");
    std::fflush(stdout);
}

void write_history(const std::string& name, const IterationResult& r) {
    std::ofstream out("results/history-" + name + ".csv");
    out << "k,step_inf,error_inf\n";
    for (std::size_t k = 0; k < r.step.size(); ++k) {
        char buf[100];
        std::snprintf(buf, sizeof buf, "%zu,%.6e,%.6e\n", k + 1, static_cast<double>(r.step[k]),
                      static_cast<double>(r.error[k]));
        out << buf;
    }
}

// ---------------------------------------------------------------------------
// Самопроверка
// ---------------------------------------------------------------------------

void self_test() {
    // Строго диагонально доминирующая система 3×3 с решением (1, 2, 3): все методы сходятся к нему
    Matrix A(3);
    const int a[3][3] = {{4, -1, 0}, {-1, 4, -1}, {0, -1, 4}};
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) A(i + 1, j + 1) = static_cast<real>(a[i][j]);
    const Vector x = exact_solution(3, 1);
    const Vector f = multiply(A, x);  // (2, 4, 10)
    bool ok = f[1] == 2 && f[2] == 4 && f[3] == 10;
    ok = ok && diff_inf(jacobi(A, f, x, 1e-6f, 1000).x, x) < 1e-5f;
    for (real w : {0.5f, 1.0f, 1.5f}) ok = ok && diff_inf(relaxation(A, f, x, w, 1e-6f, 1000).x, x) < 1e-5f;

    // Матрица из условия: диагональ = сумма модулей недиагональных (+1 в первой строке)
    const Matrix B = task_matrix(12, 7);
    for (std::size_t i = 1; i <= 12; ++i) {
        real s = 0;
        for (std::size_t j = 1; j <= 12; ++j)
            if (j != i) { s += std::fabs(B(i, j)); ok = ok && B(i, j) <= 0 && B(i, j) >= -4; }
        ok = ok && B(i, i) == s + (i == 1 ? 1 : 0);
    }
    // Метод, расходящийся при k_max: сообщение о превышении (проверка ветки converged = false)
    ok = ok && !jacobi(A, f, x, 0.0f, 5).converged;

    if (!ok) { std::fprintf(stderr, "Самопроверка не пройдена\n"); std::exit(1); }
    std::printf("Самопроверка пройдена\n\n");
}

// ---------------------------------------------------------------------------
// Эксперименты
// ---------------------------------------------------------------------------

int main(int argc, char** argv) {
    std::size_t n = 12;  // порядок системы (по условию — от 10 до 12)
    int m = 5;           // номер в списке студенческой группы
    unsigned seed = 2026;
    bool quick = false;
    const real eps = 1e-4f;  // требуемая точность
    const int k_max = 1000;  // максимальное число итераций

    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--quick")) quick = true;
        else if (!std::strcmp(argv[i], "--n") && i + 1 < argc) n = std::strtoul(argv[++i], nullptr, 10);
        else if (!std::strcmp(argv[i], "--m") && i + 1 < argc) m = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--seed") && i + 1 < argc) seed = std::strtoul(argv[++i], nullptr, 10);
        else {
            std::fprintf(stderr, "Использование: %s [--quick] [--n N] [--m M] [--seed S]\n", argv[0]);
            return 2;
        }
    }

    std::filesystem::create_directories("results");
    self_test();

    // Матрица генерируется один раз и используется во всех методах
    const Matrix A = task_matrix(n, seed);
    const Vector x = exact_solution(n, m);
    const Vector f = multiply(A, x);

    std::printf("=== n = %zu, m = %d, eps = %g, k_max = %d, тип float, x^0 = 0 ===\n\n", n, m,
                static_cast<double>(eps), k_max);
    print_matrix(A, f);
    std::printf("Матрица неразложима: %s\n", irreducible(A) ? "да" : "нет");
    std::printf("Точное решение x = (");
    for (std::size_t i = 1; i <= n; ++i) std::printf("%s%g", i > 1 ? ", " : "", static_cast<double>(x[i]));
    std::printf(")\n\n");

    {
        std::ofstream mf("results/matrix.csv");
        for (std::size_t i = 1; i <= n; ++i) {
            for (std::size_t j = 1; j <= n; ++j) mf << A(i, j) << (j < n ? "," : "");
            mf << "," << f[i] << "\n";
        }
    }

    // Основной расчёт: Якоби и релаксация с w = 0.5, 1, 1.5
    std::ofstream summary("results/summary.csv");
    summary << "method,omega,converged,iterations,error_inf,last_step,rho_estimate";
    for (std::size_t i = 1; i <= n; ++i) summary << ",x" << i;
    summary << "\n";
    auto save = [&](const char* name, double w, const IterationResult& r) {
        char buf[200];
        std::snprintf(buf, sizeof buf, "%s,%g,%d,%d,%.6e,%.6e,%.6f", name, w, r.converged ? 1 : 0, r.iterations,
                      static_cast<double>(diff_inf(r.x, x)), static_cast<double>(r.step.back()), estimate_rho(r.step));
        summary << buf;
        for (std::size_t i = 1; i <= n; ++i) {
            std::snprintf(buf, sizeof buf, ",%.6f", static_cast<double>(r.x[i]));
            summary << buf;
        }
        summary << "\n";
    };

    const IterationResult rj = jacobi(A, f, x, eps, k_max);
    print_result("Метод Якоби", rj, x, eps, k_max);
    write_history("jacobi", rj);
    save("jacobi", NAN, rj);

    for (real w : {0.5f, 1.0f, 1.5f}) {
        const IterationResult r = relaxation(A, f, x, w, eps, k_max);
        char title[100];
        std::snprintf(title, sizeof title, "Метод релаксации, w = %g%s", static_cast<double>(w),
                      w == 1.0f ? " (метод Гаусса-Зейделя)" : "");
        print_result(title, r, x, eps, k_max);
        char name[32];
        std::snprintf(name, sizeof name, "relaxation-%g", static_cast<double>(w));
        write_history(name, r);
        save("relaxation", w, r);
    }

    if (!quick) {
        // Число итераций метода релаксации в зависимости от w (0 < w < 2)
        std::printf("=== Число итераций в зависимости от w ===\n\n");
        std::ofstream out("results/iterations-vs-omega.csv");
        out << "omega,converged,diverged,iterations,error_inf\n";
        int best_it = k_max + 1;
        double best_w = 0;
        for (int t = 1; t <= 39; ++t) {
            const real w = 0.05f * static_cast<real>(t);
            const IterationResult r = relaxation(A, f, x, w, eps, k_max);
            char buf[100];
            std::snprintf(buf, sizeof buf, "%.2f,%d,%d,%d,%.6e\n", static_cast<double>(w), r.converged ? 1 : 0,
                          r.diverged ? 1 : 0, r.iterations, static_cast<double>(diff_inf(r.x, x)));
            out << buf;
            if (r.diverged)
                std::printf("  w = %.2f  расходится (остановлен на итерации %d)\n", static_cast<double>(w), r.iterations);
            else
                std::printf("  w = %.2f  %s %4d  ошибка %.2e\n", static_cast<double>(w),
                            r.converged ? "итераций" : "k_max   ", r.iterations, static_cast<double>(diff_inf(r.x, x)));
            if (r.converged && r.iterations < best_it) { best_it = r.iterations; best_w = w; }
        }
        std::printf("\nНаименьшее число итераций: %d при w = %.2f\n\n", best_it, best_w);

        // Устойчивость вывода к выбору матрицы: те же методы на 20 других случайных матрицах
        std::printf("=== Другие случайные матрицы (n = %zu, 20 штук) ===\n\n", n);
        std::ofstream o2("results/other-matrices.csv");
        o2 << "seed,jacobi,relax_0.5,relax_1,relax_1.5\n";
        for (unsigned s = 1; s <= 20; ++s) {
            const Matrix B = task_matrix(n, s);
            const Vector fb = multiply(B, x);
            const IterationResult j = jacobi(B, fb, x, eps, k_max);
            const IterationResult r05 = relaxation(B, fb, x, 0.5f, eps, k_max);
            const IterationResult r1 = relaxation(B, fb, x, 1.0f, eps, k_max);
            const IterationResult r15 = relaxation(B, fb, x, 1.5f, eps, k_max);
            // число итераций; -1 — не сошёлся за k_max, -2 — расходится
            auto it = [](const IterationResult& r) { return r.converged ? r.iterations : (r.diverged ? -2 : -1); };
            o2 << s << "," << it(j) << "," << it(r05) << "," << it(r1) << "," << it(r15) << "\n";
            std::printf("  матрица %2u: Якоби %4d, w=0.5 %4d, w=1 %4d, w=1.5 %4d  (-1 — не сошёлся за k_max, -2 — расходится)\n", s,
                        it(j), it(r05), it(r1), it(r15));
        }
        std::printf("\n");
    }
    std::printf("Готово. Результаты сохранены в results/\n");
    return 0;
}
