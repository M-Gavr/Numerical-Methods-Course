// Лабораторная работа 5. Решение СЛАУ методом прогонки.
//
// Система Ay = f вида (1) лекции «Метод прогонки» (N+1 уравнений, неизвестные y_0..y_N):
//      c_0 y_0 - b_0 y_1                     = f_0,
//     -a_i y_{i-1} + c_i y_i - b_i y_{i+1}  = f_i,   i = 1, ..., N-1,
//     -a_N y_{N-1} + c_N y_N                = f_N.
//
// Матрица из условия (m — номер в списке группы, k — номер группы):
//     строка 0:  m, m-1
//     строка i:  -k, m+k+i-1, m+i-1        (1 <= i <= N-1)
//     строка N:  -k, m+k+N-1
// В обозначениях (1): a_i = k, c_0 = m, c_i = m+k+i-1, b_0 = -(m-1), b_i = -(m+i-1).
// Точное решение y = (1, 2, ..., N+1), правая часть f = Ay. Тип данных — float.
//
// Решение — методом правой прогонки (формулы (5), (6) лекции). Для сравнения
// та же система решается методом Гаусса для плотной матрицы (лабораторная 3).
//
// Сборка:  g++ -std=c++17 -O3 -march=native -o build/lab5 lab-05-tridiagonal.cpp
// Запуск:  ./build/lab5                       — основной расчёт (N+1 = 2000, m = 5, k = 3) и доп. эксперименты
//          ./build/lab5 --quick               — только основной расчёт
//          ./build/lab5 --size S --m M --k K  — другие параметры (S = N+1 — порядок матрицы)

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

// ---------------------------------------------------------------------------
// Трёхдиагональная система в обозначениях (1)
// ---------------------------------------------------------------------------

// Коэффициенты хранятся в массивах длины N+1 с индексами 0..N, как в формулах
// лекции. Элементы a[0] и b[N] не используются (в системе (1) их нет).
template <class T>
struct Tridiagonal {
    std::size_t N = 0;  // индекс последнего неизвестного; порядок матрицы N+1
    std::vector<T> a, b, c;
};

// Матрица из условия в типе T.
template <class T>
Tridiagonal<T> task_matrix(std::size_t size, double m, double k) {
    Tridiagonal<T> A;
    A.N = size - 1;
    const std::size_t N = A.N;
    A.a.assign(N + 1, T(0));
    A.b.assign(N + 1, T(0));
    A.c.assign(N + 1, T(0));
    A.c[0] = static_cast<T>(m);
    A.b[0] = static_cast<T>(-(m - 1));  // элемент над диагональю равен -b_0 = m-1
    for (std::size_t i = 1; i <= N; ++i) {
        const double di = static_cast<double>(i);
        A.a[i] = static_cast<T>(k);              // элемент под диагональю равен -a_i = -k
        A.c[i] = static_cast<T>(m + k + di - 1);
        if (i < N) A.b[i] = static_cast<T>(-(m + di - 1));  // над диагональю -b_i = m+i-1
    }
    return A;
}

// Точное решение y = (1, 2, ..., N+1).
std::vector<double> exact_solution(std::size_t size) {
    std::vector<double> y(size);
    for (std::size_t i = 0; i < size; ++i) y[i] = static_cast<double>(i + 1);
    return y;
}

// f = Ay. Вычисляется в double по точным (целым) коэффициентам и затем
// округляется к типу T: так правая часть содержит только неизбежную ошибку
// представления в типе T.
template <class T>
std::vector<T> right_hand_side(const Tridiagonal<double>& A, const std::vector<double>& y) {
    const std::size_t N = A.N;
    std::vector<T> f(N + 1);
    for (std::size_t i = 0; i <= N; ++i) {
        double s = A.c[i] * y[i];
        if (i > 0) s -= A.a[i] * y[i - 1];
        if (i < N) s -= A.b[i] * y[i + 1];
        f[i] = static_cast<T>(s);
    }
    return f;
}

// ---------------------------------------------------------------------------
// Метод правой прогонки — формулы (5), (6) лекции
//
// Прямая прогонка (вычисление прогоночных коэффициентов):
//     alpha_1 = b_0 / c_0,   beta_1 = f_0 / c_0,
//     alpha_{i+1} = b_i / (c_i - a_i alpha_i),
//     beta_{i+1}  = (f_i + a_i beta_i) / (c_i - a_i alpha_i),   i = 1, ..., N-1,
//     beta_{N+1}  = (f_N + a_N beta_N) / (c_N - a_N alpha_N).
// Обратная прогонка:
//     y_N = beta_{N+1},   y_i = alpha_{i+1} y_{i+1} + beta_{i+1},   i = N-1, ..., 0.
//
// Знаменатель c_i - a_i alpha_i вычисляется один раз, а пара делений на него
// заменена одним делением (вычислением обратного числа) и двумя умножениями.
// ---------------------------------------------------------------------------

template <class T>
struct SweepInfo {
    double max_abs_alpha = 0.0;            // max |alpha_i| — условие устойчивости |alpha_i| <= 1
    double min_denominator_margin = 1e300; // min (|c_i - a_i alpha_i| - |b_i|) — оценка (11) лекции
};

template <class T>
std::vector<T> sweep(const Tridiagonal<T>& A, const std::vector<T>& f, SweepInfo<T>* info = nullptr) {
    const std::size_t N = A.N;
    std::vector<T> alpha(N + 2), beta(N + 2);  // используются индексы 1..N+1
    std::vector<T> y(N + 1);

    // Прямая прогонка
    if (A.c[0] == T(0)) throw std::runtime_error("c_0 = 0");
    alpha[1] = A.b[0] / A.c[0];
    beta[1] = f[0] / A.c[0];
    for (std::size_t i = 1; i < N; ++i) {
        const T denom = A.c[i] - A.a[i] * alpha[i];
        if (denom == T(0)) throw std::runtime_error("c_i - a_i alpha_i = 0 при i = " + std::to_string(i));
        const T inv = T(1) / denom;
        alpha[i + 1] = A.b[i] * inv;
        beta[i + 1] = (f[i] + A.a[i] * beta[i]) * inv;
    }
    const T denom_N = A.c[N] - A.a[N] * alpha[N];
    if (denom_N == T(0)) throw std::runtime_error("c_N - a_N alpha_N = 0");
    beta[N + 1] = (f[N] + A.a[N] * beta[N]) / denom_N;

    // Обратная прогонка
    y[N] = beta[N + 1];
    for (std::size_t i = N; i-- > 0;) y[i] = alpha[i + 1] * y[i + 1] + beta[i + 1];

    if (info) {
        for (std::size_t i = 1; i <= N; ++i)
            info->max_abs_alpha = std::max(info->max_abs_alpha, std::fabs(static_cast<double>(alpha[i])));
        for (std::size_t i = 1; i < N; ++i) {
            const double d = std::fabs(static_cast<double>(A.c[i]) - static_cast<double>(A.a[i]) * alpha[i]);
            info->min_denominator_margin = std::min(info->min_denominator_margin, d - std::fabs(static_cast<double>(A.b[i])));
        }
    }
    return y;
}

// ---------------------------------------------------------------------------
// Метод Гаусса без выбора ведущего элемента для плотной матрицы (лаб. 3) —
// «общий случай», с которым сравнивается время прогонки. Матрица хранится
// полностью, нули тоже участвуют в вычислениях.
// ---------------------------------------------------------------------------
template <class T>
std::vector<T> gauss_dense(const Tridiagonal<T>& A, std::vector<T> f) {
    const std::size_t n = A.N + 1;
    std::vector<T> M(n * n, T(0));  // M[i*n + j], индексы 0..n-1
    for (std::size_t i = 0; i < n; ++i) {
        M[i * n + i] = A.c[i];
        if (i > 0) M[i * n + i - 1] = -A.a[i];
        if (i + 1 < n) M[i * n + i + 1] = -A.b[i];
    }
    for (std::size_t k = 0; k + 1 < n; ++k) {
        const T* m_k = &M[k * n];
        for (std::size_t i = k + 1; i < n; ++i) {
            T* m_i = &M[i * n];
            const T l = m_i[k] / m_k[k];                                    // (6)
            f[i] -= l * f[k];                                               // (7)
            for (std::size_t j = k + 1; j < n; ++j) m_i[j] -= l * m_k[j];   // (8)
        }
    }
    std::vector<T> y(n);
    for (std::size_t i = n; i-- > 0;) {                                     // (9)
        T s = f[i];
        for (std::size_t j = i + 1; j < n; ++j) s -= M[i * n + j] * y[j];
        y[i] = s / M[i * n + i];
    }
    return y;
}

// ---------------------------------------------------------------------------
// Погрешность и время
// ---------------------------------------------------------------------------

struct Errors {
    double rel_2, rel_inf;  // ||y - y*|| / ||y|| в нормах 2 и inf
    double residual_inf;    // ||f - Ay*||_inf / ||f||_inf (f = Ay — точная правая часть)
};

template <class T>
Errors errors(const Tridiagonal<double>& A, const std::vector<double>& y, const std::vector<T>& ys) {
    const std::size_t N = A.N;
    long double e2 = 0, y2 = 0;
    double einf = 0, yinf = 0, rinf = 0, finf = 0;
    for (std::size_t i = 0; i <= N; ++i) {
        const double e = y[i] - static_cast<double>(ys[i]);
        e2 += static_cast<long double>(e) * e;
        y2 += static_cast<long double>(y[i]) * y[i];
        einf = std::max(einf, std::fabs(e));
        yinf = std::max(yinf, std::fabs(y[i]));
        // r_i = f_i - (A y*)_i, где f = Ay точно
        double r = A.c[i] * e;
        if (i > 0) r -= A.a[i] * (y[i - 1] - static_cast<double>(ys[i - 1]));
        if (i < N) r -= A.b[i] * (y[i + 1] - static_cast<double>(ys[i + 1]));
        rinf = std::max(rinf, std::fabs(r));
        double fi = A.c[i] * y[i];
        if (i > 0) fi -= A.a[i] * y[i - 1];
        if (i < N) fi -= A.b[i] * y[i + 1];
        finf = std::max(finf, std::fabs(fi));
    }
    return {static_cast<double>(std::sqrt(e2 / y2)), einf / yinf, rinf / finf};
}

// Среднее время одного вызова f(). Прогонка для N = 2000 занимает микросекунды,
// поэтому функция вызывается многократно, пока суммарное время не превысит
// min_total секунд, и время делится на число вызовов. Повторяется 5 раз, берётся медиана.
template <class F>
double time_per_call(F&& f, double min_total = 0.2) {
    using clock = std::chrono::steady_clock;
    std::vector<double> samples;
    for (int rep = 0; rep < 5; ++rep) {
        std::size_t calls = 0;
        const auto start = clock::now();
        double elapsed = 0.0;
        do {
            f();
            ++calls;
            elapsed = std::chrono::duration<double>(clock::now() - start).count();
        } while (elapsed < min_total);
        samples.push_back(elapsed / static_cast<double>(calls));
        if (elapsed > 3.0) break;  // долгие вызовы (метод Гаусса) — без лишних повторов
    }
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

// Не даёт компилятору выбросить «бесполезные» вызовы при многократном замере.
template <class T>
void keep(const std::vector<T>& v) {
    asm volatile("" : : "g"(v.data()) : "memory");
}

// ---------------------------------------------------------------------------
// Эксперименты
// ---------------------------------------------------------------------------

void main_experiment(std::size_t size, double m, double k) {
    std::printf("=== Основной расчёт: N+1 = %zu, m = %g, k = %g, тип float ===\n\n", size, m, k);
    const Tridiagonal<double> Ad = task_matrix<double>(size, m, k);
    const Tridiagonal<float> Af = task_matrix<float>(size, m, k);
    const std::vector<double> y = exact_solution(size);
    const std::vector<float> f = right_hand_side<float>(Ad, y);

    // Прогонка в float
    SweepInfo<float> info;
    const std::vector<float> ys = sweep(Af, f, &info);
    const Errors e = errors(Ad, y, ys);
    const double t_sweep = time_per_call([&] { keep(sweep(Af, f)); });

    std::printf("Метод прогонки (float)\n  Первые 5 координат y*:\n");
    for (std::size_t i = 0; i < 5; ++i)
        std::printf("    y*[%zu] = %.9g   (точное %g, отклонение %.3e)\n", i + 1, static_cast<double>(ys[i]), y[i],
                    static_cast<double>(ys[i]) - y[i]);
    std::printf("  ||y - y*||_2   / ||y||_2   = %.6e\n", e.rel_2);
    std::printf("  ||y - y*||_inf / ||y||_inf = %.6e\n", e.rel_inf);
    std::printf("  ||f - Ay*||_inf / ||f||_inf = %.6e\n", e.residual_inf);
    std::printf("  max |alpha_i| = %.9f  (<= 1 — прогонка устойчива)\n", info.max_abs_alpha);
    std::printf("  min (|c_i - a_i alpha_i| - |b_i|) = %.6e  (>= 0 — оценка (11) лекции)\n", info.min_denominator_margin);
    std::printf("  Время одного решения = %.3f мкс\n\n", t_sweep * 1e6);

    // Та же прогонка в double — для сравнения точности
    const std::vector<double> fd = right_hand_side<double>(Ad, y);
    const std::vector<double> yd = sweep(Ad, fd);
    const Errors ed = errors(Ad, y, yd);
    const double t_sweep_d = time_per_call([&] { keep(sweep(Ad, fd)); });
    std::printf("Метод прогонки (double, для сравнения)\n");
    std::printf("  ||y - y*||_2 / ||y||_2 = %.6e,  ||y - y*||_inf / ||y||_inf = %.6e,  время %.3f мкс\n\n",
                ed.rel_2, ed.rel_inf, t_sweep_d * 1e6);

    // Метод Гаусса для плотной матрицы (float) — «общий случай»
    std::vector<float> yg;
    const double t_gauss = time_per_call([&] { yg = gauss_dense(Af, f); keep(yg); }, 1.0);
    const Errors eg = errors(Ad, y, yg);
    std::printf("Метод Гаусса для плотной матрицы (float, лаб. 3)\n");
    std::printf("  ||y - y*||_2 / ||y||_2 = %.6e,  ||y - y*||_inf / ||y||_inf = %.6e\n", eg.rel_2, eg.rel_inf);
    std::printf("  Время = %.3f с\n\n", t_gauss);
    std::printf("Отношение времени: Гаусс / прогонка = %.0f\n\n", t_gauss / t_sweep);

    std::ofstream out("results/main.csv");
    out << "method,type,y1,y2,y3,y4,y5,rel_err_2,rel_err_inf,rel_residual_inf,time_s,max_abs_alpha\n";
    char buf[400];
    std::snprintf(buf, sizeof buf, "sweep,float,%.9g,%.9g,%.9g,%.9g,%.9g,%.6e,%.6e,%.6e,%.6e,%.9f\n",
                  ys[0], ys[1], ys[2], ys[3], ys[4], e.rel_2, e.rel_inf, e.residual_inf, t_sweep, info.max_abs_alpha);
    out << buf;
    std::snprintf(buf, sizeof buf, "sweep,double,%.17g,%.17g,%.17g,%.17g,%.17g,%.6e,%.6e,%.6e,%.6e,\n",
                  yd[0], yd[1], yd[2], yd[3], yd[4], ed.rel_2, ed.rel_inf, ed.residual_inf, t_sweep_d);
    out << buf;
    std::snprintf(buf, sizeof buf, "gauss,float,%.9g,%.9g,%.9g,%.9g,%.9g,%.6e,%.6e,%.6e,%.6e,\n",
                  yg[0], yg[1], yg[2], yg[3], yg[4], eg.rel_2, eg.rel_inf, eg.residual_inf, t_gauss);
    out << buf;
}

// Погрешность и время прогонки в зависимости от порядка N+1 (float и double),
// время метода Гаусса — до N+1 = 2000.
void size_experiment(double m, double k) {
    std::printf("=== Зависимость от порядка N+1 ===\n\n");
    std::ofstream out("results/vs-size.csv");
    out << "size,err2_float,errinf_float,err2_double,errinf_double,t_sweep_float_s,t_sweep_double_s,t_gauss_float_s\n";
    for (std::size_t size : {10, 30, 100, 300, 1000, 2000, 3000, 10000, 30000, 100000, 300000, 1000000, 3000000, 10000000}) {
        const Tridiagonal<double> Ad = task_matrix<double>(size, m, k);
        const Tridiagonal<float> Af = task_matrix<float>(size, m, k);
        const std::vector<double> y = exact_solution(size);
        const std::vector<float> f = right_hand_side<float>(Ad, y);
        const std::vector<double> fd = right_hand_side<double>(Ad, y);
        const Errors ef = errors(Ad, y, sweep(Af, f));
        const Errors ed = errors(Ad, y, sweep(Ad, fd));
        const double tf = time_per_call([&] { keep(sweep(Af, f)); });
        const double td = time_per_call([&] { keep(sweep(Ad, fd)); });
        double tg = NAN;
        if (size <= 2000) tg = time_per_call([&] { keep(gauss_dense(Af, f)); }, 0.3);
        char buf[300];
        std::snprintf(buf, sizeof buf, "%zu,%.6e,%.6e,%.6e,%.6e,%.6e,%.6e,%.6e\n", size, ef.rel_2, ef.rel_inf,
                      ed.rel_2, ed.rel_inf, tf, td, tg);
        out << buf;
        std::printf("  N+1 = %8zu  float: погрешность %.3e, %10.3f мкс   double: %.3e, %10.3f мкс", size, ef.rel_2,
                    tf * 1e6, ed.rel_2, td * 1e6);
        if (size <= 2000) std::printf("   Гаусс: %.4f с", tg);
        std::printf("\n");
        std::fflush(stdout);
    }
    std::printf("\n");
}

// Самопроверка: система 3×3, решённая вручную, и совпадение прогонки с методом Гаусса.
void self_test() {
    // 2y0 - y1 = 1, -y0 + 2y1 - y2 = 0, -y1 + 2y2 = 1  =>  y = (1, 1, 1)
    Tridiagonal<double> A;
    A.N = 2;
    A.a = {0, 1, 1};
    A.b = {1, 1, 0};
    A.c = {2, 2, 2};
    const std::vector<double> y = sweep(A, std::vector<double>{1, 0, 1});
    bool ok = std::fabs(y[0] - 1) < 1e-15 && std::fabs(y[1] - 1) < 1e-15 && std::fabs(y[2] - 1) < 1e-15;

    for (std::size_t size : {2, 3, 10, 200}) {
        const Tridiagonal<double> B = task_matrix<double>(size, 5, 3);
        const std::vector<double> ye = exact_solution(size);
        const std::vector<double> f = right_hand_side<double>(B, ye);
        const std::vector<double> y1 = sweep(B, f), y2 = gauss_dense(B, f);
        for (std::size_t i = 0; i < size; ++i)
            ok = ok && std::fabs(y1[i] - ye[i]) < 1e-9 * ye[i] && std::fabs(y2[i] - ye[i]) < 1e-9 * ye[i];
        // Матрица из условия: c_0 = m, нижние элементы -k, верхние m-1, m, ...
        ok = ok && B.c[0] == 5 && B.b[0] == -4 && (size < 3 || (B.a[1] == 3 && B.c[1] == 8 && B.b[1] == -5 && B.c[2] == 9));
    }
    if (!ok) { std::fprintf(stderr, "Самопроверка не пройдена\n"); std::exit(1); }
    std::printf("Самопроверка пройдена\n\n");
}

int main(int argc, char** argv) {
    std::size_t size = 2000;  // N+1 — порядок матрицы
    double m = 5;             // номер в списке студенческой группы
    double k = 3;             // номер студенческой группы
    bool quick = false;

    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--quick")) quick = true;
        else if (!std::strcmp(argv[i], "--size") && i + 1 < argc) size = std::strtoul(argv[++i], nullptr, 10);
        else if (!std::strcmp(argv[i], "--m") && i + 1 < argc) m = std::atof(argv[++i]);
        else if (!std::strcmp(argv[i], "--k") && i + 1 < argc) k = std::atof(argv[++i]);
        else {
            std::fprintf(stderr, "Использование: %s [--quick] [--size N+1] [--m M] [--k K]\n", argv[0]);
            return 2;
        }
    }

    std::filesystem::create_directories("results");
    self_test();
    main_experiment(size, m, k);
    if (!quick) size_experiment(m, k);
    std::printf("Готово. Результаты сохранены в results/\n");
    return 0;
}
