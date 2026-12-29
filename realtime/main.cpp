#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <exception>
#include <vector>

#include "decoder.hpp"

int main() {
    try {
        Decoder decoder("model.txt");
        const Matrix counts = read_file("counts.txt");
        const Matrix expected = read_file("expected.txt");
        if (counts.cols != decoder.electrodes() || expected.cols != decoder.states() ||
            counts.rows != expected.rows || counts.rows == 0)
            throw std::runtime_error("files don't match, run export_model.py again");

        using Clock = std::chrono::steady_clock;
        std::vector<double> out(decoder.states());
        std::vector<double> micros(counts.rows);
        double worst = 0;
        int first_bad = -1;

        for (int i = 0; i < counts.rows; ++i) {
            const auto start = Clock::now();
            decoder.step(&counts.data[static_cast<size_t>(i) * counts.cols], out.data());
            micros[i] = std::chrono::duration<double, std::micro>(Clock::now() - start).count();

            for (int j = 0; j < expected.cols; ++j) {
                const double error = std::abs(out[j] - expected(i, j));
                if (!(error < 1e-6) && first_bad < 0) first_bad = i;
                if (!(error <= worst)) worst = error;
            }
        }

        if (first_bad >= 0) {
            std::printf("WRONG: first differs from Python at slice %d (largest error %g)\n",
                        first_bad, worst);
            return 1;
        }
        std::sort(micros.begin(), micros.end());
        std::printf("MATCHES PYTHON on all %d slices (largest error %.1e)\n", counts.rows, worst);
        std::printf("time per slice: median %.2f us, 99th percentile %.2f us, slowest %.2f us\n",
                    micros[micros.size() / 2], micros[micros.size() * 99 / 100], micros.back());
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}