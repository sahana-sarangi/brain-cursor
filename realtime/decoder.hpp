#pragma once
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

struct Matrix {
    int rows = 0;
    int cols = 0;
    std::vector<double> data;

    Matrix() = default;
    Matrix(int r, int c) : rows(r), cols(c), data(static_cast<size_t>(r) * c) {}

    double& operator()(int r, int c) { return data[static_cast<size_t>(r) * cols + c]; }
    double operator()(int r, int c) const { return data[static_cast<size_t>(r) * cols + c]; }
};

inline Matrix read_matrix(std::istream& in, int rows, int cols) {
    Matrix m(rows, cols);
    for (double& v : m.data)
        if (!(in >> v)) throw std::runtime_error("file is missing or too short");
    return m;
}

inline Matrix read_file(const std::string& path) {
    std::ifstream in(path);
    int rows, cols;
    if (!(in >> rows >> cols)) throw std::runtime_error("can't read " + path);
    return read_matrix(in, rows, cols);
}

class Decoder {
public:
    explicit Decoder(const std::string& path) {
        std::ifstream in(path);
        if (!(in >> n_ >> m_)) throw std::runtime_error("can't read " + path);
        M_ = read_matrix(in, n_, n_);
        K_ = read_matrix(in, n_, m_);
        count_mean_ = read_matrix(in, 1, m_).data;
        state_mean_ = read_matrix(in, 1, n_).data;
        x_.assign(n_, 0.0);
        next_.assign(n_, 0.0);
    }

    int states() const { return n_; }
    int electrodes() const { return m_; }

    void step(const double* counts, double* out) {
        
        for (int i = 0; i < n_; i++) {
            double sum = 0;
            for (int j = 0; j < n_; j++) {
                sum += M_(i, j) * x_[j];
            }
            for (int k = 0; k < m_; k++) {
                sum += K_(i, k) * (counts[k] - count_mean_[k]);
            }
            next_[i] = sum;
        }
        x_.swap(next_);
        for (int a = 0; a < n_; a++) {
            out[a] = x_[a] + state_mean_[a];
        }
    }

private:
    int n_ = 0;
    int m_ = 0;
    Matrix M_;
    Matrix K_;
    std::vector<double> count_mean_;
    std::vector<double> state_mean_;
    std::vector<double> x_;
    std::vector<double> next_;
};