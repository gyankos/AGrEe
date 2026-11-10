// rl_fit: solves one ReHLine problem read from binary files (prefix.meta, .X (triplets), .UV, .STT, .A) with the real rehline.h (single header, Eigen only); writes prefix.beta (float64).
#include <cstdio>
#include <fstream>
#include <vector>
#include <Eigen/Core>
#include <Eigen/SparseCore>
#include "rehline.h"
using namespace Eigen;
static std::vector<double> rd(const std::string& p, size_t n) { std::vector<double> v(n); std::ifstream f(p, std::ios::binary); f.read(reinterpret_cast<char*>(v.data()), n * 8); if (!f) { std::fprintf(stderr, "short read %s\n", p.c_str()); std::exit(2); } return v; }
int main(int argc, char** argv) {
    const std::string P = argv[1]; long n, d, L, H, K, nz, maxit; double tol;
    { std::ifstream m(P + ".meta"); m >> n >> d >> L >> H >> K >> nz >> maxit >> tol; }
    std::vector<Triplet<double>> tr; tr.reserve(nz);
    { std::vector<double> t = rd(P + ".X", nz * 3); for (long k = 0; k < nz; ++k) tr.emplace_back((int)t[3 * k], (int)t[3 * k + 1], t[3 * k + 2]); }
    SparseMatrix<double, RowMajor> X(n, d); X.setFromTriplets(tr.begin(), tr.end());
    auto mat = [&](const std::string& s, long r, long c) { std::vector<double> v = rd(P + s, r * c); return Matrix<double, Dynamic, Dynamic, RowMajor>(Map<Matrix<double, Dynamic, Dynamic, RowMajor>>(v.data(), r, c)); };
    MatrixXd U = L ? MatrixXd(mat(".U", L, n)) : MatrixXd(0, n), V = L ? MatrixXd(mat(".V", L, n)) : MatrixXd(0, n);
    MatrixXd S = H ? MatrixXd(mat(".S", H, n)) : MatrixXd(0, n), T = H ? MatrixXd(mat(".T", H, n)) : MatrixXd(0, n), Tau = H ? MatrixXd(mat(".Tau", H, n)) : MatrixXd(0, n);
    MatrixXd A = mat(".A", K, d); std::vector<double> bb = rd(P + ".b", K); VectorXd b = Map<VectorXd>(bb.data(), K);
    rehline::ReHLineResult<MatrixXd, int> res;
    rehline::rehline_solver(res, X, A, b, U, V, S, T, Tau, (int)maxit, tol, 1, 0);
    std::ofstream o(P + ".beta", std::ios::binary); o.write(reinterpret_cast<const char*>(res.beta.data()), d * 8);
    std::printf("%d\n", res.niter);
}
