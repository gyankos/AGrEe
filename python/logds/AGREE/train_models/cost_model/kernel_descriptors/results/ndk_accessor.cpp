struct Tensor4 { float* p; long s[4]; float& operator()(long a, long b, long c, long d) { return p[a * s[0] + b * s[1] + c * s[2] + d * s[3]]; } };
// y(i,j,k) = sum_r X(i,j,k,r) via accessor call, and via chained brackets on a 2-D view
void acc_reduce(Tensor4 X, Tensor4 Y, long E0, long E1, long E2, long ER) {
    for (long i = 0; i < E0; ++i) for (long j = 0; j < E1; ++j) for (long k = 0; k < E2; ++k) { float s = 0.f; for (long r = 0; r < ER; ++r) s += X(i, j, k, r); Y(i, j, k, 0) = s; }
}
void chain2(const float* W, float* y, long N, long M) { for (long i = 0; i < N; ++i) for (long j = 0; j < M; ++j) y[i] += W[i][j]; }
