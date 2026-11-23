// dense n-D sum reduction with runtime extents/strides: y[i*t0+j*t1+k*t2] = sum_r X[i*s0+j*s1+k*s2+r*sr]
void reduce4(const float* X, float* y, long E0, long E1, long E2, long ER, long s0, long s1, long s2, long sr, long t0, long t1, long t2) {
    for (long i = 0; i < E0; ++i)
        for (long j = 0; j < E1; ++j)
            for (long k = 0; k < E2; ++k) {
                float s = 0.f;
                for (long r = 0; r < ER; ++r) s += X[i * s0 + j * s1 + k * s2 + r * sr];
                y[i * t0 + j * t1 + k * t2] = s;
            }
}
