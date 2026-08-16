#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
#include <algorithm>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace py = pybind11;

#ifdef VPSH_WITH_CUDA
extern "C" int vpsh_cuda_device_count();
extern "C" int vpsh_rs_cuda(const float*, const float*, const float*, const float*, float*, std::int64_t, char*, std::size_t);
extern "C" int vpsh_ridge_cuda(const float*, const float*, int, int, float, float*, char*, std::size_t);
#endif

static inline bool vpsh_isfinite(float x) { return std::isfinite(x); }

py::dict backend_info() {
    py::dict d;
#ifdef VPSH_WITH_CUDA
    d["cuda_compiled"] = true;
    int n = vpsh_cuda_device_count();
    d["cuda_available"] = n > 0;
    d["cuda_device_count"] = n;
#else
    d["cuda_compiled"] = false;
    d["cuda_available"] = false;
    d["cuda_device_count"] = 0;
#endif
#ifdef _OPENMP
    d["openmp"] = true;
    d["openmp_max_threads"] = omp_get_max_threads();
#else
    d["openmp"] = false;
    d["openmp_max_threads"] = 1;
#endif
    return d;
}

py::array_t<float> rogers_satchell(
    py::array_t<float, py::array::c_style | py::array::forcecast> open,
    py::array_t<float, py::array::c_style | py::array::forcecast> high,
    py::array_t<float, py::array::c_style | py::array::forcecast> low,
    py::array_t<float, py::array::c_style | py::array::forcecast> close,
    bool prefer_cuda = true) {

    if (open.size() != high.size() || open.size() != low.size() || open.size() != close.size())
        throw std::invalid_argument("OHLC arrays must have identical size");
    if (open.ndim() != high.ndim() || open.ndim() != low.ndim() || open.ndim() != close.ndim())
        throw std::invalid_argument("OHLC arrays must have identical rank");

    std::vector<py::ssize_t> shape(open.ndim());
    for (int k = 0; k < open.ndim(); ++k) shape[k] = open.shape(k);
    py::array_t<float> out(shape);

#ifdef VPSH_WITH_CUDA
    if (prefer_cuda && vpsh_cuda_device_count() > 0) {
        char err[1024] = {0};
        int rc = vpsh_rs_cuda(open.data(), high.data(), low.data(), close.data(), out.mutable_data(),
                              static_cast<std::int64_t>(open.size()), err, sizeof(err));
        if (rc == 0) return out;
        throw std::runtime_error(std::string("CUDA Rogers-Satchell failed: ") + err);
    }
#endif

    const auto n = static_cast<std::int64_t>(open.size());
    const float* o = open.data();
    const float* h = high.data();
    const float* l = low.data();
    const float* c = close.data();
    float* y = out.mutable_data();
    const float nan = std::numeric_limits<float>::quiet_NaN();

    #pragma omp parallel for schedule(static) if(n > 100000)
    for (std::int64_t i = 0; i < n; ++i) {
        if (!(o[i] > 0.f && h[i] > 0.f && l[i] > 0.f && c[i] > 0.f) ||
            !vpsh_isfinite(o[i]) || !vpsh_isfinite(h[i]) || !vpsh_isfinite(l[i]) || !vpsh_isfinite(c[i])) {
            y[i] = nan;
            continue;
        }
        const float a = std::log(h[i] / o[i]);
        const float b = std::log(h[i] / c[i]);
        const float d = std::log(l[i] / o[i]);
        const float e = std::log(l[i] / c[i]);
        const float rs = a * b + d * e;
        y[i] = std::sqrt(std::max(rs, 0.f));
    }
    return out;
}

py::array_t<float> rolling_market_residuals(
    py::array_t<float, py::array::c_style | py::array::forcecast> values,
    py::array_t<float, py::array::c_style | py::array::forcecast> market,
    int window,
    int min_obs,
    float ridge = 1e-6f) {

    if (values.ndim() != 2) throw std::invalid_argument("values must be T x N");
    if (market.ndim() != 1 || market.shape(0) != values.shape(0))
        throw std::invalid_argument("market must have length T");
    if (window < 2 || min_obs < 2 || min_obs > window) throw std::invalid_argument("invalid window/min_obs");

    const int T = static_cast<int>(values.shape(0));
    const int N = static_cast<int>(values.shape(1));
    py::array_t<float> out({T, N});
    float* r = out.mutable_data();
    const float* v = values.data();
    const float* m = market.data();
    std::fill(r, r + static_cast<std::int64_t>(T) * N, std::numeric_limits<float>::quiet_NaN());

    #pragma omp parallel for schedule(static)
    for (int j = 0; j < N; ++j) {
        std::vector<double> pc(T + 1, 0.0), pm(T + 1, 0.0), pv(T + 1, 0.0), pmm(T + 1, 0.0), pmv(T + 1, 0.0);
        for (int t = 0; t < T; ++t) {
            pc[t + 1] = pc[t]; pm[t + 1] = pm[t]; pv[t + 1] = pv[t]; pmm[t + 1] = pmm[t]; pmv[t + 1] = pmv[t];
            const float mt = m[t], vt = v[static_cast<std::int64_t>(t) * N + j];
            if (vpsh_isfinite(mt) && vpsh_isfinite(vt)) {
                pc[t + 1] += 1.0;
                pm[t + 1] += mt;
                pv[t + 1] += vt;
                pmm[t + 1] += static_cast<double>(mt) * mt;
                pmv[t + 1] += static_cast<double>(mt) * vt;
            }
        }
        for (int t = 0; t < T; ++t) {
            const float mt = m[t], vt = v[static_cast<std::int64_t>(t) * N + j];
            if (!vpsh_isfinite(mt) || !vpsh_isfinite(vt)) continue;
            const int lo = std::max(0, t - window), hi = t; // strictly past only
            const double n = pc[hi] - pc[lo];
            if (n < min_obs) continue;
            const double sm = pm[hi] - pm[lo], sv = pv[hi] - pv[lo];
            const double smm = pmm[hi] - pmm[lo], smv = pmv[hi] - pmv[lo];
            const double mean_m = sm / n, mean_v = sv / n;
            const double var_m = std::max(smm - sm * sm / n, 0.0);
            const double cov_mv = smv - sm * sv / n;
            const double beta = cov_mv / (var_m + ridge * n);
            const double alpha = mean_v - beta * mean_m;
            r[static_cast<std::int64_t>(t) * N + j] = static_cast<float>(vt - (alpha + beta * mt));
        }
    }
    return out;
}

py::array_t<float> rolling_standardize(
    py::array_t<float, py::array::c_style | py::array::forcecast> values,
    int window,
    int min_obs,
    float clip = 8.f,
    float eps = 1e-6f) {

    if (values.ndim() != 2) throw std::invalid_argument("values must be T x N");
    const int T = static_cast<int>(values.shape(0));
    const int N = static_cast<int>(values.shape(1));
    py::array_t<float> out({T, N});
    float* z = out.mutable_data();
    const float* x = values.data();
    std::fill(z, z + static_cast<std::int64_t>(T) * N, std::numeric_limits<float>::quiet_NaN());

    #pragma omp parallel for schedule(static)
    for (int j = 0; j < N; ++j) {
        std::vector<double> pc(T + 1, 0.0), ps(T + 1, 0.0), pss(T + 1, 0.0);
        for (int t = 0; t < T; ++t) {
            pc[t + 1] = pc[t]; ps[t + 1] = ps[t]; pss[t + 1] = pss[t];
            const float xt = x[static_cast<std::int64_t>(t) * N + j];
            if (vpsh_isfinite(xt)) {
                pc[t + 1] += 1.0; ps[t + 1] += xt; pss[t + 1] += static_cast<double>(xt) * xt;
            }
        }
        for (int t = 0; t < T; ++t) {
            const float xt = x[static_cast<std::int64_t>(t) * N + j];
            if (!vpsh_isfinite(xt)) continue;
            const int lo = std::max(0, t - window), hi = t;
            const double n = pc[hi] - pc[lo];
            if (n < min_obs) continue;
            const double s = ps[hi] - ps[lo], ss = pss[hi] - pss[lo];
            const double mu = s / n;
            const double var = std::max((ss - s * s / n) / std::max(n - 1.0, 1.0), 0.0);
            const double sd = std::sqrt(var + eps * eps);
            double val = (xt - mu) / sd;
            val = std::max(-static_cast<double>(clip), std::min(static_cast<double>(clip), val));
            z[static_cast<std::int64_t>(t) * N + j] = static_cast<float>(val);
        }
    }
    return out;
}

py::array_t<float> ridge_operator(
    py::array_t<float, py::array::c_style | py::array::forcecast> X,
    py::array_t<float, py::array::c_style | py::array::forcecast> Y,
    float lambda) {
    if (X.ndim() != 2 || Y.ndim() != 2 || X.shape(0) != Y.shape(0) || X.shape(1) != Y.shape(1))
        throw std::invalid_argument("X and Y must both be W x N with same shape");
    if (!(lambda > 0.f)) throw std::invalid_argument("lambda must be > 0");
    const int W = static_cast<int>(X.shape(0));
#ifndef VPSH_WITH_CUDA
    (void)W;
#endif
    const int N = static_cast<int>(X.shape(1));
    py::array_t<float> out({N, N});
#ifdef VPSH_WITH_CUDA
    if (vpsh_cuda_device_count() <= 0) throw std::runtime_error("CUDA extension compiled but no CUDA device is available");
    char err[2048] = {0};
    int rc = vpsh_ridge_cuda(X.data(), Y.data(), W, N, lambda, out.mutable_data(), err, sizeof(err));
    if (rc != 0) throw std::runtime_error(std::string("CUDA ridge failed: ") + err);
    return out;
#else
    throw std::runtime_error("ridge_operator requires CUDA; Python/NumPy fallback is available in vpsh.native.ridge_operator");
#endif
}

float frobenius_distance(
    py::array_t<float, py::array::c_style | py::array::forcecast> A,
    py::array_t<float, py::array::c_style | py::array::forcecast> B) {
    if (A.size() != B.size()) throw std::invalid_argument("shape mismatch");
    const float* a = A.data(); const float* b = B.data();
    const std::int64_t n = static_cast<std::int64_t>(A.size());
    double s = 0.0;
    #pragma omp parallel for reduction(+:s) schedule(static) if(n > 100000)
    for (std::int64_t i = 0; i < n; ++i) {
        const double d = static_cast<double>(a[i]) - b[i]; s += d * d;
    }
    return static_cast<float>(std::sqrt(s));
}

PYBIND11_MODULE(_native, m) {
    m.doc() = "Native C++/CUDA kernels for VPSH";
    m.def("backend_info", &backend_info);
    m.def("rogers_satchell", &rogers_satchell, py::arg("open"), py::arg("high"), py::arg("low"), py::arg("close"), py::arg("prefer_cuda") = true);
    m.def("rolling_market_residuals", &rolling_market_residuals, py::arg("values"), py::arg("market"), py::arg("window"), py::arg("min_obs"), py::arg("ridge") = 1e-6f);
    m.def("rolling_standardize", &rolling_standardize, py::arg("values"), py::arg("window"), py::arg("min_obs"), py::arg("clip") = 8.f, py::arg("eps") = 1e-6f);
    m.def("ridge_operator", &ridge_operator, py::arg("X"), py::arg("Y"), py::arg("lambda"));
    m.def("frobenius_distance", &frobenius_distance);
}

