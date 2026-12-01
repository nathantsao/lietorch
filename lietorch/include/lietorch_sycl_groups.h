#ifndef LIETORCH_SYCL_GROUPS_H
#define LIETORCH_SYCL_GROUPS_H

// Eigen-free SO3, RxSO3, SE3, Sim3 for SYCL device code. Mirrors the Eigen headers in include/.
// Layouts match lietorch: quaternion [x,y,z,w], SO3 [q], RxSO3 [q,s], SE3 [t,q], Sim3 [t,q,s].

#include <sycl/sycl.hpp>

namespace lsyc {

constexpr double kEps = 1e-6;
constexpr double kPi = 3.14159265358979323846;

template <typename T>
inline T cst(double x) { return static_cast<T>(x); }

// Fixed-size row-major matrix; vectors are Mat<T,N,1>.
template <typename T, int R, int C = 1>
struct Mat {
    T v[R * C];

    static Mat zero() {
        Mat m;
        for (int i = 0; i < R * C; ++i) m.v[i] = T(0);
        return m;
    }
    static Mat identity() {
        Mat m = zero();
        for (int i = 0; i < R && i < C; ++i) m(i, i) = T(1);
        return m;
    }
    static Mat load(const T* p) {
        Mat m;
        for (int i = 0; i < R * C; ++i) m.v[i] = p[i];
        return m;
    }
    void store(T* p) const {
        for (int i = 0; i < R * C; ++i) p[i] = v[i];
    }

    T& operator()(int i, int j = 0) { return v[i * C + j]; }
    T operator()(int i, int j = 0) const { return v[i * C + j]; }

    Mat operator+(const Mat& o) const {
        Mat m;
        for (int i = 0; i < R * C; ++i) m.v[i] = v[i] + o.v[i];
        return m;
    }
    Mat operator-(const Mat& o) const {
        Mat m;
        for (int i = 0; i < R * C; ++i) m.v[i] = v[i] - o.v[i];
        return m;
    }
    Mat operator-() const {
        Mat m;
        for (int i = 0; i < R * C; ++i) m.v[i] = -v[i];
        return m;
    }
    Mat operator*(T s) const {
        Mat m;
        for (int i = 0; i < R * C; ++i) m.v[i] = v[i] * s;
        return m;
    }
    friend Mat operator*(T s, const Mat& m) { return m * s; }

    template <int C2>
    Mat<T, R, C2> operator*(const Mat<T, C, C2>& o) const {
        Mat<T, R, C2> m;
        for (int i = 0; i < R; ++i)
            for (int j = 0; j < C2; ++j) {
                T s = T(0);
                for (int k = 0; k < C; ++k) s += (*this)(i, k) * o(k, j);
                m(i, j) = s;
            }
        return m;
    }

    Mat<T, C, R> transpose() const {
        Mat<T, C, R> m;
        for (int i = 0; i < R; ++i)
            for (int j = 0; j < C; ++j) m(j, i) = (*this)(i, j);
        return m;
    }

    T squaredNorm() const {
        T s = T(0);
        for (int i = 0; i < R * C; ++i) s += v[i] * v[i];
        return s;
    }
    T norm() const { return sycl::sqrt(squaredNorm()); }

    template <int BR, int BC>
    Mat<T, BR, BC> block(int r0, int c0) const {
        Mat<T, BR, BC> b;
        for (int i = 0; i < BR; ++i)
            for (int j = 0; j < BC; ++j) b(i, j) = (*this)(r0 + i, c0 + j);
        return b;
    }

    template <int BR, int BC>
    void set_block(int r0, int c0, const Mat<T, BR, BC>& b) {
        for (int i = 0; i < BR; ++i)
            for (int j = 0; j < BC; ++j) (*this)(r0 + i, c0 + j) = b(i, j);
    }
};

template <typename T> using V3 = Mat<T, 3, 1>;
template <typename T> using V4 = Mat<T, 4, 1>;
template <typename T> using M3 = Mat<T, 3, 3>;
template <typename T> using M4 = Mat<T, 4, 4>;
template <typename T> using Quat = Mat<T, 4, 1>;

template <typename T, int N>
inline T dot(const Mat<T, N, 1>& a, const Mat<T, N, 1>& b) {
    T s = T(0);
    for (int i = 0; i < N; ++i) s += a.v[i] * b.v[i];
    return s;
}

template <typename T>
inline V3<T> cross(const V3<T>& a, const V3<T>& b) {
    V3<T> c;
    c(0) = a(1) * b(2) - a(2) * b(1);
    c(1) = a(2) * b(0) - a(0) * b(2);
    c(2) = a(0) * b(1) - a(1) * b(0);
    return c;
}

template <typename T>
inline M3<T> hat(const V3<T>& w) {
    M3<T> M = M3<T>::zero();
    M(0, 1) = -w(2); M(0, 2) = w(1);
    M(1, 0) = w(2);  M(1, 2) = -w(0);
    M(2, 0) = -w(1); M(2, 1) = w(0);
    return M;
}

template <typename T>
inline M3<T> inverse3(const M3<T>& A) {
    const T c00 = A(1, 1) * A(2, 2) - A(1, 2) * A(2, 1);
    const T c01 = A(1, 2) * A(2, 0) - A(1, 0) * A(2, 2);
    const T c02 = A(1, 0) * A(2, 1) - A(1, 1) * A(2, 0);
    const T det = A(0, 0) * c00 + A(0, 1) * c01 + A(0, 2) * c02;
    M3<T> R;
    R(0, 0) = c00 / det;
    R(0, 1) = (A(0, 2) * A(2, 1) - A(0, 1) * A(2, 2)) / det;
    R(0, 2) = (A(0, 1) * A(1, 2) - A(0, 2) * A(1, 1)) / det;
    R(1, 0) = c01 / det;
    R(1, 1) = (A(0, 0) * A(2, 2) - A(0, 2) * A(2, 0)) / det;
    R(1, 2) = (A(0, 2) * A(1, 0) - A(0, 0) * A(1, 2)) / det;
    R(2, 0) = c02 / det;
    R(2, 1) = (A(0, 1) * A(2, 0) - A(0, 0) * A(2, 1)) / det;
    R(2, 2) = (A(0, 0) * A(1, 1) - A(0, 1) * A(1, 0)) / det;
    return R;
}

// Quaternion helpers. Eigen convention: coeffs (x,y,z,w).
template <typename T>
inline Quat<T> quat_normalize(const Quat<T>& q) {
    const T n = q.norm();
    Quat<T> r;
    for (int i = 0; i < 4; ++i) r.v[i] = q.v[i] / n;
    return r;
}

template <typename T>
inline Quat<T> quat_conj(const Quat<T>& q) {
    Quat<T> r = q;
    r(0) = -q(0); r(1) = -q(1); r(2) = -q(2);
    return r;
}

template <typename T>
inline Quat<T> quat_mul(const Quat<T>& a, const Quat<T>& b) {
    const V3<T> av = a.template block<3, 1>(0, 0);
    const V3<T> bv = b.template block<3, 1>(0, 0);
    const V3<T> vec = a(3) * bv + b(3) * av + cross(av, bv);
    Quat<T> r;
    r.template set_block<3, 1>(0, 0, vec);
    r(3) = a(3) * b(3) - dot(av, bv);
    return r;
}

template <typename T>
inline M3<T> quat_to_mat(const Quat<T>& q) {
    const T x = q(0), y = q(1), z = q(2), w = q(3);
    M3<T> R;
    R(0, 0) = T(1) - T(2) * (y * y + z * z);
    R(0, 1) = T(2) * (x * y - z * w);
    R(0, 2) = T(2) * (x * z + y * w);
    R(1, 0) = T(2) * (x * y + z * w);
    R(1, 1) = T(1) - T(2) * (x * x + z * z);
    R(1, 2) = T(2) * (y * z - x * w);
    R(2, 0) = T(2) * (x * z - y * w);
    R(2, 1) = T(2) * (y * z + x * w);
    R(2, 2) = T(1) - T(2) * (x * x + y * y);
    return R;
}

template <typename T>
inline V3<T> quat_rotate(const Quat<T>& q, const V3<T>& p) {
    const V3<T> vec = q.template block<3, 1>(0, 0);
    V3<T> uv = cross(vec, p);
    uv = uv + uv;
    return p + q(3) * uv + cross(vec, uv);
}

// ---------------------------------------------------------------- SO3

template <typename T>
inline Quat<T> so3_exp(const V3<T>& phi) {
    const T theta2 = phi.squaredNorm();
    const T theta = sycl::sqrt(theta2);
    T imag_factor, real_factor;
    if (theta < cst<T>(kEps)) {
        const T theta4 = theta2 * theta2;
        imag_factor = cst<T>(0.5) - cst<T>(1.0 / 48.0) * theta2 + cst<T>(1.0 / 3840.0) * theta4;
        real_factor = T(1) - cst<T>(1.0 / 8.0) * theta2 + cst<T>(1.0 / 384.0) * theta4;
    } else {
        imag_factor = sycl::sin(cst<T>(0.5) * theta) / theta;
        real_factor = sycl::cos(cst<T>(0.5) * theta);
    }
    Quat<T> q;
    q(0) = imag_factor * phi(0);
    q(1) = imag_factor * phi(1);
    q(2) = imag_factor * phi(2);
    q(3) = real_factor;
    return quat_normalize(q);
}

template <typename T>
inline V3<T> so3_log(const Quat<T>& q) {
    const T squared_n = q(0) * q(0) + q(1) * q(1) + q(2) * q(2);
    const T w = q(3);
    T two_atan_nbyw_by_n;
    if (squared_n < cst<T>(kEps * kEps)) {
        two_atan_nbyw_by_n = T(2) / w - cst<T>(2.0 / 3.0) * squared_n / (w * w * w);
    } else {
        const T n = sycl::sqrt(squared_n);
        if (sycl::fabs(w) < cst<T>(kEps)) {
            two_atan_nbyw_by_n = (w > T(0)) ? cst<T>(kPi) / n : -cst<T>(kPi) / n;
        } else {
            two_atan_nbyw_by_n = T(2) * sycl::atan(n / w) / n;
        }
    }
    V3<T> phi;
    phi(0) = two_atan_nbyw_by_n * q(0);
    phi(1) = two_atan_nbyw_by_n * q(1);
    phi(2) = two_atan_nbyw_by_n * q(2);
    return phi;
}

template <typename T>
inline M3<T> so3_left_jac(const V3<T>& phi) {
    const M3<T> I = M3<T>::identity();
    const M3<T> Phi = hat(phi);
    const M3<T> Phi2 = Phi * Phi;
    const T theta2 = phi.squaredNorm();
    const T theta = sycl::sqrt(theta2);
    const T coef1 = (theta < cst<T>(kEps)) ? cst<T>(1.0 / 2.0) - cst<T>(1.0 / 24.0) * theta2
                                          : (T(1) - sycl::cos(theta)) / theta2;
    const T coef2 = (theta < cst<T>(kEps)) ? cst<T>(1.0 / 6.0) - cst<T>(1.0 / 120.0) * theta2
                                          : (theta - sycl::sin(theta)) / (theta2 * theta);
    return I + coef1 * Phi + coef2 * Phi2;
}

template <typename T>
inline M3<T> so3_left_jac_inv(const V3<T>& phi) {
    const M3<T> I = M3<T>::identity();
    const M3<T> Phi = hat(phi);
    const M3<T> Phi2 = Phi * Phi;
    const T theta2 = phi.squaredNorm();
    const T theta = sycl::sqrt(theta2);
    const T half_theta = cst<T>(0.5) * theta;
    const T coef2 = (theta < cst<T>(kEps)) ? cst<T>(1.0 / 12.0)
                  : (T(1) - theta * sycl::cos(half_theta) / (T(2) * sycl::sin(half_theta))) / (theta * theta);
    return I + cst<T>(-0.5) * Phi + coef2 * Phi2;
}

template <typename T>
inline M3<T> so3_mat(const Quat<T>& q) { return quat_to_mat(q); }

template <typename T>
inline Mat<T, 4, 4> so3_orth_proj(const Quat<T>& q) {
    Mat<T, 4, 4> J = Mat<T, 4, 4>::zero();
    const V3<T> v = q.template block<3, 1>(0, 0);
    const M3<T> blk = cst<T>(0.5) * (q(3) * M3<T>::identity() + hat(-v));
    J.template set_block<3, 3>(0, 0, blk);
    J.template set_block<1, 3>(3, 0, cst<T>(0.5) * (-v).transpose());
    return J;
}

// ---------------------------------------------------------------- RxSO3 (data [q, s])

template <typename T>
inline Quat<T> rx_quat(const Mat<T, 5, 1>& D) { return quat_normalize(D.template block<4, 1>(0, 0)); }

template <typename T>
inline Mat<T, 5, 1> rxso3_make(const Quat<T>& q, T s) {
    Mat<T, 5, 1> D;
    D.template set_block<4, 1>(0, 0, quat_normalize(q));
    D(4) = s;
    return D;
}

template <typename T>
inline Mat<T, 5, 1> rxso3_mul(const Mat<T, 5, 1>& A, const Mat<T, 5, 1>& B) {
    return rxso3_make(quat_mul(rx_quat(A), rx_quat(B)), A(4) * B(4));
}

template <typename T>
inline Mat<T, 5, 1> rxso3_inv(const Mat<T, 5, 1>& D) {
    return rxso3_make(quat_conj(rx_quat(D)), T(1) / D(4));
}

template <typename T>
inline V3<T> rxso3_act(const Mat<T, 5, 1>& D, const V3<T>& p) {
    return D(4) * quat_rotate(rx_quat(D), p);
}

template <typename T>
inline M3<T> rxso3_matrix(const Mat<T, 5, 1>& D) { return D(4) * quat_to_mat(rx_quat(D)); }

template <typename T>
inline M3<T> rxso3_rotation(const Mat<T, 5, 1>& D) { return quat_to_mat(rx_quat(D)); }

template <typename T>
inline Mat<T, 4, 1> rxso3_log(const Mat<T, 5, 1>& D) {
    const Quat<T> q = rx_quat(D);
    const T squared_n = q(0) * q(0) + q(1) * q(1) + q(2) * q(2);
    const T w = q(3);
    T two_atan_nbyw_by_n;
    if (squared_n < cst<T>(kEps * kEps)) {
        two_atan_nbyw_by_n = T(2) / w - cst<T>(2.0 / 3.0) * squared_n / (w * w * w);
    } else {
        const T n = sycl::sqrt(squared_n);
        if (sycl::fabs(w) < cst<T>(kEps)) {
            two_atan_nbyw_by_n = (w > T(0)) ? cst<T>(kPi) / n : -cst<T>(kPi) / n;
        } else {
            two_atan_nbyw_by_n = T(2) * sycl::atan(n / w) / n;
        }
    }
    Mat<T, 4, 1> phi_sigma;
    phi_sigma(0) = two_atan_nbyw_by_n * q(0);
    phi_sigma(1) = two_atan_nbyw_by_n * q(1);
    phi_sigma(2) = two_atan_nbyw_by_n * q(2);
    phi_sigma(3) = sycl::log(D(4));
    return phi_sigma;
}

template <typename T>
inline Mat<T, 5, 1> rxso3_exp(const Mat<T, 4, 1>& phi_sigma) {
    const V3<T> phi = phi_sigma.template block<3, 1>(0, 0);
    const T scale = sycl::exp(phi_sigma(3));
    return rxso3_make(so3_exp(phi), scale);
}

template <typename T>
inline M3<T> rxso3_calcW(const Mat<T, 4, 1>& phi_sigma) {
    const M3<T> I = M3<T>::identity();
    const V3<T> phi = phi_sigma.template block<3, 1>(0, 0);
    const T sigma = phi_sigma(3);
    const T theta = phi.norm();
    const M3<T> Phi = hat(phi);
    const M3<T> Phi2 = Phi * Phi;
    const T scale = sycl::exp(sigma);

    T A, B, C;
    if (sycl::fabs(sigma) < cst<T>(kEps)) {
        C = T(1);
        if (sycl::fabs(theta) < cst<T>(kEps)) {
            A = cst<T>(0.5);
            B = cst<T>(1.0 / 6.0);
        } else {
            const T theta_sq = theta * theta;
            A = (T(1) - sycl::cos(theta)) / theta_sq;
            B = (theta - sycl::sin(theta)) / (theta_sq * theta);
        }
    } else {
        C = (scale - T(1)) / sigma;
        if (sycl::fabs(theta) < cst<T>(kEps)) {
            const T sigma_sq = sigma * sigma;
            A = ((sigma - T(1)) * scale + T(1)) / sigma_sq;
            B = (scale * cst<T>(0.5) * sigma_sq + scale - T(1) - sigma * scale) / (sigma_sq * sigma);
        } else {
            const T theta_sq = theta * theta;
            const T a = scale * sycl::sin(theta);
            const T b = scale * sycl::cos(theta);
            const T cc = theta_sq + sigma * sigma;
            A = (a * sigma + (T(1) - b) * theta) / (theta * cc);
            B = (C - ((b - T(1)) * sigma + a * theta) / cc) * T(1) / theta_sq;
        }
    }
    return A * Phi + B * Phi2 + C * I;
}

template <typename T>
inline Mat<T, 4, 4> rxso3_left_jac(const Mat<T, 4, 1>& phi_sigma) {
    Mat<T, 4, 4> J = Mat<T, 4, 4>::identity();
    J.template set_block<3, 3>(0, 0, so3_left_jac(phi_sigma.template block<3, 1>(0, 0)));
    return J;
}

template <typename T>
inline Mat<T, 4, 4> rxso3_left_jac_inv(const Mat<T, 4, 1>& phi_sigma) {
    Mat<T, 4, 4> J = Mat<T, 4, 4>::identity();
    J.template set_block<3, 3>(0, 0, so3_left_jac_inv(phi_sigma.template block<3, 1>(0, 0)));
    return J;
}

template <typename T>
inline Mat<T, 4, 4> rxso3_adj_matrix(const Mat<T, 5, 1>& D) {
    Mat<T, 4, 4> Ad = Mat<T, 4, 4>::identity();
    Ad.template set_block<3, 3>(0, 0, rxso3_rotation(D));
    return Ad;
}

template <typename T>
inline Mat<T, 4, 4> rxso3_adj_hat(const Mat<T, 4, 1>& phi_sigma) {
    Mat<T, 4, 4> ad = Mat<T, 4, 4>::zero();
    ad.template set_block<3, 3>(0, 0, hat(phi_sigma.template block<3, 1>(0, 0)));
    return ad;
}

template <typename T>
inline Mat<T, 5, 5> rxso3_orth_proj(const Mat<T, 5, 1>& D) {
    Mat<T, 5, 5> J = Mat<T, 5, 5>::zero();
    const Quat<T> q = rx_quat(D);
    J.template set_block<4, 4>(0, 0, so3_orth_proj(q).template block<4, 4>(0, 0));
    J(4, 3) = D(4);
    return J;
}

// ---------------------------------------------------------------- SE3 (data [t, q])

template <typename T>
inline M3<T> se3_calcQ(const Mat<T, 6, 1>& tau_phi) {
    const V3<T> tau = tau_phi.template block<3, 1>(0, 0);
    const V3<T> phi = tau_phi.template block<3, 1>(3, 0);
    const M3<T> Tau = hat(tau);
    const M3<T> Phi = hat(phi);

    const T theta = phi.norm();
    const T theta_pow2 = theta * theta;
    const T theta_pow4 = theta_pow2 * theta_pow2;

    const T coef1 = (theta < cst<T>(kEps)) ? cst<T>(1.0 / 6.0) - cst<T>(1.0 / 120.0) * theta_pow2
                                          : (theta - sycl::sin(theta)) / (theta_pow2 * theta);
    const T coef2 = (theta < cst<T>(kEps)) ? cst<T>(1.0 / 24.0) - cst<T>(1.0 / 720.0) * theta_pow2
                                          : (theta_pow2 + T(2) * sycl::cos(theta) - T(2)) / (T(2) * theta_pow4);
    const T coef3 = (theta < cst<T>(kEps)) ? cst<T>(1.0 / 120.0) - cst<T>(1.0 / 2520.0) * theta_pow2
                                          : (T(2) * theta - T(3) * sycl::sin(theta) + theta * sycl::cos(theta))
                                                / (T(2) * theta_pow4 * theta);

    return cst<T>(0.5) * Tau
         + coef1 * (Phi * Tau + Tau * Phi + Phi * Tau * Phi)
         + coef2 * (Phi * Phi * Tau + Tau * Phi * Phi - cst<T>(3.0) * Phi * Tau * Phi)
         + coef3 * (Phi * Tau * Phi * Phi + Phi * Phi * Tau * Phi);
}

// ---------------------------------------------------------------- group interface

template <typename T>
struct SO3 {
    static constexpr int K = 3, N = 4;
    using Tangent = Mat<T, K, 1>;
    using Data = Mat<T, N, 1>;
    using Adjoint = Mat<T, K, K>;
    using Mat4 = Mat<T, 4, 4>;
    using Jac3 = Mat<T, 3, K>;
    using Jac4 = Mat<T, 4, K>;
    using Proj = Mat<T, N, N>;
    using Point = Mat<T, 3, 1>;
    using Point4 = Mat<T, 4, 1>;

    static Data exp_map(const Tangent& a) { return so3_exp(a).template block<4, 1>(0, 0); }
    static Tangent log_map(const Data& X) { return so3_log(quat_normalize(X)); }
    static Data inv(const Data& X) { return quat_normalize(quat_conj(quat_normalize(X))); }
    static Data mul(const Data& X, const Data& Y) { return quat_normalize(quat_mul(quat_normalize(X), quat_normalize(Y))); }
    static Point act(const Data& X, const Point& p) { return quat_rotate(quat_normalize(X), p); }
    static Point4 act4(const Data& X, const Point4& p) {
        Point4 q; q.template set_block<3, 1>(0, 0, act(X, p.template block<3, 1>(0, 0))); q(3) = p(3);
        return q;
    }
    static Mat4 matrix4x4(const Data& X) {
        Mat4 T4 = Mat4::identity(); T4.template set_block<3, 3>(0, 0, so3_mat(quat_normalize(X))); return T4;
    }
    static Adjoint adj_matrix(const Data& X) { return so3_mat(quat_normalize(X)); }
    static Adjoint adj_hat(const Tangent& a) { return hat(a); }
    static Adjoint left_jacobian(const Tangent& a) { return so3_left_jac(a); }
    static Adjoint left_jacobian_inverse(const Tangent& a) { return so3_left_jac_inv(a); }
    static Jac3 act_jacobian(const Point& p) { return hat(-p); }
    static Jac4 act4_jacobian(const Point4& p) {
        Jac4 J = Jac4::zero(); J.template set_block<3, 3>(0, 0, hat(-p.template block<3, 1>(0, 0))); return J;
    }
    static Proj orth_proj(const Data& X) { return so3_orth_proj(quat_normalize(X)); }
};

template <typename T>
struct RxSO3 {
    static constexpr int K = 4, N = 5;
    using Tangent = Mat<T, K, 1>;
    using Data = Mat<T, N, 1>;
    using Adjoint = Mat<T, K, K>;
    using Mat4 = Mat<T, 4, 4>;
    using Jac3 = Mat<T, 3, K>;
    using Jac4 = Mat<T, 4, K>;
    using Proj = Mat<T, N, N>;
    using Point = Mat<T, 3, 1>;
    using Point4 = Mat<T, 4, 1>;

    static Data exp_map(const Tangent& a) { return rxso3_exp(a); }
    static Tangent log_map(const Data& X) { return rxso3_log(X); }
    static Data inv(const Data& X) { return rxso3_inv(X); }
    static Data mul(const Data& X, const Data& Y) { return rxso3_mul(X, Y); }
    static Point act(const Data& X, const Point& p) { return rxso3_act(X, p); }
    static Point4 act4(const Data& X, const Point4& p) {
        Point4 q; q.template set_block<3, 1>(0, 0, rxso3_act(X, p.template block<3, 1>(0, 0))); q(3) = p(3);
        return q;
    }
    static Mat4 matrix4x4(const Data& X) {
        Mat4 T4 = Mat4::identity(); T4.template set_block<3, 3>(0, 0, rxso3_matrix(X)); return T4;
    }
    static Adjoint adj_matrix(const Data& X) { return rxso3_adj_matrix(X); }
    static Adjoint adj_hat(const Tangent& a) { return rxso3_adj_hat(a); }
    static Adjoint left_jacobian(const Tangent& a) { return rxso3_left_jac(a); }
    static Adjoint left_jacobian_inverse(const Tangent& a) { return rxso3_left_jac_inv(a); }
    static Jac3 act_jacobian(const Point& p) {
        Jac3 J; J.template set_block<3, 3>(0, 0, hat(-p)); J.template set_block<3, 1>(0, 3, p); return J;
    }
    static Jac4 act4_jacobian(const Point4& p) {
        Jac4 J = Jac4::zero();
        J.template set_block<3, 3>(0, 0, hat(-p.template block<3, 1>(0, 0)));
        J.template set_block<3, 1>(0, 3, p.template block<3, 1>(0, 0));
        return J;
    }
    static Proj orth_proj(const Data& X) { return rxso3_orth_proj(X); }
};

template <typename T>
struct SE3 {
    static constexpr int K = 6, N = 7;
    using Tangent = Mat<T, K, 1>;
    using Data = Mat<T, N, 1>;
    using Adjoint = Mat<T, K, K>;
    using Mat4 = Mat<T, 4, 4>;
    using Jac3 = Mat<T, 3, K>;
    using Jac4 = Mat<T, 4, K>;
    using Proj = Mat<T, N, N>;
    using Point = Mat<T, 3, 1>;
    using Point4 = Mat<T, 4, 1>;

    static V3<T> trans(const Data& X) { return X.template block<3, 1>(0, 0); }
    static Quat<T> rot(const Data& X) { return quat_normalize(X.template block<4, 1>(3, 0)); }

    static Data pack(const V3<T>& t, const Quat<T>& q) {
        Data X; X.template set_block<3, 1>(0, 0, t); X.template set_block<4, 1>(3, 0, q); return X;
    }

    static Data exp_map(const Tangent& tau_phi) {
        const V3<T> tau = tau_phi.template block<3, 1>(0, 0);
        const V3<T> phi = tau_phi.template block<3, 1>(3, 0);
        return pack(so3_left_jac(phi) * tau, so3_exp(phi));
    }
    static Tangent log_map(const Data& X) {
        const V3<T> phi = so3_log(rot(X));
        const M3<T> Vinv = so3_left_jac_inv(phi);
        Tangent tau_phi;
        tau_phi.template set_block<3, 1>(0, 0, Vinv * trans(X));
        tau_phi.template set_block<3, 1>(3, 0, phi);
        return tau_phi;
    }
    static Data inv(const Data& X) {
        const Quat<T> qi = quat_normalize(quat_conj(rot(X)));
        return pack(-quat_rotate(qi, trans(X)), qi);
    }
    static Data mul(const Data& X, const Data& Y) {
        const Quat<T> q = quat_normalize(quat_mul(rot(X), rot(Y)));
        return pack(trans(X) + quat_rotate(rot(X), trans(Y)), q);
    }
    static Point act(const Data& X, const Point& p) { return quat_rotate(rot(X), p) + trans(X); }
    static Point4 act4(const Data& X, const Point4& p) {
        Point4 q;
        const V3<T> p3 = p.template block<3, 1>(0, 0);
        q.template set_block<3, 1>(0, 0, quat_rotate(rot(X), p3) + p(3) * trans(X));
        q(3) = p(3);
        return q;
    }
    static Mat4 matrix4x4(const Data& X) {
        Mat4 T4 = Mat4::identity();
        T4.template set_block<3, 3>(0, 0, so3_mat(rot(X)));
        T4.template set_block<3, 1>(0, 3, trans(X));
        return T4;
    }
    static Adjoint adj_matrix(const Data& X) {
        const M3<T> R = so3_mat(rot(X));
        const M3<T> tx = hat(trans(X));
        Adjoint Ad = Adjoint::zero();
        Ad.template set_block<3, 3>(0, 0, R);
        Ad.template set_block<3, 3>(0, 3, tx * R);
        Ad.template set_block<3, 3>(3, 3, R);
        return Ad;
    }
    static Adjoint adj_hat(const Tangent& tau_phi) {
        const V3<T> tau = tau_phi.template block<3, 1>(0, 0);
        const V3<T> phi = tau_phi.template block<3, 1>(3, 0);
        const M3<T> Tau = hat(tau);
        const M3<T> Phi = hat(phi);
        Adjoint ad = Adjoint::zero();
        ad.template set_block<3, 3>(0, 0, Phi);
        ad.template set_block<3, 3>(0, 3, Tau);
        ad.template set_block<3, 3>(3, 3, Phi);
        return ad;
    }
    static Adjoint left_jacobian(const Tangent& tau_phi) {
        const V3<T> phi = tau_phi.template block<3, 1>(3, 0);
        const M3<T> J = so3_left_jac(phi);
        const M3<T> Q = se3_calcQ(tau_phi);
        Adjoint J6 = Adjoint::zero();
        J6.template set_block<3, 3>(0, 0, J);
        J6.template set_block<3, 3>(0, 3, Q);
        J6.template set_block<3, 3>(3, 3, J);
        return J6;
    }
    static Adjoint left_jacobian_inverse(const Tangent& tau_phi) {
        const V3<T> phi = tau_phi.template block<3, 1>(3, 0);
        const M3<T> Jinv = so3_left_jac_inv(phi);
        const M3<T> Q = se3_calcQ(tau_phi);
        Adjoint J6 = Adjoint::zero();
        J6.template set_block<3, 3>(0, 0, Jinv);
        J6.template set_block<3, 3>(0, 3, cst<T>(-1.0) * (Jinv * Q * Jinv));
        J6.template set_block<3, 3>(3, 3, Jinv);
        return J6;
    }
    static Jac3 act_jacobian(const Point& p) {
        Jac3 J;
        J.template set_block<3, 3>(0, 0, M3<T>::identity());
        J.template set_block<3, 3>(0, 3, hat(-p));
        return J;
    }
    static Jac4 act4_jacobian(const Point4& p) {
        Jac4 J = Jac4::zero();
        const V3<T> p3 = p.template block<3, 1>(0, 0);
        J.template set_block<3, 3>(0, 0, p(3) * M3<T>::identity());
        J.template set_block<3, 3>(0, 3, hat(-p3));
        return J;
    }
    static Proj orth_proj(const Data& X) {
        Proj J = Proj::zero();
        J.template set_block<3, 3>(0, 0, M3<T>::identity());
        J.template set_block<3, 3>(0, 3, hat(-trans(X)));
        J.template set_block<4, 4>(3, 3, so3_orth_proj(rot(X)));
        return J;
    }
};

template <typename T>
struct Sim3 {
    static constexpr int K = 7, N = 8;
    using Tangent = Mat<T, K, 1>;
    using Data = Mat<T, N, 1>;
    using Adjoint = Mat<T, K, K>;
    using Mat4 = Mat<T, 4, 4>;
    using Jac3 = Mat<T, 3, K>;
    using Jac4 = Mat<T, 4, K>;
    using Proj = Mat<T, N, N>;
    using Point = Mat<T, 3, 1>;
    using Point4 = Mat<T, 4, 1>;
    using Rx = Mat<T, 5, 1>;

    static V3<T> trans(const Data& X) { return X.template block<3, 1>(0, 0); }
    static Rx rx(const Data& X) { return X.template block<5, 1>(3, 0); }
    static Data pack(const V3<T>& t, const Rx& r) {
        Data X; X.template set_block<3, 1>(0, 0, t); X.template set_block<5, 1>(3, 0, r); return X;
    }

    static Data exp_map(const Tangent& tau_phi_sigma) {
        const V3<T> tau = tau_phi_sigma.template block<3, 1>(0, 0);
        const Mat<T, 4, 1> phi_sigma = tau_phi_sigma.template block<4, 1>(3, 0);
        const M3<T> W = rxso3_calcW(phi_sigma);
        return pack(W * tau, rxso3_exp(phi_sigma));
    }
    static Tangent log_map(const Data& X) {
        const Mat<T, 4, 1> phi_sigma = rxso3_log(rx(X));
        const M3<T> W = rxso3_calcW(phi_sigma);
        Tangent tau_phi_sigma;
        tau_phi_sigma.template set_block<3, 1>(0, 0, inverse3(W) * trans(X));
        tau_phi_sigma.template set_block<4, 1>(3, 0, phi_sigma);
        return tau_phi_sigma;
    }
    static Data inv(const Data& X) {
        const Rx ri = rxso3_inv(rx(X));
        return pack(-rxso3_act(ri, trans(X)), ri);
    }
    static Data mul(const Data& X, const Data& Y) {
        return pack(trans(X) + rxso3_act(rx(X), trans(Y)), rxso3_mul(rx(X), rx(Y)));
    }
    static Point act(const Data& X, const Point& p) { return rxso3_act(rx(X), p) + trans(X); }
    static Point4 act4(const Data& X, const Point4& p) {
        Point4 q;
        const V3<T> p3 = p.template block<3, 1>(0, 0);
        q.template set_block<3, 1>(0, 0, rxso3_act(rx(X), p3) + p(3) * trans(X));
        q(3) = p(3);
        return q;
    }
    static Mat4 matrix4x4(const Data& X) {
        Mat4 T4 = Mat4::identity();
        T4.template set_block<3, 3>(0, 0, rxso3_matrix(rx(X)));
        T4.template set_block<3, 1>(0, 3, trans(X));
        return T4;
    }
    static Adjoint adj_matrix(const Data& X) {
        const M3<T> sR = rxso3_matrix(rx(X));
        const M3<T> tx = hat(trans(X));
        const M3<T> R = rxso3_rotation(rx(X));
        Adjoint Ad = Adjoint::identity();
        Ad.template set_block<3, 3>(0, 0, sR);
        Ad.template set_block<3, 3>(0, 3, tx * R);
        Ad.template set_block<3, 1>(0, 6, -trans(X));
        Ad.template set_block<3, 3>(3, 3, R);
        return Ad;
    }
    static Adjoint adj_hat(const Tangent& tau_phi_sigma) {
        const V3<T> tau = tau_phi_sigma.template block<3, 1>(0, 0);
        const V3<T> phi = tau_phi_sigma.template block<3, 1>(3, 0);
        const T sigma = tau_phi_sigma(6);
        const M3<T> Tau = hat(tau);
        const M3<T> Phi = hat(phi);
        Adjoint ad = Adjoint::zero();
        ad.template set_block<3, 3>(0, 0, Phi + sigma * M3<T>::identity());
        ad.template set_block<3, 3>(0, 3, Tau);
        ad.template set_block<3, 1>(0, 6, -tau);
        ad.template set_block<3, 3>(3, 3, Phi);
        return ad;
    }
    static Adjoint left_jacobian(const Tangent& a) {
        // Mirrors sim3.h: the 1/720 term sits after a return and is never evaluated there.
        const Adjoint Xi = adj_hat(a);
        const Adjoint Xi2 = Xi * Xi;
        const Adjoint Xi4 = Xi2 * Xi2;
        return Adjoint::identity() + cst<T>(1.0 / 2.0) * Xi + cst<T>(1.0 / 6.0) * Xi2
             + cst<T>(1.0 / 24.0) * (Xi * Xi2) + cst<T>(1.0 / 120.0) * Xi4;
    }
    static Adjoint left_jacobian_inverse(const Tangent& a) {
        const Adjoint Xi = adj_hat(a);
        const Adjoint Xi2 = Xi * Xi;
        const Adjoint Xi4 = Xi2 * Xi2;
        return Adjoint::identity() - cst<T>(1.0 / 2.0) * Xi + cst<T>(1.0 / 12.0) * Xi2
             - cst<T>(1.0 / 720.0) * Xi4;
    }
    static Jac3 act_jacobian(const Point& p) {
        Jac3 J;
        J.template set_block<3, 3>(0, 0, M3<T>::identity());
        J.template set_block<3, 3>(0, 3, hat(-p));
        J.template set_block<3, 1>(0, 6, p);
        return J;
    }
    static Jac4 act4_jacobian(const Point4& p) {
        Jac4 J = Jac4::zero();
        const V3<T> p3 = p.template block<3, 1>(0, 0);
        J.template set_block<3, 3>(0, 0, p(3) * M3<T>::identity());
        J.template set_block<3, 3>(0, 3, hat(-p3));
        J.template set_block<3, 1>(0, 6, p3);
        return J;
    }
    static Proj orth_proj(const Data& X) {
        Proj J = Proj::zero();
        J.template set_block<3, 3>(0, 0, M3<T>::identity());
        J.template set_block<3, 3>(0, 3, hat(-trans(X)));
        J.template set_block<3, 1>(0, 6, trans(X));
        J.template set_block<5, 5>(3, 3, rxso3_orth_proj(rx(X)));
        return J;
    }
};

}  // namespace lsyc

#endif
