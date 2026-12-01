#pragma once
#include <torch/extension.h>
#include <c10/xpu/XPUStream.h>
#include <sycl/sycl.hpp>

#include <cstdint>
#include <vector>

#include "lietorch_xpu.h"
#include "lietorch_sycl_groups.h"

namespace {

template <typename T, int R, int C = 1>
using M = lsyc::Mat<T, R, C>;

constexpr int kLocalSize = 256;

enum OpId : int {
    kExpFwd, kExpBwd, kLogFwd, kLogBwd, kInvFwd, kInvBwd, kMulFwd, kMulBwd,
    kAdjFwd, kAdjBwd, kAdjTFwd, kAdjTBwd, kActFwd, kActBwd, kAct4Fwd, kAct4Bwd,
    kMatFwd, kProjFwd, kJleftFwd
};

template <typename G, typename T, int Op> class LieKernel;

template <typename G, typename T, int Op, typename Fn>
void launch(int64_t count, Fn fn) {
    if (count == 0) return;
    auto& queue = c10::xpu::getCurrentXPUStream().queue();
    const size_t groups = static_cast<size_t>((count + kLocalSize - 1) / kLocalSize);
    queue.submit([&](sycl::handler& h) {
        h.parallel_for<LieKernel<G, T, Op>>(
            sycl::nd_range<1>(sycl::range<1>(groups * kLocalSize), sycl::range<1>(kLocalSize)),
            [=](sycl::nd_item<1> item) {
                const int64_t i = static_cast<int64_t>(item.get_global_id(0));
                if (i < count) fn(i);
            });
    });
}

void check_xpu(const torch::Tensor& t, const char* name) {
    TORCH_CHECK(t.is_xpu(), "lietorch: ", name, " must be on XPU");
    TORCH_CHECK(t.is_contiguous(), "lietorch: ", name, " must be contiguous");
}

template <typename G, typename T> struct Tag {
    using type = G;
    using scalar = T;
};

template <typename T, typename F>
void dispatch_scalar(int group_id, F&& f) {
    switch (group_id) {
        case 1: f(Tag<lsyc::SO3<T>, T>{}); return;
        case 2: f(Tag<lsyc::RxSO3<T>, T>{}); return;
        case 3: f(Tag<lsyc::SE3<T>, T>{}); return;
        case 4: f(Tag<lsyc::Sim3<T>, T>{}); return;
        default: break;
    }
    TORCH_CHECK(false, "lietorch: unknown group index ", group_id);
}

template <typename F>
void dispatch(int group_id, torch::ScalarType st, F&& f) {
    if (st == torch::kFloat64) {
        dispatch_scalar<double>(group_id, f);
    } else if (st == torch::kFloat32) {
        dispatch_scalar<float>(group_id, f);
    } else {
        TORCH_CHECK(false, "lietorch: unsupported dtype for XPU path");
    }
}

}  // namespace
