#pragma once

#include <torch/extension.h>
#include <vector>

// SYCL (XPU) counterparts of the *_gpu wrappers in lietorch_gpu.h.
torch::Tensor exp_forward_xpu(int group_id, torch::Tensor a);
std::vector<torch::Tensor> exp_backward_xpu(int group_id, torch::Tensor grad, torch::Tensor a);
torch::Tensor log_forward_xpu(int group_id, torch::Tensor X);
std::vector<torch::Tensor> log_backward_xpu(int group_id, torch::Tensor grad, torch::Tensor X);
torch::Tensor inv_forward_xpu(int group_id, torch::Tensor X);
std::vector<torch::Tensor> inv_backward_xpu(int group_id, torch::Tensor grad, torch::Tensor X);
torch::Tensor mul_forward_xpu(int group_id, torch::Tensor X, torch::Tensor Y);
std::vector<torch::Tensor> mul_backward_xpu(int group_id, torch::Tensor grad, torch::Tensor X, torch::Tensor Y);
torch::Tensor adj_forward_xpu(int group_id, torch::Tensor X, torch::Tensor a);
std::vector<torch::Tensor> adj_backward_xpu(int group_id, torch::Tensor grad, torch::Tensor X, torch::Tensor a);
torch::Tensor adjT_forward_xpu(int group_id, torch::Tensor X, torch::Tensor a);
std::vector<torch::Tensor> adjT_backward_xpu(int group_id, torch::Tensor grad, torch::Tensor X, torch::Tensor a);
torch::Tensor act_forward_xpu(int group_id, torch::Tensor X, torch::Tensor p);
std::vector<torch::Tensor> act_backward_xpu(int group_id, torch::Tensor grad, torch::Tensor X, torch::Tensor p);
torch::Tensor act4_forward_xpu(int group_id, torch::Tensor X, torch::Tensor p);
std::vector<torch::Tensor> act4_backward_xpu(int group_id, torch::Tensor grad, torch::Tensor X, torch::Tensor p);
torch::Tensor as_matrix_forward_xpu(int group_id, torch::Tensor X);
torch::Tensor orthogonal_projector_xpu(int group_id, torch::Tensor X);
torch::Tensor jleft_forward_xpu(int group_id, torch::Tensor X, torch::Tensor a);
