// =============================================================================
//  融合 AdamW 实现
// =============================================================================
#include "quaddec/training/fused_adamw.h"

#include "quaddec/ops/cuda_kernels.h"

namespace quaddec {

FusedAdamW::FusedAdamW(std::vector<torch::Tensor> params, double lr,
                       double weight_decay, double betas1, double betas2,
                       double eps)
    : params_(std::move(params)),
      lr_(lr),
      weight_decay_(weight_decay),
      beta1_(betas1),
      beta2_(betas2),
      eps_(eps) {
  states_.resize(params_.size());
}

void FusedAdamW::step() {
  torch::NoGradGuard ng;
  for (size_t i = 0; i < params_.size(); ++i) {
    auto& p = params_[i];
    if (!p.defined() || !p.requires_grad() || !p.grad().defined()) continue;
    auto& st = states_[i];
    if (!st.exp_avg.defined()) {
      st.exp_avg = torch::zeros_like(p);
      st.exp_avg_sq = torch::zeros_like(p);
      st.step = 0;
    }
    st.step += 1;
    auto g = p.grad().to(p.scalar_type());
    // 自定义 CUDA kernel 要求 float32 连续；对低精度/非连续走 torch 路径。
    if (p.is_cuda() && p.scalar_type() == torch::kFloat32 && p.is_contiguous()) {
      cuda_ops::fused_adamw_step_tensor(p, g, st.exp_avg, st.exp_avg_sq,
                                        st.step, lr_, beta1_, beta2_, eps_,
                                        weight_decay_);
    } else {
      torch::NoGradGuard ng2;
      auto m_new = beta1_ * st.exp_avg + (1.0 - beta1_) * g;
      auto v_new = beta2_ * st.exp_avg_sq + (1.0 - beta2_) * g * g;
      st.exp_avg.copy_(m_new);
      st.exp_avg_sq.copy_(v_new);
      double bc1 = 1.0 - std::pow(beta1_, static_cast<double>(st.step));
      double bc2 = 1.0 - std::pow(beta2_, static_cast<double>(st.step));
      auto denom = (v_new / bc2).sqrt() + eps_;
      p.mul_(1.0 - lr_ * weight_decay_);
      p.addcdiv_(m_new / bc1, denom, -lr_);
    }
  }
}

void FusedAdamW::zero_grad(bool set_to_none) {
  for (auto& p : params_) {
    if (p.grad().defined()) {
      if (set_to_none) {
        // Tensor::grad() 返回副本，无法置空；改用 grad().zero_()
        p.grad().zero_();
      } else {
        p.grad().zero_();
      }
    }
  }
}

}  // namespace quaddec
