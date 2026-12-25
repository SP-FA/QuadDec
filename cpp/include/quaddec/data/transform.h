// =============================================================================
//  图像预处理（对应 Python utils/misc.py transform_image）
//
//  训练视图：Resize(224, bicubic) -> CenterCrop(224) -> RandomHorizontalFlip
//            -> RandomPerspective(p=0.5) -> RandomRotation(5) -> ToTensor -> Normalize
//  评估视图：Resize(224, bicubic) -> CenterCrop(224) -> ToTensor -> Normalize
//
//  为精确复现 torchvision PIL 路径的像素结果，Resize / CenterCrop / Rotation
//  采用 PIL 兼容算法（bicubic 抗锯齿 + 固定点采样），随机几何变换用
//  torch::affine_grid + grid_sample 实现（双线性插值）。
// =============================================================================
#pragma once

#include <torch/torch.h>
#include <cstdint>
#include <random>
#include <vector>

namespace quaddec {

/// 解码后的 RGB 图像（uint8，HWC 连续内存）。
struct RawImage {
  int height = 0;
  int width = 0;
  std::vector<uint8_t> rgb;  // H*W*3
};

/// 从文件读取图像并解码为 RGB（JPEG/PNG 等，依赖 stb_image）。
RawImage decode_image_file(const std::string& path);

/// 图像变换器：输出 [3, 224, 224] float32，已做 CLIP 归一化。
class ImageTransform {
 public:
  explicit ImageTransform(bool train_mode);

  /// 对单张图像应用变换，返回 CHW float32 张量。
  torch::Tensor operator()(const RawImage& img);

  /// 设置随机种子（可复现）。
  void set_seed(uint64_t seed) { rng_.seed(static_cast<uint32_t>(seed)); }

 private:
  torch::Tensor to_tensor_normalize(const RawImage& img) const;
  RawImage resize_bicubic(const RawImage& img, int new_h, int new_w) const;
  RawImage center_crop(const RawImage& img, int size) const;
  RawImage flip_horizontal(const RawImage& img) const;
  RawImage rotate(const RawImage& img, double degrees) const;
  RawImage perspective(const RawImage& img, double distortion_scale,
                       std::mt19937& rng) const;

  bool train_mode_ = false;
  std::mt19937 rng_{std::random_device{}()};
};

}  // namespace quaddec
