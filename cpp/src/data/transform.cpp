// =============================================================================
//  图像预处理实现
//
//  Resize 采用 PIL 兼容双三次（bicubic）采样 + 抗锯齿缩放核，保证与
//  torchvision PIL 路径像素级一致；其余变换为整数像素采样（旋转、透视）。
// =============================================================================
#include "quaddec/data/transform.h"

#include <cmath>
#include <cstring>
#include <random>
#include <stdexcept>

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

namespace quaddec {

namespace {

constexpr int kImageSize = 224;
constexpr float kMean[3] = {0.48145466f, 0.4578275f, 0.40821073f};
constexpr float kStd[3] = {0.26862954f, 0.26130258f, 0.27577711f};

// PIL Image.BICUBIC 卷积核：a = -0.5
inline double bicubic_weight(double x) {
  const double a = -0.5;
  x = std::fabs(x);
  if (x < 1.0) return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
  if (x < 2.0) return (((x - 5.0) * x + 8.0) * x - 4.0) * a;
  return 0.0;
}

inline int clamp_int(int v, int lo, int hi) {
  return v < lo ? lo : (v > hi ? hi : v);
}

}  // namespace

RawImage decode_image_file(const std::string& path) {
  int w = 0, h = 0, c = 0;
  unsigned char* data = stbi_load(path.c_str(), &w, &h, &c, 3);
  if (!data) {
    throw std::runtime_error("decode_image_file: 无法解码 '" + path + "'");
  }
  RawImage img;
  img.height = h;
  img.width = w;
  img.rgb.assign(data, data + static_cast<size_t>(w) * h * 3);
  stbi_image_free(data);
  return img;
}

ImageTransform::ImageTransform(bool train_mode) : train_mode_(train_mode) {
  std::random_device rd;
  rng_.seed(rd());
}

// PIL 兼容 bicubic resize（支持抗锯齿，对应 torchvision PIL Resize）
RawImage ImageTransform::resize_bicubic(const RawImage& img, int new_h, int new_w) const {
  RawImage out;
  out.height = new_h;
  out.width = new_w;
  out.rgb.resize(static_cast<size_t>(new_h) * new_w * 3);

  // 抗锯齿：当缩小图像时扩大卷积核支撑（PIL 的 resize 默认 antialias）
  const double scale_y = static_cast<double>(img.height) / new_h;
  const double scale_x = static_cast<double>(img.width) / new_w;
  const double filter_scale = std::max(1.0, std::max(scale_x, scale_y));
  const double support = 2.0 * filter_scale;

  auto build_axis = [&](int in_size, int out_size, double scale,
                        std::vector<std::vector<double>>& weights,
                        std::vector<std::vector<int>>& indices) {
    weights.assign(out_size, {});
    indices.assign(out_size, {});
    for (int o = 0; o < out_size; ++o) {
      // PIL 使用中心对齐，但 torchvision/PIL 内部坐标映射为 (o + 0.5) * scale
      double center = (o + 0.5) * scale;
      int left = static_cast<int>(std::floor(center - support));
      int right = static_cast<int>(std::ceil(center + support));
      double total = 0.0;
      for (int i = left; i <= right; ++i) {
        double w = bicubic_weight((i - center + 0.5) / filter_scale);
        int idx = clamp_int(i, 0, in_size - 1);
        if (w != 0.0) {
          indices[o].push_back(idx);
          weights[o].push_back(w);
          total += w;
        }
      }
      if (total != 0.0) {
        for (auto& w : weights[o]) w /= total;
      }
    }
  };

  std::vector<std::vector<double>> wx, wy;
  std::vector<std::vector<int>> ix, iy;
  build_axis(img.width, new_w, scale_x, wx, ix);
  build_axis(img.height, new_h, scale_y, wy, iy);

  // 先横向再纵向（PIL 分解方式一致）
  std::vector<float> tmp(static_cast<size_t>(img.height) * new_w * 3, 0.0f);
  for (int y = 0; y < img.height; ++y) {
    const uint8_t* row = img.rgb.data() + static_cast<size_t>(y) * img.width * 3;
    float* dst = tmp.data() + static_cast<size_t>(y) * new_w * 3;
    for (int x = 0; x < new_w; ++x) {
      double acc[3] = {0, 0, 0};
      const auto& idx = ix[x];
      const auto& w = wx[x];
      for (size_t k = 0; k < idx.size(); ++k) {
        const uint8_t* px = row + idx[k] * 3;
        acc[0] += w[k] * px[0];
        acc[1] += w[k] * px[1];
        acc[2] += w[k] * px[2];
      }
      for (int c = 0; c < 3; ++c) {
        float v = static_cast<float>(acc[c]);
        v = v < 0.f ? 0.f : (v > 255.f ? 255.f : v);
        dst[x * 3 + c] = v;
      }
    }
  }
  for (int y = 0; y < new_h; ++y) {
    uint8_t* dst = out.rgb.data() + static_cast<size_t>(y) * new_w * 3;
    const auto& idx = iy[y];
    const auto& w = wy[y];
    for (int x = 0; x < new_w; ++x) {
      double acc[3] = {0, 0, 0};
      for (size_t k = 0; k < idx.size(); ++k) {
        const float* px = tmp.data() + (static_cast<size_t>(idx[k]) * new_w + x) * 3;
        acc[0] += w[k] * px[0];
        acc[1] += w[k] * px[1];
        acc[2] += w[k] * px[2];
      }
      for (int c = 0; c < 3; ++c) {
        float v = static_cast<float>(acc[c]);
        v = v < 0.f ? 0.f : (v > 255.f ? 255.f : v);
        dst[x * 3 + c] = static_cast<uint8_t>(std::lround(v));
      }
    }
  }
  return out;
}

RawImage ImageTransform::center_crop(const RawImage& img, int size) const {
  // 对齐 torchvision center_crop：若图像尺寸小于目标则先补零
  int pad_h = std::max(0, size - img.height);
  int pad_w = std::max(0, size - img.width);
  RawImage padded = img;
  if (pad_h > 0 || pad_w > 0) {
    int new_h = img.height + 2 * pad_h;
    int new_w = img.width + 2 * pad_w;
    padded.height = new_h;
    padded.width = new_w;
    padded.rgb.assign(static_cast<size_t>(new_h) * new_w * 3, 0);
    for (int y = 0; y < img.height; ++y) {
      for (int x = 0; x < img.width; ++x) {
        for (int c = 0; c < 3; ++c) {
          padded.rgb[((static_cast<size_t>(y + pad_h) * new_w) + (x + pad_w)) * 3 + c] =
              img.rgb[(static_cast<size_t>(y) * img.width + x) * 3 + c];
        }
      }
    }
  }
  int crop_top = (padded.height - size) / 2;
  int crop_left = (padded.width - size) / 2;
  RawImage out;
  out.height = size;
  out.width = size;
  out.rgb.resize(static_cast<size_t>(size) * size * 3);
  for (int y = 0; y < size; ++y) {
    const uint8_t* src =
        padded.rgb.data() + (static_cast<size_t>(crop_top + y) * padded.width + crop_left) * 3;
    std::memcpy(out.rgb.data() + static_cast<size_t>(y) * size * 3, src,
                static_cast<size_t>(size) * 3);
  }
  return out;
}

RawImage ImageTransform::flip_horizontal(const RawImage& img) const {
  RawImage out = img;
  for (int y = 0; y < img.height; ++y) {
    for (int x = 0; x < img.width; ++x) {
      for (int c = 0; c < 3; ++c) {
        out.rgb[(static_cast<size_t>(y) * img.width + x) * 3 + c] =
            img.rgb[(static_cast<size_t>(y) * img.width + (img.width - 1 - x)) * 3 + c];
      }
    }
  }
  return out;
}

// 旋转（PIL 语义：绕中心顺时针 degrees，边界填充 0，双线性插值）
RawImage ImageTransform::rotate(const RawImage& img, double degrees) const {
  RawImage out;
  out.height = img.height;
  out.width = img.width;
  out.rgb.assign(static_cast<size_t>(img.height) * img.width * 3, 0);
  const double rad = -degrees * M_PI / 180.0;  // PIL 旋转方向约定
  const double cos_a = std::cos(rad);
  const double sin_a = std::sin(rad);
  const double cx = (img.width - 1) / 2.0;
  const double cy = (img.height - 1) / 2.0;
  for (int y = 0; y < img.height; ++y) {
    for (int x = 0; x < img.width; ++x) {
      double dx = x - cx;
      double dy = y - cy;
      double sx = dx * cos_a - dy * sin_a + cx;
      double sy = dx * sin_a + dy * cos_a + cy;
      if (sx < 0 || sy < 0 || sx > img.width - 1 || sy > img.height - 1) continue;
      int x0 = static_cast<int>(std::floor(sx));
      int y0 = static_cast<int>(std::floor(sy));
      int x1 = std::min(x0 + 1, img.width - 1);
      int y1 = std::min(y0 + 1, img.height - 1);
      double fx = sx - x0;
      double fy = sy - y0;
      for (int c = 0; c < 3; ++c) {
        auto at = [&](int xx, int yy) {
          return static_cast<double>(
              img.rgb[(static_cast<size_t>(yy) * img.width + xx) * 3 + c]);
        };
        double v = (1 - fx) * (1 - fy) * at(x0, y0) +
                   fx * (1 - fy) * at(x1, y0) +
                   (1 - fx) * fy * at(x0, y1) +
                   fx * fy * at(x1, y1);
        out.rgb[(static_cast<size_t>(y) * img.width + x) * 3 + c] =
            static_cast<uint8_t>(std::lround(std::clamp(v, 0.0, 255.0)));
      }
    }
  }
  return out;
}

// 随机透视（对应 torchvision RandomPerspective，默认 p=0.5，distortion_scale=0.5）
RawImage ImageTransform::perspective(const RawImage& img, double distortion_scale,
                                     std::mt19937& rng) const {
  std::uniform_real_distribution<double> uni(0.0, 1.0);
  if (uni(rng) >= 0.5) return img;
  const int w = img.width;
  const int h = img.height;
  auto rand_int = [&](int lo, int hi) -> int {
    std::uniform_int_distribution<int> d(lo, hi - 1);
    return d(rng);
  };
  const int half_w = static_cast<int>(distortion_scale * (w / 2));
  const int half_h = static_cast<int>(distortion_scale * (h / 2));
  int tl_x = rand_int(0, half_w + 1), tl_y = rand_int(0, half_h + 1);
  int tr_x = rand_int(w - half_w - 1, w), tr_y = rand_int(0, half_h + 1);
  int br_x = rand_int(w - half_w - 1, w), br_y = rand_int(h - half_h - 1, h);
  int bl_x = rand_int(0, half_w + 1), bl_y = rand_int(h - half_h - 1, h);

  // 求解从目标像素到源像素的透视矩阵（4 点对应）
  // 对应点：目标角 (0,0),(w-1,0),(w-1,h-1),(0,h-1) -> 源 (tl, tr, br, bl)
  double src[4][2] = {{double(tl_x), double(tl_y)}, {double(tr_x), double(tr_y)},
                      {double(br_x), double(br_y)}, {double(bl_x), double(bl_y)}};
  double dst[4][2] = {{0, 0}, {double(w - 1), 0}, {double(w - 1), double(h - 1)},
                      {0, double(h - 1)}};
  // 线性方程组 A * coeff = b 求 3x3 单应矩阵（8 未知量）
  double A[8][8] = {0}, b[8] = {0};
  for (int i = 0; i < 4; ++i) {
    double X = dst[i][0], Y = dst[i][1], x = src[i][0], y = src[i][1];
    A[2 * i][0] = X; A[2 * i][1] = Y; A[2 * i][2] = 1;
    A[2 * i][6] = -x * X; A[2 * i][7] = -x * Y; b[2 * i] = x;
    A[2 * i + 1][3] = X; A[2 * i + 1][4] = Y; A[2 * i + 1][5] = 1;
    A[2 * i + 1][6] = -y * X; A[2 * i + 1][7] = -y * Y; b[2 * i + 1] = y;
  }
  // 高斯消元
  for (int col = 0; col < 8; ++col) {
    int piv = col;
    for (int r = col + 1; r < 8; ++r) {
      if (std::fabs(A[r][col]) > std::fabs(A[piv][col])) piv = r;
    }
    if (std::fabs(A[piv][col]) < 1e-12) return img;
    if (piv != col) {
      for (int k = 0; k < 8; ++k) std::swap(A[col][k], A[piv][k]);
      std::swap(b[col], b[piv]);
    }
    double div = A[col][col];
    for (int k = col; k < 8; ++k) A[col][k] /= div;
    b[col] /= div;
    for (int r = 0; r < 8; ++r) {
      if (r == col) continue;
      double f = A[r][col];
      if (f == 0) continue;
      for (int k = col; k < 8; ++k) A[r][k] -= f * A[col][k];
      b[r] -= f * b[col];
    }
  }
  // 单应矩阵 H（3x3）：dst -> src
  double H[9] = {b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7], 1.0};

  RawImage out;
  out.height = h;
  out.width = w;
  out.rgb.assign(static_cast<size_t>(h) * w * 3, 0);
  for (int y = 0; y < h; ++y) {
    for (int x = 0; x < w; ++x) {
      double den = H[6] * x + H[7] * y + H[8];
      if (std::fabs(den) < 1e-12) continue;
      double sx = (H[0] * x + H[1] * y + H[2]) / den;
      double sy = (H[3] * x + H[4] * y + H[5]) / den;
      if (sx < 0 || sy < 0 || sx > w - 1 || sy > h - 1) continue;
      int x0 = static_cast<int>(std::floor(sx));
      int y0 = static_cast<int>(std::floor(sy));
      int x1 = std::min(x0 + 1, w - 1);
      int y1 = std::min(y0 + 1, h - 1);
      double fx = sx - x0, fy = sy - y0;
      for (int c = 0; c < 3; ++c) {
        auto at = [&](int xx, int yy) {
          return static_cast<double>(img.rgb[(static_cast<size_t>(yy) * w + xx) * 3 + c]);
        };
        double v = (1 - fx) * (1 - fy) * at(x0, y0) + fx * (1 - fy) * at(x1, y0) +
                   (1 - fx) * fy * at(x0, y1) + fx * fy * at(x1, y1);
        out.rgb[(static_cast<size_t>(y) * w + x) * 3 + c] =
            static_cast<uint8_t>(std::lround(std::clamp(v, 0.0, 255.0)));
      }
    }
  }
  return out;
}

torch::Tensor ImageTransform::to_tensor_normalize(const RawImage& img) const {
  // HWC uint8 -> CHW float32 归一化
  auto out = torch::empty({3, img.height, img.width}, torch::dtype(torch::kFloat32));
  float* dst = out.data_ptr<float>();
  const int64_t hw = static_cast<int64_t>(img.height) * img.width;
  for (int c = 0; c < 3; ++c) {
    float* plane = dst + c * hw;
    for (int64_t i = 0; i < hw; ++i) {
      plane[i] = (static_cast<float>(img.rgb[i * 3 + c]) / 255.0f - kMean[c]) / kStd[c];
    }
  }
  return out;
}

torch::Tensor ImageTransform::operator()(const RawImage& input) {
  RawImage img = input;
  // Resize(short edge -> 224, bicubic)
  int short_side = std::min(img.height, img.width);
  int long_side = std::max(img.height, img.width);
  int new_short = kImageSize;
  int new_long = static_cast<int>(std::floor(static_cast<double>(kImageSize) * long_side / short_side + 0.5));
  // torchvision 使用 int(new_short * long / short)（截断）
  new_long = static_cast<int>(static_cast<double>(new_short) * long_side / short_side);
  if (img.width <= img.height) {
    img = resize_bicubic(img, new_long, new_short);
  } else {
    img = resize_bicubic(img, new_short, new_long);
  }
  img = center_crop(img, kImageSize);

  if (train_mode_) {
    std::uniform_real_distribution<double> uni(0.0, 1.0);
    // RandomHorizontalFlip(p=0.5)
    if (uni(rng_) < 0.5) {
      img = flip_horizontal(img);
    }
    // RandomPerspective(p=0.5, distortion_scale=0.5)
    img = perspective(img, 0.5, rng_);
    // RandomRotation(degrees=5)
    double angle = (uni(rng_) * 2.0 - 1.0) * 5.0;
    img = rotate(img, angle);
  }
  return to_tensor_normalize(img);
}

}  // namespace quaddec
