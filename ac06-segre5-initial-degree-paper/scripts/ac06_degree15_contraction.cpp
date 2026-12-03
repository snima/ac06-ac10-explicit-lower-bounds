#include <cstddef>
#include <cstdint>

namespace {

struct AxisRows {
  const std::int32_t* sources;
  const std::int64_t* coefficients;
  int width;
  int rows;
};

template <unsigned FixedPrime>
int dot(const std::int32_t* points, const std::int32_t* values,
        int nonzeros, const std::int32_t* right, int right_rows,
        int right_depth, AxisRows mode_a, AxisRows mode_b, AxisRows mode_c,
        unsigned prime) {
  const unsigned modulus = FixedPrime ? FixedPrime : prime;
  std::uint64_t total = 0;

  for (int entry = 0; entry < nonzeros; ++entry) {
    const int i = points[3 * entry];
    const int j = points[3 * entry + 1];
    const int k = points[3 * entry + 2];
    std::uint64_t partial = 0;

    for (int a = 0; a < mode_a.width; ++a) {
      const int axis_a = a * mode_a.rows + i;
      const auto weight_a = mode_a.coefficients[axis_a];
      if (weight_a == 0) {
        continue;
      }
      const auto index_a =
          std::size_t(mode_a.sources[axis_a]) * right_rows * right_depth;

      for (int b = 0; b < mode_b.width; ++b) {
        const int axis_b = b * mode_b.rows + j;
        const auto weight_b = mode_b.coefficients[axis_b];
        if (weight_b == 0) {
          continue;
        }
        const auto weight_ab = std::uint64_t(weight_a * weight_b) % modulus;
        const auto index_ab =
            index_a + std::size_t(mode_b.sources[axis_b]) * right_depth;

        for (int c = 0; c < mode_c.width; ++c) {
          const int axis_c = c * mode_c.rows + k;
          partial += weight_ab * mode_c.coefficients[axis_c] *
                     right[index_ab + mode_c.sources[axis_c]];
        }
      }
    }

    total += std::uint64_t(values[entry]) * (partial % modulus);
  }

  return static_cast<int>(total % modulus);
}

}  // namespace

extern "C" int contraction_dot(
    const std::int32_t* points, const std::int32_t* values, int nonzeros,
    const std::int32_t* right, int right_rows, int right_depth,
    const std::int32_t* source_a, const std::int64_t* coeff_a,
    int width_a, int rows_a,
    const std::int32_t* source_b, const std::int64_t* coeff_b,
    int width_b, int rows_b,
    const std::int32_t* source_c, const std::int64_t* coeff_c,
    int width_c, int rows_c, int prime) {
  const AxisRows mode_a{source_a, coeff_a, width_a, rows_a};
  const AxisRows mode_b{source_b, coeff_b, width_b, rows_b};
  const AxisRows mode_c{source_c, coeff_c, width_c, rows_c};
  if (prime == 65521) {
    return dot<65521>(points, values, nonzeros, right, right_rows, right_depth,
                      mode_a, mode_b, mode_c, prime);
  }
  return dot<0>(points, values, nonzeros, right, right_rows, right_depth,
                mode_a, mode_b, mode_c, prime);
}
