
#include <stdint.h>

extern "C" {

// Tiled INT8 3x3 Conv + ReLU + XINT8 Power-of-Two Right Shift for S2D-AutoSR on AIE2P.
// Input tile:  in_buf[TILE_H * TILE_W * C]  (int8, NHWC layout, C=16)
// Weight tile: w_buf[C * 9 * C]             (int8, packed O-KH-KW-I)
// Output tile: out_buf[TILE_H * TILE_W * C] (int8, NHWC layout, C=16)
void autosr_conv3x3_relu_i8(
    const int8_t *__restrict in_buf,
    const int8_t *__restrict w_buf,
    int8_t *__restrict out_buf
) {
    constexpr int H = 16;
    constexpr int W = 16;
    constexpr int C = 16;
    constexpr int SHIFT = 7;

    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            for (int oc = 0; oc < C; ++oc) {
                int32_t acc = 0;
                const int8_t *w_oc = w_buf + oc * (9 * C);
                for (int ky = -1; ky <= 1; ++ky) {
                    int iy = y + ky;
                    if (iy < 0 || iy >= H) continue;
                    for (int kx = -1; kx <= 1; ++kx) {
                        int ix = x + kx;
                        if (ix < 0 || ix >= W) continue;
                        const int8_t *in_px = in_buf + (iy * W + ix) * C;
                        const int8_t *w_k = w_oc + ((ky + 1) * 3 + (kx + 1)) * C;
                        for (int ic = 0; ic < C; ++ic) {
                            acc += int32_t(in_px[ic]) * int32_t(w_k[ic]);
                        }
                    }
                }
                // Fused ReLU + XINT8 power-of-two requantization clamp to [0, 127]
                if (acc < 0) acc = 0;
                int32_t q = acc >> SHIFT;
                if (q > 127) q = 127;
                out_buf[(y * W + x) * C + oc] = int8_t(q);
            }
        }
    }
}

} // extern "C"
