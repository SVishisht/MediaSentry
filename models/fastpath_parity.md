# Luma fast path parity

98 clips, 6327 sampled frames, each analyzed with the BGR path and with the luma fast path (same model, same sampled frames). Rule fixed in docs/PREREGISTRATION_V2.md section 4.

- Label agreement: **1.0000** (required >= 0.99)
- Mean |luma_mean difference|: **0.00447** (required <= 0.01)
- Result: **accepted**

| stream type | clips | frames | label agreement | mean abs luma_mean diff |
|---|---|---|---|---|
| h264 yuv420p tv bt709 | 3 | 550 | 1.0000 | 0.00000 |
| h264 yuv420p tv smpte170m | 74 | 4717 | 1.0000 | 0.00491 |
| h264 yuv420p10le tv smpte170m | 1 | 10 | 1.0000 | 0.00564 |
| hevc yuv420p tv smpte170m | 1 | 10 | 1.0000 | 0.00544 |
| mjpeg yuvj420p pc bt470bg | 3 | 35 | 1.0000 | 0.00531 |
| mpeg4 yuv420p tv smpte170m | 13 | 970 | 1.0000 | 0.00482 |
| mpeg4 yuv420p unknown unknown | 2 | 25 | 1.0000 | 0.00544 |
| vp9 yuv420p tv smpte170m | 1 | 10 | 1.0000 | 0.00545 |

| feature | mean abs diff | max abs diff | median relative diff |
|---|---|---|---|
| laplacian_var | 25.2801 | 257.127 | 0.008554 |
| tenengrad_mean | 112.686 | 534.605 | 0.006615 |
| luma_mean | 0.00447344 | 0.0059895 | 0.0109 |
| luma_std | 0.00023947 | 0.00117002 | 0.001853 |
| dark_fraction | 0.00194448 | 0.00538194 | 0.04321 |
| bright_fraction | 0.00072165 | 0.00794705 | 0.04087 |
| black_fraction | 0.000893945 | 0.0354297 | 0.03648 |
| clipped_fraction | 0.00801301 | 0.358103 | 4 |
| edge_density | 0.000404079 | 0.00903646 | 0.001314 |
| entropy | 0.12647 | 1.04463 | 0.017 |
