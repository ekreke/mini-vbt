#ifndef MINI_VBT_AX_BRIDGE_H
#define MINI_VBT_AX_BRIDGE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Return codes for bridge functions. */
#define VBT_OK          0
#define VBT_ERR_TIMEOUT 1
#define VBT_ERR_GENERAL (-1)
#define VBT_ERR_NOMEM   (-2)
#define VBT_ERR_INVALID (-3)

/* Supported pixel formats matching internal/model.PixelFormat. */
#define VBT_FMT_RGB24 1
#define VBT_FMT_NV12  2

typedef struct vbt_cam vbt_cam_t;
typedef struct vbt_npu vbt_npu_t;
typedef struct vbt_vo vbt_vo_t;

/* Camera acquisition API backed by MaixCAM2 middleware VI/IVPS. */
vbt_cam_t *vbt_cam_open(int width, int height, int fps, int fmt, int flip, int mirror,
                        char *err_buf, size_t err_cap);
int vbt_cam_read(vbt_cam_t *cam, uint8_t *dst, size_t dst_cap, int timeout_ms,
                 size_t *out_len, int *out_w, int *out_h, int64_t *out_ts_ns,
                 char *err_buf, size_t err_cap);
void vbt_cam_close(vbt_cam_t *cam);

/* NPU inference API backed by Axera AX620E libax_engine / libax_sys. */
vbt_npu_t *vbt_npu_open(const char *axmodel_path, int use_vnpu,
                        char *err_buf, size_t err_cap);
int vbt_npu_info(vbt_npu_t *npu, int *in_w, int *in_h, int *num_outputs,
                 uint32_t *out_floats, int max_outputs, uint32_t *cmm_bytes);
int vbt_npu_run_pose_raw(vbt_npu_t *npu, const uint8_t *frame_data,
                         int frame_w, int frame_h, int frame_fmt,
                         float *out_flat_floats, size_t out_flat_cap,
                         float *out_scale_x, float *out_scale_y,
                         float *out_pad_x, float *out_pad_y,
                         char *err_buf, size_t err_cap);
int vbt_npu_run_pose_zerocopy(vbt_npu_t *npu, const uint8_t *frame_data,
                              int frame_w, int frame_h, int frame_fmt,
                              const float **out_ptrs, int max_outputs,
                              float *out_scale_x, float *out_scale_y,
                              float *out_pad_x, float *out_pad_y,
                              char *err_buf, size_t err_cap);
void vbt_npu_close(vbt_npu_t *npu);

/* Display output API backed by MaixCAM2 middleware VO and AX_POOL. */
vbt_vo_t *vbt_vo_open(int width, int height, int fps, int flip, int mirror, int rotate,
                      char *err_buf, size_t err_cap);
int vbt_vo_push_rgb24(vbt_vo_t *vo, const uint8_t *rgb, size_t len,
                      char *err_buf, size_t err_cap);
void vbt_vo_close(vbt_vo_t *vo);

#ifdef __cplusplus
}
#endif

#endif /* MINI_VBT_AX_BRIDGE_H */
