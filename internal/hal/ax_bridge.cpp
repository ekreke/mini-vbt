//go:build ax620e && cgo

#include "ax_bridge.h"

#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <mutex>
#include <vector>

/*
 * Direct ABI declarations for Songguo / MaixCAM2 (AX620E aarch64 LP64, glibc 2.35).
 * No external SDK headers, Python, or OpenCV dependencies are required on the build host.
 */

/*
 * Axera AX620E pixel format byte-order convention verified on Songguo / MaixCAM2:
 * - AX_FORMAT_BGR888 (0xA5) has memory byte order [R, G, B] (standard RGB24).
 * - AX_FORMAT_RGB888 (0xA1) has memory byte order [B, G, R].
 */
typedef enum {
    AX_FORMAT_INVALID              = -1,
    AX_FORMAT_YUV420_SEMIPLANAR    = 0x03,
    AX_FORMAT_YUV420_SEMIPLANAR_VU = 0x04,
    AX_FORMAT_RGB888               = 0xA1,
    AX_FORMAT_BGR888               = 0xA5,
    AX_FORMAT_ARGB8888             = 0xC7,
} AX_IMG_FORMAT_E;

constexpr uint32_t AX_INVALID_POOLID = 0xFFFFFFFFU;

typedef struct {
    uint64_t MetaSize;          /* +0  (512) */
    uint64_t BlkSize;           /* +8  (w * h * 3) */
    uint32_t BlkCnt;            /* +16 (3) */
    int32_t  IsMergeMode;       /* +20 (0) */
    int32_t  CacheMode;         /* +24 (0 = NONCACHE) */
    int8_t   PartitionName[32]; /* +28 ("anonymous") */
    int8_t   PoolName[32];      /* +60 ("") */
} AX_POOL_CONFIG_T;

typedef enum {
    AX_ENGINE_VIRTUAL_NPU_DISABLE = 0,
    AX_ENGINE_VIRTUAL_NPU_ENABLE  = 1,
    AX_ENGINE_VIRTUAL_NPU_BUTT    = 2,
} AX_ENGINE_NPU_MODE_T;

typedef struct {
    AX_ENGINE_NPU_MODE_T eHardMode;
    uint32_t reserve[8];
} AX_ENGINE_NPU_ATTR_T;

typedef struct {
    int32_t eColorSpace;
    uint64_t u64Reserved[18];
} AX_ENGINE_IOMETA_EX_T;

typedef struct {
    char *pName;
    int32_t *pShape;
    uint8_t nShapeSize;
    int32_t eLayout;
    int32_t eMemoryType;
    int32_t eDataType;
    AX_ENGINE_IOMETA_EX_T *pExtraMeta;
    uint32_t nSize;
    uint32_t nQuantizationValue;
    int32_t *pStride;
    uint64_t u64Reserved[9];
} AX_ENGINE_IOMETA_T;

typedef struct {
    AX_ENGINE_IOMETA_T *pInputs;
    uint32_t nInputSize;
    AX_ENGINE_IOMETA_T *pOutputs;
    uint32_t nOutputSize;
    uint32_t nMaxBatchSize;
    int32_t bDynamicBatchSize;
    uint64_t u64Reserved[11];
} AX_ENGINE_IO_INFO_T;

typedef struct {
    uint64_t phyAddr;
    void *pVirAddr;
    uint32_t nSize;
    int32_t *pStride;
    uint8_t nStrideSize;
    uint64_t u64Reserved[11];
} AX_ENGINE_IO_BUFFER_T;

typedef struct {
    uint32_t nWbtIndex;
    uint64_t u64Reserved[7];
} AX_ENGINE_IO_SETTING_T;

typedef struct {
    AX_ENGINE_IO_BUFFER_T *pInputs;
    uint32_t nInputSize;
    AX_ENGINE_IO_BUFFER_T *pOutputs;
    uint32_t nOutputSize;
    uint32_t nBatchSize;
    AX_ENGINE_IO_SETTING_T *pIoSetting;
    uint64_t u64Reserved[11];
} AX_ENGINE_IO_T;

typedef struct {
    uint32_t nCMMSize;
} AX_ENGINE_CMM_INFO_T;

/* Verify LP64 ABI struct sizes match Axera AX620E SDK v2.10.1s byte-for-byte. */
static_assert(sizeof(AX_IMG_FORMAT_E) == 4, "AX_IMG_FORMAT_E must be 4 bytes");
static_assert(sizeof(AX_POOL_CONFIG_T) == 96, "AX_POOL_CONFIG_T must be 96 bytes");
static_assert(alignof(AX_POOL_CONFIG_T) == 8, "AX_POOL_CONFIG_T must be 8-byte aligned");
static_assert(offsetof(AX_POOL_CONFIG_T, MetaSize) == 0, "AX_POOL_CONFIG_T.MetaSize offset");
static_assert(offsetof(AX_POOL_CONFIG_T, BlkSize) == 8, "AX_POOL_CONFIG_T.BlkSize offset");
static_assert(offsetof(AX_POOL_CONFIG_T, BlkCnt) == 16, "AX_POOL_CONFIG_T.BlkCnt offset");
static_assert(offsetof(AX_POOL_CONFIG_T, IsMergeMode) == 20, "AX_POOL_CONFIG_T.IsMergeMode offset");
static_assert(offsetof(AX_POOL_CONFIG_T, CacheMode) == 24, "AX_POOL_CONFIG_T.CacheMode offset");
static_assert(offsetof(AX_POOL_CONFIG_T, PartitionName) == 28, "AX_POOL_CONFIG_T.PartitionName offset");
static_assert(offsetof(AX_POOL_CONFIG_T, PoolName) == 60, "AX_POOL_CONFIG_T.PoolName offset");
static_assert(sizeof(AX_ENGINE_NPU_MODE_T) == 4, "AX_ENGINE_NPU_MODE_T must be 4 bytes");
static_assert(sizeof(AX_ENGINE_NPU_ATTR_T) == 36, "AX_ENGINE_NPU_ATTR_T must be 36 bytes");
static_assert(sizeof(AX_ENGINE_IOMETA_EX_T) == 152, "AX_ENGINE_IOMETA_EX_T must be 152 bytes");
static_assert(sizeof(AX_ENGINE_IOMETA_T) == 128, "AX_ENGINE_IOMETA_T must be 128 bytes");
static_assert(sizeof(AX_ENGINE_IO_INFO_T) == 128, "AX_ENGINE_IO_INFO_T must be 128 bytes");
static_assert(sizeof(AX_ENGINE_IO_BUFFER_T) == 128, "AX_ENGINE_IO_BUFFER_T must be 128 bytes");
static_assert(sizeof(AX_ENGINE_IO_SETTING_T) == 64, "AX_ENGINE_IO_SETTING_T must be 64 bytes");
static_assert(sizeof(AX_ENGINE_IO_T) == 128, "AX_ENGINE_IO_T must be 128 bytes");
static_assert(sizeof(AX_ENGINE_CMM_INFO_T) == 4, "AX_ENGINE_CMM_INFO_T must be 4 bytes");

extern "C" {
int32_t AX_SYS_Init(void);
int32_t AX_SYS_Deinit(void);
int32_t AX_SYS_MemAlloc(uint64_t *phyaddr, void **pviraddr, uint32_t size, uint32_t align, const int8_t *token);
int32_t AX_SYS_MemAllocCached(uint64_t *phyaddr, void **pviraddr, uint32_t size, uint32_t align, const int8_t *token);
int32_t AX_SYS_MemFree(uint64_t phyaddr, void *pviraddr);
int32_t AX_SYS_MflushCache(uint64_t phyaddr, void *pviraddr, uint32_t size);
int32_t AX_SYS_MinvalidateCache(uint64_t phyaddr, void *pviraddr, uint32_t size);
uint32_t AX_POOL_CreatePool(AX_POOL_CONFIG_T *pPoolConfig);
int32_t AX_POOL_DestroyPool(uint32_t PoolId);

int32_t AX_ENGINE_Init(AX_ENGINE_NPU_ATTR_T *pNpuAttr);
int32_t AX_ENGINE_Deinit(void);
int32_t AX_ENGINE_CreateHandle(void **pHandle, const void *pData, uint32_t nDataSize);
int32_t AX_ENGINE_DestroyHandle(void *nHandle);
int32_t AX_ENGINE_GetIOInfo(void *nHandle, const AX_ENGINE_IO_INFO_T **pIO);
int32_t AX_ENGINE_CreateContext(void *nHandle);
int32_t AX_ENGINE_RunSync(void *nHandle, AX_ENGINE_IO_T *pIO);
int32_t AX_ENGINE_GetCMMUsage(void *nHandle, AX_ENGINE_CMM_INFO_T *pCMMInfo);
}

/* MaixCAM2 middleware C++ ABI from /usr/lib/libmaixcam_lib.so. */
namespace maix {
namespace err {
enum Err {
    ERR_NONE = 0,
};
} // namespace err

namespace middleware {
namespace maixcam2 {

class SYS {
public:
    bool __is_inited;
    bool __raw;

    SYS() : __is_inited(false), __raw(false) {}
    ~SYS();
    maix::err::Err init();
    maix::err::Err deinit();
};

class Frame {
public:
    void *data;          /* +0  */
    uint64_t phy_addr;   /* +8  */
    int len;             /* +16 */
    int w;               /* +20 */
    int h;               /* +24 */
    AX_IMG_FORMAT_E fmt; /* +28 */
    void *frame;         /* +32 */
    void *__param;       /* +40 */

    Frame(int pool_id, int w, int h, void *data, int data_size, AX_IMG_FORMAT_E fmt);
    ~Frame();
};

struct ax_vo_channel_param_t {
    int width;        /* +0x00 (640) */
    int height;       /* +0x04 (480) */
    int format_in;    /* +0x08 (0xA5 = AX_FORMAT_BGR888 -> [R,G,B]) */
    int format_out;   /* +0x0c (0x04 = AX_FORMAT_YUV420_SEMIPLANAR_VU) */
    int fps;          /* +0x10 (60) */
    int depth;        /* +0x14 (0) */
    int mirror;       /* +0x18 (0 from /boot/board disp_mirror=0) */
    int vflip;        /* +0x1c (1 from /boot/board disp_flip=1) */
    int fit;          /* +0x20 (0) */
    int rotate;       /* +0x24 (90) */
    int pool_num_in;  /* +0x28 (-1) */
    int pool_num_out; /* +0x2c (-1) */
};

struct alignas(8) ax_vo_param_t {
    uint8_t raw[1008];
};

class VO {
public:
    int __layer;
    int __ch;
    bool __is_inited;

    VO();
    ~VO();
    maix::err::Err init(ax_vo_param_t *param);
    maix::err::Err deinit();
    int get_unused_channel(int layer);
    maix::err::Err add_channel(int layer, int ch, ax_vo_channel_param_t *param);
    maix::err::Err del_channel(int layer, int ch);
    maix::err::Err del_channel_all();
    maix::err::Err push(int layer, int ch, Frame *frame);
};

class VI {
public:
    VI();
    ~VI();
    maix::err::Err init();
    maix::err::Err deinit();
    int get_unused_channel();
    maix::err::Err add_channel(int ch, int width, int height, AX_IMG_FORMAT_E format,
                               int fps, int depth, bool mirror, bool vflip, int fit);
    maix::err::Err del_channel(int ch);
    maix::err::Err del_channel_all();
    Frame *pop(int ch, int32_t timeout_ms = 1000);
};

class AxModuleParam {
public:
    static AxModuleParam &getInstance();
};

class ENGINE {
public:
    bool __is_inited;
    AX_ENGINE_NPU_MODE_T __mode;

    ENGINE(AX_ENGINE_NPU_MODE_T mode);
    ~ENGINE();
    maix::err::Err init();
    maix::err::Err deinit();
};

} // namespace maixcam2
} // namespace middleware
} // namespace maix

static_assert(sizeof(maix::err::Err) == 4, "maix::err::Err must be 4 bytes");
static_assert(sizeof(maix::middleware::maixcam2::SYS) == 2, "SYS must be 2 bytes");
static_assert(sizeof(maix::middleware::maixcam2::VI) == 1, "VI must be 1 byte");
static_assert(sizeof(maix::middleware::maixcam2::Frame) == 48, "Frame must be 48 bytes");
static_assert(sizeof(maix::middleware::maixcam2::ax_vo_channel_param_t) == 48,
              "ax_vo_channel_param_t must be 48 bytes");
static_assert(alignof(maix::middleware::maixcam2::ax_vo_channel_param_t) == 4,
              "ax_vo_channel_param_t must be 4-byte aligned");
static_assert(sizeof(maix::middleware::maixcam2::ax_vo_param_t) == 1008,
              "ax_vo_param_t must be 1008 bytes");
static_assert(alignof(maix::middleware::maixcam2::ax_vo_param_t) == 8,
              "ax_vo_param_t must be 8-byte aligned");
static_assert(sizeof(maix::middleware::maixcam2::VO) == 12, "VO must be 12 bytes");
static_assert(alignof(maix::middleware::maixcam2::VO) == 4, "VO must be 4-byte aligned");
static_assert(sizeof(maix::middleware::maixcam2::ENGINE) == 8, "ENGINE must be 8 bytes");

namespace {

constexpr uint32_t kCMMAlign = 128;

/* Verified runtime byte offsets inside AX_CAMERA_T at AxModuleParam::getInstance() + 0xc8 on MaixCAM2 (OS04D10). */
constexpr size_t kAxModCam0Offset = 0xc8;
constexpr size_t kCamSnsWidthOff = 0x084;
constexpr size_t kCamSnsHeightOff = 0x088;
constexpr size_t kCamSnsFpsOff = 0x08c;
constexpr size_t kCamDevRgn0WOff = 0x0e4;
constexpr size_t kCamDevRgnStride = 0x10;
constexpr size_t kCamPipeWOff = 0x224;
constexpr size_t kCamPipeHOff = 0x228;
constexpr size_t kCamPipeStrideOff = 0x22c;
constexpr size_t kCamPipeAiispOff = 0x4a4;
constexpr size_t kCamPipeBinPathOff = 0x4a8;
constexpr size_t kCamChn0WOff = 0x7e8;
constexpr size_t kCamChn0HOff = 0x7ec;
constexpr size_t kCamChn0StrideOff = 0x7f0;
constexpr size_t kCamChn0DepthOff = 0x7f8;
constexpr size_t kCamSnsHdl0Off = 0x888;

typedef uint8_t ISP_PIPE_ID;

typedef struct {
    float fMinIntegrationTime[4];
    float fMaxIntegrationTime[4];
} AX_SNS_AE_INT_TIME_RANGE_T;

typedef struct {
    float fMinAgain[4];
    float fMaxAgain[4];
    float fMinDgain[4];
    float fMaxDgain[4];
    float fMinRatio;
    float fMaxRatio;
    AX_SNS_AE_INT_TIME_RANGE_T tIntTimeRange;
} AX_SNS_AE_LIMIT_T;

typedef struct {
    float fCurAGain[4];
    float fCurDGain[4];
    float fCurIspDGain[4];
    float fCurIntegrationTime[4];
    float fAGainIncrement[4];
    float fDGainIncrement[4];
    float fIspDGainIncrement[4];
    float fIntegrationTimeIncrement[4];
    float fCurFps;
    float fCurRatio;
    float fIntegrationTimeOffset[4];
} AX_SNS_AE_PARAM_T;

typedef struct {
    uint32_t nWidth;
    uint32_t nHeight;
    float fFrameRate;
    int32_t eSnsMode;
    int32_t eRawType;
    int32_t eBayerPattern;
    int32_t bTestPatternEnable;
    int32_t eMasterSlaveSel;
    uint32_t nSettingIndex;
    int32_t eSnsOutputMode;
} AX_SNS_ATTR_MIN_T;

typedef struct {
    AX_SNS_ATTR_MIN_T sns_dev_attr;
    AX_SNS_AE_LIMIT_T sns_ae_limit;
    AX_SNS_AE_PARAM_T sns_ae_param;
    int32_t eSnsHcgLcgMode;
    float fSnsHcgLcgRatio;
    float fTimePerLine;
    float fLineTime;
    float fInitIntegrationTime;
    float fInitAGain;
    float fInitDGain;
} AX_SNS_EXP_CTRL_PARAM_T;

/* Exact function-pointer table layout of AX_SENSOR_REGISTER_FUNC_T in MaixCDK maixcam2_msp v3.0 (33 pointers, 264 bytes). */
typedef struct {
    int32_t (*pfn_sensor_chipid)(ISP_PIPE_ID, int *);
    int32_t (*pfn_sensor_reset)(ISP_PIPE_ID, uint32_t);
    void (*pfn_sensor_init)(ISP_PIPE_ID);
    void (*pfn_sensor_exit)(ISP_PIPE_ID);
    int32_t (*pfn_sensor_streaming_ctrl)(ISP_PIPE_ID, uint32_t);
    int32_t (*pfn_sensor_set_slaveaddr)(ISP_PIPE_ID, uint8_t);
    int32_t (*pfn_sensor_set_mode)(ISP_PIPE_ID, void *);
    int32_t (*pfn_sensor_get_mode)(ISP_PIPE_ID, void *);
    int32_t (*pfn_sensor_testpattern)(ISP_PIPE_ID, uint32_t);
    int32_t (*pfn_sensor_mirror_flip)(ISP_PIPE_ID, int32_t);
    int32_t (*pfn_sensor_sleep_wakeup)(ISP_PIPE_ID, int32_t);
    int32_t (*pfn_sensor_set_fps)(ISP_PIPE_ID, float);
    int32_t (*pfn_sensor_get_fps)(ISP_PIPE_ID, float *);
    int32_t (*pfn_sensor_set_bus_info)(ISP_PIPE_ID, uint64_t);
    int32_t (*pfn_sensor_write_register)(ISP_PIPE_ID, uint32_t, uint32_t);
    int32_t (*pfn_sensor_read_register)(ISP_PIPE_ID, uint32_t, uint32_t *);
    int32_t (*pfn_sensor_get_isp_default_params)(ISP_PIPE_ID, void *);
    int32_t (*pfn_sensor_get_3a_default_params)(ISP_PIPE_ID, void *);
    int32_t (*pfn_sensor_get_black_level)(ISP_PIPE_ID, void *);
    int32_t (*pfn_sensor_get_hw_exposure_params)(ISP_PIPE_ID, AX_SNS_EXP_CTRL_PARAM_T *);
    int32_t (*pfn_sensor_get_gain_table)(ISP_PIPE_ID, void *);
    int32_t (*pfn_sensor_set_again)(ISP_PIPE_ID, void *);
    int32_t (*pfn_sensor_set_dgain)(ISP_PIPE_ID, void *);
    int32_t (*pfn_sensor_hcglcg_ctrl)(ISP_PIPE_ID, uint32_t);
    int32_t (*pfn_sensor_set_integration_time)(ISP_PIPE_ID, void *);
    int32_t (*pfn_sensor_get_integration_time_range)(ISP_PIPE_ID, float, AX_SNS_AE_INT_TIME_RANGE_T *);
    int32_t (*pfn_sensor_set_slow_fps)(ISP_PIPE_ID, float);
    int32_t (*pfn_sensor_get_slow_shutter_param)(ISP_PIPE_ID, void *);
    int32_t (*pfn_sensor_get_sns_reg_info)(ISP_PIPE_ID, void *);
    int32_t (*pfn_sensor_set_lfhdr_mode)(ISP_PIPE_ID, void *);
    int32_t (*pfn_sensor_get_temperature_info)(ISP_PIPE_ID, int32_t *);
    int32_t (*pfn_sensor_set_wbgain)(ISP_PIPE_ID, void *);
    int32_t (*pfn_sensor_get_wbgain)(ISP_PIPE_ID, void *);
} AX_SENSOR_REGISTER_FUNC_T;

static_assert(sizeof(AX_SENSOR_REGISTER_FUNC_T) == 33 * sizeof(void *),
              "AX_SENSOR_REGISTER_FUNC_T must match MaixCDK maixcam2_msp 33-pointer table");

AX_SENSOR_REGISTER_FUNC_T g_os04d10_360p120_sns_obj = {};
void (*g_os04d10_orig_init)(ISP_PIPE_ID) = nullptr;
int32_t (*g_os04d10_orig_set_fps)(ISP_PIPE_ID, float) = nullptr;
int32_t (*g_os04d10_orig_write_reg)(ISP_PIPE_ID, uint32_t, uint32_t) = nullptr;
int32_t (*g_os04d10_orig_get_hw_exp)(ISP_PIPE_ID, AX_SNS_EXP_CTRL_PARAM_T *) = nullptr;
int32_t (*g_os04d10_orig_get_int_range)(ISP_PIPE_ID, float, AX_SNS_AE_INT_TIME_RANGE_T *) = nullptr;

void os04d10_360p120_init(ISP_PIPE_ID pipe) {
    if (g_os04d10_orig_init != nullptr) {
        g_os04d10_orig_init(pipe);
    }
    if (g_os04d10_orig_write_reg != nullptr) {
        /* Select OS04D10 hidden 640x360@120fps sensor mode (per MaixCDK ax_middleware.hpp). */
        g_os04d10_orig_write_reg(pipe, 0xfd, 0x00);
        g_os04d10_orig_write_reg(pipe, 0x20, 0x03);
    }
}

int32_t os04d10_360p120_set_fps(ISP_PIPE_ID pipe, float fps) {
    if (fps >= 119.0f && fps <= 121.0f) {
        return 0;
    }
    return g_os04d10_orig_set_fps ? g_os04d10_orig_set_fps(pipe, fps) : -1;
}

int32_t os04d10_360p120_get_hw_exp(ISP_PIPE_ID pipe, AX_SNS_EXP_CTRL_PARAM_T *param) {
    int32_t ret = g_os04d10_orig_get_hw_exp ? g_os04d10_orig_get_hw_exp(pipe, param) : -1;
    if (ret == 0 && param != nullptr) {
        /* Cap exposure lines to 360 to preserve 120 FPS (~368 lines/frame). */
        param->sns_ae_limit.tIntTimeRange.fMaxIntegrationTime[0] = 360.0f;
        if (param->fInitIntegrationTime < 1.0f) {
            param->fInitIntegrationTime = 4.0f;
        }
        if (param->sns_ae_param.fCurIntegrationTime[0] < 1.0f) {
            param->sns_ae_param.fCurIntegrationTime[0] = 4.0f;
        }
    }
    return ret;
}

int32_t os04d10_360p120_get_int_range(ISP_PIPE_ID pipe, float ratio, AX_SNS_AE_INT_TIME_RANGE_T *range) {
    int32_t ret = g_os04d10_orig_get_int_range ? g_os04d10_orig_get_int_range(pipe, ratio, range) : -1;
    if (ret == 0 && range != nullptr && range->fMaxIntegrationTime[0] > 360.0f) {
        range->fMaxIntegrationTime[0] = 360.0f;
    }
    return ret;
}

int32_t os04d10_360p120_set_slow_fps(ISP_PIPE_ID, float) {
    /* Disallow slow-shutter fallback to 30 FPS in 120 FPS mode. */
    return 0;
}

/*
 * Configures the OS04D10 sensor profile in AxModuleParam before VI::init():
 * - fps > 60: 640x360 @ 120 FPS (hardware 360p120 mode)
 * - fps > 30: 1280x720 @ 60 FPS (hardware 720p60 mode)
 * - fps <= 30: keeps default 2560x1440 @ 30 FPS profile untouched.
 */
void configure_os04d10_sensor_mode(int target_fps) {
    if (target_fps <= 30) {
        return;
    }
    uint8_t *base = reinterpret_cast<uint8_t *>(&maix::middleware::maixcam2::AxModuleParam::getInstance());
    uint8_t *cam = base + kAxModCam0Offset;

    uint32_t cur_w = 0, cur_h = 0;
    std::memcpy(&cur_w, cam + kCamSnsWidthOff, sizeof(cur_w));
    std::memcpy(&cur_h, cam + kCamSnsHeightOff, sizeof(cur_h));
    AX_SENSOR_REGISTER_FUNC_T *orig_sns = nullptr;
    std::memcpy(&orig_sns, cam + kCamSnsHdl0Off, sizeof(orig_sns));
    /* Only patch when default OS04D10 profile is detected. */
    if (cur_w != 2560 || cur_h != 1440 || orig_sns == nullptr) {
        return;
    }

    uint32_t sns_w = 1280;
    uint32_t sns_h = 720;
    float sns_fps = 60.0f;
    if (target_fps > 60) {
        sns_w = 640;
        sns_h = 360;
        sns_fps = 120.0f;
    }

    std::memcpy(cam + kCamSnsWidthOff, &sns_w, sizeof(sns_w));
    std::memcpy(cam + kCamSnsHeightOff, &sns_h, sizeof(sns_h));
    std::memcpy(cam + kCamSnsFpsOff, &sns_fps, sizeof(sns_fps));

    for (size_t i = 0; i < 4; ++i) {
        std::memcpy(cam + kCamDevRgn0WOff + i * kCamDevRgnStride, &sns_w, sizeof(sns_w));
        std::memcpy(cam + kCamDevRgn0WOff + i * kCamDevRgnStride + 4, &sns_h, sizeof(sns_h));
    }

    std::memcpy(cam + kCamPipeWOff, &sns_w, sizeof(sns_w));
    std::memcpy(cam + kCamPipeHOff, &sns_h, sizeof(sns_h));
    std::memcpy(cam + kCamPipeStrideOff, &sns_w, sizeof(sns_w));

    std::memcpy(cam + kCamChn0WOff, &sns_w, sizeof(sns_w));
    std::memcpy(cam + kCamChn0HOff, &sns_h, sizeof(sns_h));
    std::memcpy(cam + kCamChn0StrideOff, &sns_w, sizeof(sns_w));

    const char *bin_path = "/opt/etc/os04d10_sipeed_sdr_2lane_720p60.bin";
    std::strncpy(reinterpret_cast<char *>(cam + kCamPipeBinPathOff), bin_path, 127);
    cam[kCamPipeBinPathOff + 127] = '\0';

    if (target_fps > 60) {
        /* Disable AI-ISP for 640x360@120fps (AI-ISP is calibrated for native 1440p/720p) and use depth=2. */
        uint32_t aiisp_off = 0;
        uint32_t chn_depth = 2;
        std::memcpy(cam + kCamPipeAiispOff, &aiisp_off, sizeof(aiisp_off));
        std::memcpy(cam + kCamChn0DepthOff, &chn_depth, sizeof(chn_depth));

        std::memcpy(&g_os04d10_360p120_sns_obj, orig_sns, sizeof(g_os04d10_360p120_sns_obj));
        g_os04d10_orig_init = g_os04d10_360p120_sns_obj.pfn_sensor_init;
        g_os04d10_orig_set_fps = g_os04d10_360p120_sns_obj.pfn_sensor_set_fps;
        g_os04d10_orig_write_reg = g_os04d10_360p120_sns_obj.pfn_sensor_write_register;
        g_os04d10_orig_get_hw_exp = g_os04d10_360p120_sns_obj.pfn_sensor_get_hw_exposure_params;
        g_os04d10_orig_get_int_range = g_os04d10_360p120_sns_obj.pfn_sensor_get_integration_time_range;

        g_os04d10_360p120_sns_obj.pfn_sensor_init = os04d10_360p120_init;
        g_os04d10_360p120_sns_obj.pfn_sensor_set_fps = os04d10_360p120_set_fps;
        g_os04d10_360p120_sns_obj.pfn_sensor_get_hw_exposure_params = os04d10_360p120_get_hw_exp;
        g_os04d10_360p120_sns_obj.pfn_sensor_get_integration_time_range = os04d10_360p120_get_int_range;
        g_os04d10_360p120_sns_obj.pfn_sensor_set_slow_fps = os04d10_360p120_set_slow_fps;

        AX_SENSOR_REGISTER_FUNC_T *hooked = &g_os04d10_360p120_sns_obj;
        std::memcpy(cam + kCamSnsHdl0Off, &hooked, sizeof(hooked));
    }
}

std::mutex g_hw_mu;
int g_sys_refcount = 0;
maix::middleware::maixcam2::SYS *g_sys = nullptr;

int g_engine_refcount = 0;
maix::middleware::maixcam2::ENGINE *g_engine = nullptr;
bool g_engine_raw_inited = false;

void set_err(char *err_buf, size_t err_cap, const char *fmt, ...) {
    if (err_buf == nullptr || err_cap == 0) {
        return;
    }
    va_list args;
    va_start(args, fmt);
    std::vsnprintf(err_buf, err_cap, fmt, args);
    va_end(args);
}

int64_t monotonic_now_ns() {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) {
        return 0;
    }
    return static_cast<int64_t>(ts.tv_sec) * 1000000000LL + static_cast<int64_t>(ts.tv_nsec);
}

/* Reference-counted SYS acquisition so Camera and NPU can open/close in any order. */
bool sys_acquire(char *err_buf, size_t err_cap) {
    std::lock_guard<std::mutex> lock(g_hw_mu);
    if (g_sys_refcount > 0) {
        ++g_sys_refcount;
        return true;
    }
    auto *sys = new maix::middleware::maixcam2::SYS();
    maix::err::Err e = sys->init();
    if (e != maix::err::ERR_NONE) {
        delete sys;
        set_err(err_buf, err_cap, "maixcam2 SYS::init failed: err=%d", static_cast<int>(e));
        return false;
    }
    g_sys = sys;
    g_sys_refcount = 1;
    return true;
}

void sys_release() {
    std::lock_guard<std::mutex> lock(g_hw_mu);
    if (g_sys_refcount <= 0) {
        return;
    }
    --g_sys_refcount;
    if (g_sys_refcount == 0 && g_sys != nullptr) {
        g_sys->deinit();
        delete g_sys;
        g_sys = nullptr;
    }
}

/* Reference-counted NPU ENGINE acquisition with fallback to direct AX_ENGINE_Init. */
bool engine_acquire(bool use_vnpu, char *err_buf, size_t err_cap) {
    std::lock_guard<std::mutex> lock(g_hw_mu);
    if (g_engine_refcount > 0) {
        ++g_engine_refcount;
        return true;
    }

    AX_ENGINE_NPU_MODE_T mode = use_vnpu ? AX_ENGINE_VIRTUAL_NPU_ENABLE : AX_ENGINE_VIRTUAL_NPU_DISABLE;
    auto *eng = new maix::middleware::maixcam2::ENGINE(mode);
    maix::err::Err e = eng->init();
    if (e == maix::err::ERR_NONE) {
        g_engine = eng;
        g_engine_raw_inited = false;
        g_engine_refcount = 1;
        return true;
    }
    delete eng;

    /* Fall back cleanly if middleware wrapper rejected init (e.g. AX_ENGINE already active). */
    AX_ENGINE_NPU_ATTR_T attr;
    std::memset(&attr, 0, sizeof(attr));
    attr.eHardMode = mode;
    int32_t ret = AX_ENGINE_Init(&attr);
    if (ret == 0) {
        g_engine = nullptr;
        g_engine_raw_inited = true;
        g_engine_refcount = 1;
        return true;
    }

    /* Even if AX_ENGINE_Init returned already-inited, let caller attempt handle creation. */
    g_engine = nullptr;
    g_engine_raw_inited = false;
    g_engine_refcount = 1;
    set_err(err_buf, err_cap, "engine init warning: middleware=%d ax_engine=0x%x",
            static_cast<int>(e), static_cast<unsigned int>(ret));
    return true;
}

void engine_release() {
    std::lock_guard<std::mutex> lock(g_hw_mu);
    if (g_engine_refcount <= 0) {
        return;
    }
    --g_engine_refcount;
    if (g_engine_refcount == 0) {
        if (g_engine != nullptr) {
            g_engine->deinit();
            delete g_engine;
            g_engine = nullptr;
        } else if (g_engine_raw_inited) {
            AX_ENGINE_Deinit();
            g_engine_raw_inited = false;
        }
    }
}

struct FrameGuard {
    maix::middleware::maixcam2::Frame *frame;
    explicit FrameGuard(maix::middleware::maixcam2::Frame *f) : frame(f) {}
    ~FrameGuard() {
        delete frame;
    }
    FrameGuard(const FrameGuard &) = delete;
    FrameGuard &operator=(const FrameGuard &) = delete;
};

inline uint8_t clamp_u8(int v) {
    if (v < 0) return 0;
    if (v > 255) return 255;
    return static_cast<uint8_t>(v);
}

/* BT.601 YUV420sp (NV12) pixel to RGB888 conversion. */
inline void nv12_pixel_to_rgb(uint8_t y_val, uint8_t u_val, uint8_t v_val, uint8_t *dst) {
    int c = static_cast<int>(y_val) - 16;
    int d = static_cast<int>(u_val) - 128;
    int e = static_cast<int>(v_val) - 128;
    dst[0] = clamp_u8((298 * c + 409 * e + 128) >> 8);
    dst[1] = clamp_u8((298 * c - 100 * d - 208 * e + 128) >> 8);
    dst[2] = clamp_u8((298 * c + 516 * d + 128) >> 8);
}

void convert_nv12_direct_to_rgb24(const uint8_t *nv12, int w, int h, uint8_t *dst_rgb) {
    const uint8_t *y_plane = nv12;
    const uint8_t *uv_plane = nv12 + static_cast<size_t>(w) * static_cast<size_t>(h);
    for (int y = 0; y < h; ++y) {
        const uint8_t *y_row = y_plane + static_cast<size_t>(y) * static_cast<size_t>(w);
        const uint8_t *uv_row = uv_plane + static_cast<size_t>(y >> 1) * static_cast<size_t>(w);
        uint8_t *out_row = dst_rgb + static_cast<size_t>(y) * static_cast<size_t>(w) * 3;
        for (int x = 0; x < w; ++x) {
            int uv_idx = (x & ~1);
            nv12_pixel_to_rgb(y_row[x], uv_row[uv_idx], uv_row[uv_idx + 1], out_row + static_cast<size_t>(x) * 3);
        }
    }
}

void letterbox_rgb24(const uint8_t *src, int src_w, int src_h,
                     uint8_t *dst, int dst_w, int dst_h,
                     int new_w, int new_h, int pad_x, int pad_y) {
    std::memset(dst, 114, static_cast<size_t>(dst_w) * static_cast<size_t>(dst_h) * 3);

    /* Fast path when source fits without rescaling (e.g. 640x360 -> 640x480 with pad_y=60). */
    if (new_w == src_w && new_h == src_h) {
        if (pad_x == 0 && new_w == dst_w) {
            std::memcpy(dst + static_cast<size_t>(pad_y) * static_cast<size_t>(dst_w) * 3,
                        src,
                        static_cast<size_t>(src_w) * static_cast<size_t>(src_h) * 3);
            return;
        }
        const size_t row_bytes = static_cast<size_t>(src_w) * 3;
        for (int y = 0; y < src_h; ++y) {
            uint8_t *dst_row = dst + (static_cast<size_t>(pad_y + y) * static_cast<size_t>(dst_w) +
                                      static_cast<size_t>(pad_x)) * 3;
            const uint8_t *src_row = src + static_cast<size_t>(y) * row_bytes;
            std::memcpy(dst_row, src_row, row_bytes);
        }
        return;
    }

    /* Bilinear resize into the letterboxed interior region. */
    const float scale_x = static_cast<float>(src_w) / static_cast<float>(new_w);
    const float scale_y = static_cast<float>(src_h) / static_cast<float>(new_h);
    for (int dy = 0; dy < new_h; ++dy) {
        float sy_f = (static_cast<float>(dy) + 0.5f) * scale_y - 0.5f;
        if (sy_f < 0.0f) sy_f = 0.0f;
        int y0 = static_cast<int>(sy_f);
        int y1 = std::min(y0 + 1, src_h - 1);
        float wy = sy_f - static_cast<float>(y0);
        if (y0 >= src_h - 1) {
            y0 = src_h - 1;
            y1 = src_h - 1;
            wy = 0.0f;
        }
        const uint8_t *row0 = src + static_cast<size_t>(y0) * static_cast<size_t>(src_w) * 3;
        const uint8_t *row1 = src + static_cast<size_t>(y1) * static_cast<size_t>(src_w) * 3;
        uint8_t *out_row = dst + (static_cast<size_t>(pad_y + dy) * static_cast<size_t>(dst_w) +
                                  static_cast<size_t>(pad_x)) * 3;

        for (int dx = 0; dx < new_w; ++dx) {
            float sx_f = (static_cast<float>(dx) + 0.5f) * scale_x - 0.5f;
            if (sx_f < 0.0f) sx_f = 0.0f;
            int x0 = static_cast<int>(sx_f);
            int x1 = std::min(x0 + 1, src_w - 1);
            float wx = sx_f - static_cast<float>(x0);
            if (x0 >= src_w - 1) {
                x0 = src_w - 1;
                x1 = src_w - 1;
                wx = 0.0f;
            }
            const float w00 = (1.0f - wx) * (1.0f - wy);
            const float w01 = wx * (1.0f - wy);
            const float w10 = (1.0f - wx) * wy;
            const float w11 = wx * wy;
            const uint8_t *p00 = row0 + static_cast<size_t>(x0) * 3;
            const uint8_t *p01 = row0 + static_cast<size_t>(x1) * 3;
            const uint8_t *p10 = row1 + static_cast<size_t>(x0) * 3;
            const uint8_t *p11 = row1 + static_cast<size_t>(x1) * 3;
            uint8_t *o = out_row + static_cast<size_t>(dx) * 3;
            for (int c = 0; c < 3; ++c) {
                float val = w00 * p00[c] + w01 * p01[c] + w10 * p10[c] + w11 * p11[c];
                o[c] = clamp_u8(static_cast<int>(val + 0.5f));
            }
        }
    }
}

void letterbox_nv12_to_rgb24(const uint8_t *nv12, int src_w, int src_h,
                             uint8_t *dst, int dst_w, int dst_h,
                             int new_w, int new_h, int pad_x, int pad_y) {
    std::memset(dst, 114, static_cast<size_t>(dst_w) * static_cast<size_t>(dst_h) * 3);
    const uint8_t *y_plane = nv12;
    const uint8_t *uv_plane = nv12 + static_cast<size_t>(src_w) * static_cast<size_t>(src_h);
    const float scale_x = static_cast<float>(src_w) / static_cast<float>(new_w);
    const float scale_y = static_cast<float>(src_h) / static_cast<float>(new_h);

    for (int dy = 0; dy < new_h; ++dy) {
        int sy = (new_h == src_h) ? dy : std::min(static_cast<int>((static_cast<float>(dy) + 0.5f) * scale_y), src_h - 1);
        const uint8_t *y_row = y_plane + static_cast<size_t>(sy) * static_cast<size_t>(src_w);
        const uint8_t *uv_row = uv_plane + static_cast<size_t>(sy >> 1) * static_cast<size_t>(src_w);
        uint8_t *out_row = dst + (static_cast<size_t>(pad_y + dy) * static_cast<size_t>(dst_w) +
                                  static_cast<size_t>(pad_x)) * 3;
        for (int dx = 0; dx < new_w; ++dx) {
            int sx = (new_w == src_w) ? dx : std::min(static_cast<int>((static_cast<float>(dx) + 0.5f) * scale_x), src_w - 1);
            int uv_idx = (sx & ~1);
            nv12_pixel_to_rgb(y_row[sx], uv_row[uv_idx], uv_row[uv_idx + 1], out_row + static_cast<size_t>(dx) * 3);
        }
    }
}

inline void put_u16(uint8_t *buf, size_t off, uint16_t val) {
    std::memcpy(buf + off, &val, sizeof(val));
}

inline void put_u32(uint8_t *buf, size_t off, uint32_t val) {
    std::memcpy(buf + off, &val, sizeof(val));
}

inline void put_f32(uint8_t *buf, size_t off, float val) {
    std::memcpy(buf + off, &val, sizeof(val));
}

/* Populates verified Songguo / MaixCAM2 st7701_lct024bsi20 DSI portrait panel VO parameters. */
void fill_songguo_vo_param(maix::middleware::maixcam2::ax_vo_param_t *param) {
    uint8_t *raw = param->raw;
    std::memset(raw, 0, sizeof(param->raw));

    /* vo_cfg */
    put_u32(raw, 8, 1); /* u32VDevNr = 1 */

    /* stVoDev[0] (+12) */
    put_u32(raw, 16, 0);  /* u32VoDev = 0 */
    put_u32(raw, 20, 0);  /* enMode = 0 */
    put_u32(raw, 24, 4);  /* enVoIntfType = 4 (DSI) */
    put_u32(raw, 28, 39); /* enIntfSync = 39 (OUTPUT_USER) */
    put_u32(raw, 32, 0);  /* enVoOutfmt = 0 */
    put_u32(raw, 36, 2);  /* u32SyncIndex = 2 */

    /* stVoLayer[0] (+168) */
    put_u32(raw, 180, 2);     /* bindVoDev[0] = 2 */
    put_u32(raw, 184, 2);     /* bindVoDev[1] = 2 */
    put_u32(raw, 188, 480);   /* stImageSize.u32Width = 480 (physical portrait panel) */
    put_u32(raw, 192, 640);   /* stImageSize.u32Height = 640 */
    put_u32(raw, 204, 3);     /* enPixFmt = 3 (AX_FORMAT_YUV420_SEMIPLANAR) */
    put_u32(raw, 224, 1);     /* u32DispatchMode = 1 */
    put_f32(raw, 260, 60.0f); /* f32FrmRate = 60.0f */
    put_u32(raw, 272, 3);     /* enChnFrmFmt = 3 */
    put_u32(raw, 448, 1);     /* u32ChnNr = 1 */

    /* stVoLayer[1] (+480) */
    put_u32(raw, 492, 2); /* bindVoDev[0] = 2 */
    put_u32(raw, 496, 2); /* bindVoDev[1] = 2 */
    put_u32(raw, 584, 3); /* enChnFrmFmt = 3 */

    /* stGraphicLayer[0] (+792) */
    put_u32(raw, 796, 1);    /* u32FbNum = 1 */
    /* stFbConf[0] (+800) */
    put_u32(raw, 800, 0);    /* u32Index = 0 */
    put_u32(raw, 804, 480);  /* u32ResoW = 480 */
    put_u32(raw, 808, 640);  /* u32ResoH = 640 */
    put_u32(raw, 812, 0xC7); /* u32Fmt = 0xC7 (AX_FORMAT_ARGB8888) */

    /* sync_info (+0x3c0 = 960) */
    put_u16(raw, 968, 640);    /* u16Vact = 640 */
    put_u16(raw, 970, 30);     /* u16Vbb = 30 */
    put_u16(raw, 972, 30);     /* u16Vfb = 30 */
    put_u16(raw, 974, 480);    /* u16Hact = 480 */
    put_u16(raw, 976, 30);     /* u16Hbb = 30 */
    put_u16(raw, 978, 30);     /* u16Hfb = 30 */
    put_u16(raw, 988, 40);     /* u16Hpw = 40 */
    put_u16(raw, 990, 11);     /* u16Vpw = 11 */
    put_u32(raw, 992, 24750);  /* u32Pclk = 24750 */
    put_u32(raw, 996, 1);      /* bIdv = 1 */
    put_u32(raw, 1000, 0);     /* bIhs = 0 */
    put_u32(raw, 1004, 1);     /* bIvs = 1 */
}

} // namespace

struct vbt_cam {
    maix::middleware::maixcam2::VI *vi = nullptr;
    int ch = -1;
    int width = 0;
    int height = 0;
    int fps = 0;
    int fmt = VBT_FMT_RGB24;
    std::mutex mu;
};

struct vbt_npu {
    void *handle = nullptr;
    const AX_ENGINE_IO_INFO_T *io_info = nullptr;
    AX_ENGINE_IO_T io;
    std::vector<AX_ENGINE_IO_BUFFER_T> in_bufs;
    std::vector<AX_ENGINE_IO_BUFFER_T> out_bufs;
    std::vector<uint32_t> out_floats;
    size_t total_out_floats = 0;
    int in_w = 0;
    int in_h = 0;
    uint32_t cmm_bytes = 0;
    std::mutex mu;
};

struct vbt_vo {
    maix::middleware::maixcam2::VO *vo = nullptr;
    int layer = 0;
    int ch = -1;
    uint32_t pool_id = AX_INVALID_POOLID;
    int width = 0;
    int height = 0;
    std::mutex mu;
};

extern "C" {

vbt_cam_t *vbt_cam_open(int width, int height, int fps, int fmt, int flip, int mirror,
                        char *err_buf, size_t err_cap) {
    if (width <= 0 || height <= 0 || fps <= 0) {
        set_err(err_buf, err_cap, "invalid camera parameters %dx%d@%d", width, height, fps);
        return nullptr;
    }

    AX_IMG_FORMAT_E ax_fmt = AX_FORMAT_INVALID;
    if (fmt == VBT_FMT_RGB24) {
        /* AX_FORMAT_BGR888 (0xA5) produces [R, G, B] memory byte order on AX620E. */
        ax_fmt = AX_FORMAT_BGR888;
    } else if (fmt == VBT_FMT_NV12) {
        ax_fmt = AX_FORMAT_YUV420_SEMIPLANAR;
    } else {
        set_err(err_buf, err_cap, "unsupported pixel format %d", fmt);
        return nullptr;
    }

    if (!sys_acquire(err_buf, err_cap)) {
        return nullptr;
    }

    auto *cam = new vbt_cam();
    cam->width = width;
    cam->height = height;
    cam->fps = fps;
    cam->fmt = fmt;
    cam->vi = new maix::middleware::maixcam2::VI();
    configure_os04d10_sensor_mode(fps);

    maix::err::Err e = cam->vi->init();
    if (e != maix::err::ERR_NONE) {
        set_err(err_buf, err_cap, "VI::init failed: err=%d", static_cast<int>(e));
        delete cam->vi;
        delete cam;
        sys_release();
        return nullptr;
    }

    int ch = cam->vi->get_unused_channel();
    if (ch < 0) {
        set_err(err_buf, err_cap, "VI::get_unused_channel failed: ch=%d", ch);
        cam->vi->deinit();
        delete cam->vi;
        delete cam;
        sys_release();
        return nullptr;
    }

    /* Use queue depth=3 and fit=0 per MaixCAM2 VI middleware contract. */
    e = cam->vi->add_channel(ch, width, height, ax_fmt, fps, 3, mirror != 0, flip != 0, 0);
    if (e != maix::err::ERR_NONE) {
        set_err(err_buf, err_cap, "VI::add_channel(ch=%d, %dx%d@%d) failed: err=%d",
                ch, width, height, fps, static_cast<int>(e));
        cam->vi->deinit();
        delete cam->vi;
        delete cam;
        sys_release();
        return nullptr;
    }

    cam->ch = ch;
    return cam;
}

int vbt_cam_read(vbt_cam_t *cam, uint8_t *dst, size_t dst_cap, int timeout_ms,
                 size_t *out_len, int *out_w, int *out_h, int64_t *out_ts_ns,
                 char *err_buf, size_t err_cap) {
    if (cam == nullptr || cam->vi == nullptr || dst == nullptr || dst_cap == 0) {
        set_err(err_buf, err_cap, "invalid arguments to vbt_cam_read");
        return VBT_ERR_INVALID;
    }

    std::lock_guard<std::mutex> lock(cam->mu);
    maix::middleware::maixcam2::Frame *raw_frame = cam->vi->pop(cam->ch, timeout_ms);
    if (raw_frame == nullptr) {
        return VBT_ERR_TIMEOUT;
    }
    /* RAII guard ensures Frame::~Frame() ALWAYS releases the IVPS buffer. */
    FrameGuard guard(raw_frame);

    const int64_t ts_ns = monotonic_now_ns();
    if (raw_frame->data == nullptr || raw_frame->len <= 0 || raw_frame->w <= 0 || raw_frame->h <= 0) {
        set_err(err_buf, err_cap, "VI::pop returned invalid frame metadata (len=%d, %dx%d)",
                raw_frame->len, raw_frame->w, raw_frame->h);
        return VBT_ERR_GENERAL;
    }

    const int fw = raw_frame->w;
    const int fh = raw_frame->h;
    const size_t expected = (cam->fmt == VBT_FMT_NV12)
                                ? (static_cast<size_t>(fw) * static_cast<size_t>(fh) * 3 / 2)
                                : (static_cast<size_t>(fw) * static_cast<size_t>(fh) * 3);
    if (dst_cap < expected) {
        set_err(err_buf, err_cap, "destination buffer too small: cap=%zu need=%zu", dst_cap, expected);
        return VBT_ERR_NOMEM;
    }

    const auto *src = static_cast<const uint8_t *>(raw_frame->data);
    const size_t raw_len = static_cast<size_t>(raw_frame->len);
    size_t copied = expected;

    if (raw_len == expected) {
        std::memcpy(dst, src, expected);
    } else if (raw_len > expected) {
        if (cam->fmt == VBT_FMT_RGB24 && (raw_len % static_cast<size_t>(fh) == 0)) {
            const size_t src_stride = raw_len / static_cast<size_t>(fh);
            const size_t row_bytes = static_cast<size_t>(fw) * 3;
            for (int y = 0; y < fh; ++y) {
                std::memcpy(dst + static_cast<size_t>(y) * row_bytes,
                            src + static_cast<size_t>(y) * src_stride,
                            row_bytes);
            }
        } else if (cam->fmt == VBT_FMT_NV12 && ((raw_len * 2) % (static_cast<size_t>(fh) * 3) == 0)) {
            const size_t src_stride = (raw_len * 2) / (static_cast<size_t>(fh) * 3);
            const size_t y_rows = static_cast<size_t>(fh);
            const size_t uv_rows = static_cast<size_t>(fh / 2);
            const size_t row_bytes = static_cast<size_t>(fw);
            for (size_t y = 0; y < y_rows; ++y) {
                std::memcpy(dst + y * row_bytes, src + y * src_stride, row_bytes);
            }
            const uint8_t *src_uv = src + y_rows * src_stride;
            uint8_t *dst_uv = dst + y_rows * row_bytes;
            for (size_t y = 0; y < uv_rows; ++y) {
                std::memcpy(dst_uv + y * row_bytes, src_uv + y * src_stride, row_bytes);
            }
        } else {
            std::memcpy(dst, src, expected);
        }
    } else {
        copied = raw_len;
        std::memcpy(dst, src, copied);
    }

    if (out_len != nullptr) *out_len = copied;
    if (out_w != nullptr) *out_w = fw;
    if (out_h != nullptr) *out_h = fh;
    if (out_ts_ns != nullptr) *out_ts_ns = ts_ns;
    return VBT_OK;
}

void vbt_cam_close(vbt_cam_t *cam) {
    if (cam == nullptr) {
        return;
    }
    {
        std::lock_guard<std::mutex> lock(cam->mu);
        if (cam->vi != nullptr) {
            if (cam->ch >= 0) {
                cam->vi->del_channel(cam->ch);
                cam->ch = -1;
            }
            cam->vi->deinit();
            delete cam->vi;
            cam->vi = nullptr;
        }
    }
    delete cam;
    sys_release();
}

vbt_npu_t *vbt_npu_open(const char *axmodel_path, int use_vnpu,
                        char *err_buf, size_t err_cap) {
    if (axmodel_path == nullptr || axmodel_path[0] == '\0') {
        set_err(err_buf, err_cap, "axmodel_path must not be empty");
        return nullptr;
    }

    /* Read compiled .axmodel binary from disk into memory. */
    std::ifstream ifs(axmodel_path, std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) {
        set_err(err_buf, err_cap, "failed to open axmodel file: %s", axmodel_path);
        return nullptr;
    }
    const std::streamsize file_size = ifs.tellg();
    if (file_size <= 0) {
        set_err(err_buf, err_cap, "axmodel file is empty: %s", axmodel_path);
        return nullptr;
    }
    std::vector<uint8_t> model_bytes(static_cast<size_t>(file_size));
    ifs.seekg(0, std::ios::beg);
    if (!ifs.read(reinterpret_cast<char *>(model_bytes.data()), file_size)) {
        set_err(err_buf, err_cap, "failed to read axmodel file: %s", axmodel_path);
        return nullptr;
    }
    ifs.close();

    if (!sys_acquire(err_buf, err_cap)) {
        return nullptr;
    }
    if (!engine_acquire(use_vnpu != 0, err_buf, err_cap)) {
        sys_release();
        return nullptr;
    }

    auto *npu = new vbt_npu();
    std::memset(&npu->io, 0, sizeof(npu->io));

    int32_t ret = AX_ENGINE_CreateHandle(&npu->handle, model_bytes.data(),
                                         static_cast<uint32_t>(model_bytes.size()));
    if (ret != 0 || npu->handle == nullptr) {
        set_err(err_buf, err_cap, "AX_ENGINE_CreateHandle failed: ret=0x%x", static_cast<unsigned int>(ret));
        delete npu;
        engine_release();
        sys_release();
        return nullptr;
    }

    ret = AX_ENGINE_GetIOInfo(npu->handle, &npu->io_info);
    if (ret != 0 || npu->io_info == nullptr || npu->io_info->nInputSize == 0 || npu->io_info->nOutputSize == 0) {
        set_err(err_buf, err_cap, "AX_ENGINE_GetIOInfo failed: ret=0x%x", static_cast<unsigned int>(ret));
        AX_ENGINE_DestroyHandle(npu->handle);
        delete npu;
        engine_release();
        sys_release();
        return nullptr;
    }

    ret = AX_ENGINE_CreateContext(npu->handle);
    if (ret != 0) {
        set_err(err_buf, err_cap, "AX_ENGINE_CreateContext failed: ret=0x%x", static_cast<unsigned int>(ret));
        AX_ENGINE_DestroyHandle(npu->handle);
        delete npu;
        engine_release();
        sys_release();
        return nullptr;
    }

    AX_ENGINE_CMM_INFO_T cmm_info;
    std::memset(&cmm_info, 0, sizeof(cmm_info));
    if (AX_ENGINE_GetCMMUsage(npu->handle, &cmm_info) == 0) {
        npu->cmm_bytes = cmm_info.nCMMSize;
    }

    /* Extract input HxW from input tensor 0 shape (supports NHWC and NCHW). */
    const AX_ENGINE_IOMETA_T &in_meta = npu->io_info->pInputs[0];
    if (in_meta.nShapeSize >= 4 && in_meta.pShape != nullptr) {
        if (in_meta.pShape[3] <= 4) {
            npu->in_h = in_meta.pShape[1];
            npu->in_w = in_meta.pShape[2];
        } else {
            npu->in_h = in_meta.pShape[2];
            npu->in_w = in_meta.pShape[3];
        }
    }
    if (npu->in_w <= 0 || npu->in_h <= 0) {
        set_err(err_buf, err_cap, "invalid NPU input tensor shape (dims=%u)",
                static_cast<unsigned int>(in_meta.nShapeSize));
        AX_ENGINE_DestroyHandle(npu->handle);
        delete npu;
        engine_release();
        sys_release();
        return nullptr;
    }

    /* Allocate cached CMM input and output buffers. */
    npu->in_bufs.resize(npu->io_info->nInputSize);
    std::memset(npu->in_bufs.data(), 0, npu->in_bufs.size() * sizeof(AX_ENGINE_IO_BUFFER_T));
    for (uint32_t i = 0; i < npu->io_info->nInputSize; ++i) {
        const uint32_t sz = npu->io_info->pInputs[i].nSize;
        npu->in_bufs[i].nSize = sz;
        ret = AX_SYS_MemAllocCached(&npu->in_bufs[i].phyAddr, &npu->in_bufs[i].pVirAddr,
                                    sz, kCMMAlign, reinterpret_cast<const int8_t *>("vbt_npu_in"));
        if (ret != 0 || npu->in_bufs[i].pVirAddr == nullptr) {
            set_err(err_buf, err_cap, "AX_SYS_MemAllocCached(input %u, %uB) failed: 0x%x",
                    i, sz, static_cast<unsigned int>(ret));
            vbt_npu_close(npu);
            return nullptr;
        }
    }

    npu->out_bufs.resize(npu->io_info->nOutputSize);
    npu->out_floats.resize(npu->io_info->nOutputSize);
    std::memset(npu->out_bufs.data(), 0, npu->out_bufs.size() * sizeof(AX_ENGINE_IO_BUFFER_T));
    npu->total_out_floats = 0;
    for (uint32_t i = 0; i < npu->io_info->nOutputSize; ++i) {
        const uint32_t sz = npu->io_info->pOutputs[i].nSize;
        npu->out_bufs[i].nSize = sz;
        npu->out_floats[i] = sz / static_cast<uint32_t>(sizeof(float));
        npu->total_out_floats += npu->out_floats[i];
        ret = AX_SYS_MemAllocCached(&npu->out_bufs[i].phyAddr, &npu->out_bufs[i].pVirAddr,
                                    sz, kCMMAlign, reinterpret_cast<const int8_t *>("vbt_npu_out"));
        if (ret != 0 || npu->out_bufs[i].pVirAddr == nullptr) {
            set_err(err_buf, err_cap, "AX_SYS_MemAllocCached(output %u, %uB) failed: 0x%x",
                    i, sz, static_cast<unsigned int>(ret));
            vbt_npu_close(npu);
            return nullptr;
        }
    }

    npu->io.pInputs = npu->in_bufs.data();
    npu->io.nInputSize = static_cast<uint32_t>(npu->in_bufs.size());
    npu->io.pOutputs = npu->out_bufs.data();
    npu->io.nOutputSize = static_cast<uint32_t>(npu->out_bufs.size());
    npu->io.nBatchSize = 1;
    npu->io.pIoSetting = nullptr;

    return npu;
}

int vbt_npu_info(vbt_npu_t *npu, int *in_w, int *in_h, int *num_outputs,
                 uint32_t *out_floats, int max_outputs, uint32_t *cmm_bytes) {
    if (npu == nullptr) {
        return VBT_ERR_INVALID;
    }
    if (in_w != nullptr) *in_w = npu->in_w;
    if (in_h != nullptr) *in_h = npu->in_h;
    const int n_out = static_cast<int>(npu->out_floats.size());
    if (num_outputs != nullptr) *num_outputs = n_out;
    if (out_floats != nullptr && max_outputs > 0) {
        const int copy_n = std::min(n_out, max_outputs);
        for (int i = 0; i < copy_n; ++i) {
            out_floats[i] = npu->out_floats[static_cast<size_t>(i)];
        }
    }
    if (cmm_bytes != nullptr) *cmm_bytes = npu->cmm_bytes;
    return VBT_OK;
}

int vbt_npu_run_pose_raw(vbt_npu_t *npu, const uint8_t *frame_data,
                         int frame_w, int frame_h, int frame_fmt,
                         float *out_flat_floats, size_t out_flat_cap,
                         float *out_scale_x, float *out_scale_y,
                         float *out_pad_x, float *out_pad_y,
                         char *err_buf, size_t err_cap) {
    if (npu == nullptr || npu->handle == nullptr || frame_data == nullptr ||
        out_flat_floats == nullptr || frame_w <= 0 || frame_h <= 0) {
        set_err(err_buf, err_cap, "invalid arguments to vbt_npu_run_pose_raw");
        return VBT_ERR_INVALID;
    }
    if (out_flat_cap < npu->total_out_floats) {
        set_err(err_buf, err_cap, "output float buffer too small: cap=%zu need=%zu",
                out_flat_cap, npu->total_out_floats);
        return VBT_ERR_NOMEM;
    }
    if (frame_fmt != VBT_FMT_RGB24 && frame_fmt != VBT_FMT_NV12) {
        set_err(err_buf, err_cap, "unsupported frame format %d", frame_fmt);
        return VBT_ERR_INVALID;
    }

    std::lock_guard<std::mutex> lock(npu->mu);
    const size_t required_in_bytes = static_cast<size_t>(npu->in_w) * static_cast<size_t>(npu->in_h) * 3;
    if (npu->in_bufs.empty() || npu->in_bufs[0].nSize < required_in_bytes) {
        set_err(err_buf, err_cap, "NPU input CMM buffer too small: %u < %zu",
                npu->in_bufs.empty() ? 0U : npu->in_bufs[0].nSize, required_in_bytes);
        return VBT_ERR_GENERAL;
    }

    auto *dst_rgb = static_cast<uint8_t *>(npu->in_bufs[0].pVirAddr);
    float scale_x = 1.0f;
    float scale_y = 1.0f;
    float pad_x = 0.0f;
    float pad_y = 0.0f;

    if (frame_w == npu->in_w && frame_h == npu->in_h) {
        if (frame_fmt == VBT_FMT_RGB24) {
            std::memcpy(dst_rgb, frame_data, required_in_bytes);
        } else {
            convert_nv12_direct_to_rgb24(frame_data, frame_w, frame_h, dst_rgb);
        }
    } else {
        const float sx = static_cast<float>(npu->in_w) / static_cast<float>(frame_w);
        const float sy = static_cast<float>(npu->in_h) / static_cast<float>(frame_h);
        const float scale = (sx < sy) ? sx : sy;
        const int new_w = std::max(1, std::min(npu->in_w, static_cast<int>(std::lround(frame_w * scale))));
        const int new_h = std::max(1, std::min(npu->in_h, static_cast<int>(std::lround(frame_h * scale))));
        const int px = (npu->in_w - new_w) / 2;
        const int py = (npu->in_h - new_h) / 2;

        if (frame_fmt == VBT_FMT_RGB24) {
            letterbox_rgb24(frame_data, frame_w, frame_h, dst_rgb, npu->in_w, npu->in_h, new_w, new_h, px, py);
        } else {
            letterbox_nv12_to_rgb24(frame_data, frame_w, frame_h, dst_rgb, npu->in_w, npu->in_h, new_w, new_h, px, py);
        }
        scale_x = static_cast<float>(new_w) / static_cast<float>(frame_w);
        scale_y = static_cast<float>(new_h) / static_cast<float>(frame_h);
        pad_x = static_cast<float>(px);
        pad_y = static_cast<float>(py);
    }

    int32_t ret = AX_SYS_MflushCache(npu->in_bufs[0].phyAddr, npu->in_bufs[0].pVirAddr, npu->in_bufs[0].nSize);
    if (ret != 0) {
        set_err(err_buf, err_cap, "AX_SYS_MflushCache failed: 0x%x", static_cast<unsigned int>(ret));
        return VBT_ERR_GENERAL;
    }

    ret = AX_ENGINE_RunSync(npu->handle, &npu->io);
    if (ret != 0) {
        set_err(err_buf, err_cap, "AX_ENGINE_RunSync failed: 0x%x", static_cast<unsigned int>(ret));
        return VBT_ERR_GENERAL;
    }

    size_t flat_offset = 0;
    for (size_t i = 0; i < npu->out_bufs.size(); ++i) {
        AX_ENGINE_IO_BUFFER_T &ob = npu->out_bufs[i];
        ret = AX_SYS_MinvalidateCache(ob.phyAddr, ob.pVirAddr, ob.nSize);
        if (ret != 0) {
            set_err(err_buf, err_cap, "AX_SYS_MinvalidateCache(output %zu) failed: 0x%x",
                    i, static_cast<unsigned int>(ret));
            return VBT_ERR_GENERAL;
        }
        const size_t n_floats = static_cast<size_t>(npu->out_floats[i]);
        std::memcpy(out_flat_floats + flat_offset, ob.pVirAddr, n_floats * sizeof(float));
        flat_offset += n_floats;
    }

    if (out_scale_x != nullptr) *out_scale_x = scale_x;
    if (out_scale_y != nullptr) *out_scale_y = scale_y;
    if (out_pad_x != nullptr) *out_pad_x = pad_x;
    if (out_pad_y != nullptr) *out_pad_y = pad_y;
    return VBT_OK;
}

int vbt_npu_run_pose_zerocopy(vbt_npu_t *npu, const uint8_t *frame_data,
                              int frame_w, int frame_h, int frame_fmt,
                              const float **out_ptrs, int max_outputs,
                              float *out_scale_x, float *out_scale_y,
                              float *out_pad_x, float *out_pad_y,
                              char *err_buf, size_t err_cap) {
    if (npu == nullptr || npu->handle == nullptr || frame_data == nullptr ||
        out_ptrs == nullptr || frame_w <= 0 || frame_h <= 0) {
        set_err(err_buf, err_cap, "invalid arguments to vbt_npu_run_pose_zerocopy");
        return VBT_ERR_INVALID;
    }
    if (max_outputs < static_cast<int>(npu->out_bufs.size())) {
        set_err(err_buf, err_cap, "out_ptrs capacity %d < %zu", max_outputs, npu->out_bufs.size());
        return VBT_ERR_NOMEM;
    }
    if (frame_fmt != VBT_FMT_RGB24 && frame_fmt != VBT_FMT_NV12) {
        set_err(err_buf, err_cap, "unsupported frame format %d", frame_fmt);
        return VBT_ERR_INVALID;
    }

    std::lock_guard<std::mutex> lock(npu->mu);
    const size_t required_in_bytes = static_cast<size_t>(npu->in_w) * static_cast<size_t>(npu->in_h) * 3;
    if (npu->in_bufs.empty() || npu->in_bufs[0].nSize < required_in_bytes) {
        set_err(err_buf, err_cap, "NPU input CMM buffer too small: %u < %zu",
                npu->in_bufs.empty() ? 0U : npu->in_bufs[0].nSize, required_in_bytes);
        return VBT_ERR_GENERAL;
    }

    auto *dst_rgb = static_cast<uint8_t *>(npu->in_bufs[0].pVirAddr);
    float scale_x = 1.0f;
    float scale_y = 1.0f;
    float pad_x = 0.0f;
    float pad_y = 0.0f;

    if (frame_w == npu->in_w && frame_h == npu->in_h) {
        if (frame_fmt == VBT_FMT_RGB24) {
            std::memcpy(dst_rgb, frame_data, required_in_bytes);
        } else {
            convert_nv12_direct_to_rgb24(frame_data, frame_w, frame_h, dst_rgb);
        }
    } else {
        const float sx = static_cast<float>(npu->in_w) / static_cast<float>(frame_w);
        const float sy = static_cast<float>(npu->in_h) / static_cast<float>(frame_h);
        const float scale = (sx < sy) ? sx : sy;
        const int new_w = std::max(1, std::min(npu->in_w, static_cast<int>(std::lround(frame_w * scale))));
        const int new_h = std::max(1, std::min(npu->in_h, static_cast<int>(std::lround(frame_h * scale))));
        const int px = (npu->in_w - new_w) / 2;
        const int py = (npu->in_h - new_h) / 2;

        if (frame_fmt == VBT_FMT_RGB24) {
            letterbox_rgb24(frame_data, frame_w, frame_h, dst_rgb, npu->in_w, npu->in_h, new_w, new_h, px, py);
        } else {
            letterbox_nv12_to_rgb24(frame_data, frame_w, frame_h, dst_rgb, npu->in_w, npu->in_h, new_w, new_h, px, py);
        }
        scale_x = static_cast<float>(new_w) / static_cast<float>(frame_w);
        scale_y = static_cast<float>(new_h) / static_cast<float>(frame_h);
        pad_x = static_cast<float>(px);
        pad_y = static_cast<float>(py);
    }

    int32_t ret = AX_SYS_MflushCache(npu->in_bufs[0].phyAddr, npu->in_bufs[0].pVirAddr, npu->in_bufs[0].nSize);
    if (ret != 0) {
        set_err(err_buf, err_cap, "AX_SYS_MflushCache failed: 0x%x", static_cast<unsigned int>(ret));
        return VBT_ERR_GENERAL;
    }

    ret = AX_ENGINE_RunSync(npu->handle, &npu->io);
    if (ret != 0) {
        set_err(err_buf, err_cap, "AX_ENGINE_RunSync failed: 0x%x", static_cast<unsigned int>(ret));
        return VBT_ERR_GENERAL;
    }

    for (size_t i = 0; i < npu->out_bufs.size(); ++i) {
        AX_ENGINE_IO_BUFFER_T &ob = npu->out_bufs[i];
        ret = AX_SYS_MinvalidateCache(ob.phyAddr, ob.pVirAddr, ob.nSize);
        if (ret != 0) {
            set_err(err_buf, err_cap, "AX_SYS_MinvalidateCache(output %zu) failed: 0x%x",
                    i, static_cast<unsigned int>(ret));
            return VBT_ERR_GENERAL;
        }
        out_ptrs[i] = static_cast<const float *>(ob.pVirAddr);
    }

    if (out_scale_x != nullptr) *out_scale_x = scale_x;
    if (out_scale_y != nullptr) *out_scale_y = scale_y;
    if (out_pad_x != nullptr) *out_pad_x = pad_x;
    if (out_pad_y != nullptr) *out_pad_y = pad_y;
    return VBT_OK;
}

void vbt_npu_close(vbt_npu_t *npu) {
    if (npu == nullptr) {
        return;
    }
    {
        std::lock_guard<std::mutex> lock(npu->mu);
        for (auto &b : npu->in_bufs) {
            if (b.pVirAddr != nullptr && b.phyAddr != 0) {
                AX_SYS_MemFree(b.phyAddr, b.pVirAddr);
                b.pVirAddr = nullptr;
                b.phyAddr = 0;
            }
        }
        for (auto &b : npu->out_bufs) {
            if (b.pVirAddr != nullptr && b.phyAddr != 0) {
                AX_SYS_MemFree(b.phyAddr, b.pVirAddr);
                b.pVirAddr = nullptr;
                b.phyAddr = 0;
            }
        }
        if (npu->handle != nullptr) {
            AX_ENGINE_DestroyHandle(npu->handle);
            npu->handle = nullptr;
        }
    }
    delete npu;
    engine_release();
    sys_release();
}

vbt_vo_t *vbt_vo_open(int width, int height, int fps, int flip, int mirror, int rotate,
                      char *err_buf, size_t err_cap) {
    if (width <= 0 || height <= 0 || fps <= 0) {
        set_err(err_buf, err_cap, "invalid VO display parameters %dx%d@%d", width, height, fps);
        return nullptr;
    }

    if (!sys_acquire(err_buf, err_cap)) {
        return nullptr;
    }

    auto *handle = new vbt_vo();
    handle->layer = 0;
    handle->width = width;
    handle->height = height;
    handle->vo = new maix::middleware::maixcam2::VO();

    maix::middleware::maixcam2::ax_vo_param_t vo_param;
    fill_songguo_vo_param(&vo_param);

    maix::err::Err e = handle->vo->init(&vo_param);
    if (e != maix::err::ERR_NONE) {
        set_err(err_buf, err_cap, "VO::init failed: err=%d", static_cast<int>(e));
        delete handle->vo;
        delete handle;
        sys_release();
        return nullptr;
    }

    int ch = handle->vo->get_unused_channel(handle->layer);
    if (ch < 0) {
        set_err(err_buf, err_cap, "VO::get_unused_channel(layer=%d) failed: ch=%d", handle->layer, ch);
        handle->vo->deinit();
        delete handle->vo;
        delete handle;
        sys_release();
        return nullptr;
    }

    maix::middleware::maixcam2::ax_vo_channel_param_t ch_param;
    std::memset(&ch_param, 0, sizeof(ch_param));
    ch_param.width = width;
    ch_param.height = height;
    /* AX_FORMAT_BGR888 (0xA5) interprets Go RGB24 [R, G, B] buffers with true color order. */
    ch_param.format_in = static_cast<int>(AX_FORMAT_BGR888);
    ch_param.format_out = static_cast<int>(AX_FORMAT_YUV420_SEMIPLANAR_VU);
    ch_param.fps = fps;
    ch_param.depth = 0;
    ch_param.mirror = mirror != 0 ? 1 : 0;
    ch_param.vflip = flip != 0 ? 1 : 0;
    ch_param.fit = 0;
    ch_param.rotate = rotate;
    ch_param.pool_num_in = -1;
    ch_param.pool_num_out = -1;

    e = handle->vo->add_channel(handle->layer, ch, &ch_param);
    if (e != maix::err::ERR_NONE) {
        set_err(err_buf, err_cap, "VO::add_channel(layer=%d, ch=%d, %dx%d@%d) failed: err=%d",
                handle->layer, ch, width, height, fps, static_cast<int>(e));
        handle->vo->deinit();
        delete handle->vo;
        delete handle;
        sys_release();
        return nullptr;
    }
    handle->ch = ch;

    AX_POOL_CONFIG_T pool_cfg;
    std::memset(&pool_cfg, 0, sizeof(pool_cfg));
    pool_cfg.MetaSize = 512;
    pool_cfg.BlkSize = static_cast<uint64_t>(width) * static_cast<uint64_t>(height) * 3ULL;
    pool_cfg.BlkCnt = 3;
    pool_cfg.IsMergeMode = 0;
    pool_cfg.CacheMode = 0;
    std::strncpy(reinterpret_cast<char *>(pool_cfg.PartitionName), "anonymous",
                 sizeof(pool_cfg.PartitionName) - 1);

    uint32_t pool_id = AX_POOL_CreatePool(&pool_cfg);
    if (pool_id == AX_INVALID_POOLID) {
        set_err(err_buf, err_cap, "AX_POOL_CreatePool(%dx%d RGB24) failed", width, height);
        handle->vo->del_channel(handle->layer, handle->ch);
        handle->vo->deinit();
        delete handle->vo;
        delete handle;
        sys_release();
        return nullptr;
    }
    handle->pool_id = pool_id;

    /* Enable Songguo / MaixCAM2 LCD backlight (PWM3 on pwmchip0, 10kHz, 70% duty). */
    auto write_sysfs = [](const char *path, const char *val) {
        std::ofstream ofs(path);
        if (ofs.is_open()) {
            ofs << val;
        }
    };
    write_sysfs("/sys/class/pwm/pwmchip0/export", "3");
    write_sysfs("/sys/class/pwm/pwmchip0/pwm3/enable", "0");
    write_sysfs("/sys/class/pwm/pwmchip0/pwm3/duty_cycle", "0");
    write_sysfs("/sys/class/pwm/pwmchip0/pwm3/period", "100000");
    write_sysfs("/sys/class/pwm/pwmchip0/pwm3/duty_cycle", "70000");
    write_sysfs("/sys/class/pwm/pwmchip0/pwm3/enable", "1");

    return handle;
}

int vbt_vo_push_rgb24(vbt_vo_t *vo, const uint8_t *rgb, size_t len,
                      char *err_buf, size_t err_cap) {
    if (vo == nullptr || rgb == nullptr) {
        set_err(err_buf, err_cap, "invalid arguments to vbt_vo_push_rgb24");
        return VBT_ERR_INVALID;
    }

    std::lock_guard<std::mutex> lock(vo->mu);
    if (vo->vo == nullptr || vo->ch < 0 || vo->pool_id == AX_INVALID_POOLID) {
        set_err(err_buf, err_cap, "VO display is closed");
        return VBT_ERR_INVALID;
    }
    const size_t expected = static_cast<size_t>(vo->width) * static_cast<size_t>(vo->height) * 3;
    if (len != expected) {
        set_err(err_buf, err_cap, "VO RGB24 buffer size mismatch: got=%zu want=%zu", len, expected);
        return VBT_ERR_INVALID;
    }

    try {
        maix::middleware::maixcam2::Frame frame(
            static_cast<int>(vo->pool_id),
            vo->width,
            vo->height,
            const_cast<uint8_t *>(rgb),
            static_cast<int>(len),
            AX_FORMAT_BGR888);
        maix::err::Err e = vo->vo->push(vo->layer, vo->ch, &frame);
        if (e != maix::err::ERR_NONE) {
            set_err(err_buf, err_cap, "VO::push(layer=%d, ch=%d) failed: err=%d",
                    vo->layer, vo->ch, static_cast<int>(e));
            return VBT_ERR_GENERAL;
        }
    } catch (...) {
        /* Transient pool exhaustion when all 3 blocks are in flight: drop frame cleanly. */
        set_err(err_buf, err_cap, "VO pool busy; dropping frame");
        return VBT_ERR_TIMEOUT;
    }
    return VBT_OK;
}

void vbt_vo_close(vbt_vo_t *vo) {
    if (vo == nullptr) {
        return;
    }
    {
        std::lock_guard<std::mutex> lock(vo->mu);
        if (vo->vo != nullptr) {
            if (vo->ch >= 0) {
                vo->vo->del_channel(vo->layer, vo->ch);
                vo->ch = -1;
            }
            vo->vo->deinit();
            delete vo->vo;
            vo->vo = nullptr;
        }
        if (vo->pool_id != AX_INVALID_POOLID) {
            AX_POOL_DestroyPool(vo->pool_id);
            vo->pool_id = AX_INVALID_POOLID;
        }
    }
    delete vo;

    /* Release PWM3 backlight cleanly so the system launcher can reclaim it on exit. */
    auto write_sysfs = [](const char *path, const char *val) {
        std::ofstream ofs(path);
        if (ofs.is_open()) {
            ofs << val;
        }
    };
    write_sysfs("/sys/class/pwm/pwmchip0/pwm3/enable", "0");
    write_sysfs("/sys/class/pwm/pwmchip0/unexport", "3");

    sys_release();
}

} // extern "C"
