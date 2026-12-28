# mini-vbt Development Roadmap

> 基于松果派 PineaCAM（MaixCAM2 / AX620E / 512MB RAM / `ov_os04d10` 120FPS / 3.2 TOPS NPU）复刻 Output Sports 核心能力（VBT 杠铃测速 + ROM 关节活动度评估），融合 Agent Harness 与独立多模态 LLM 抽象层。

## 架构红线与全局约定

- **技术栈**：Go 主程序 + 极薄 C 胶水层（CGo 直调 `/opt/lib/libax_*.so` 与 `/usr/lib/libmaixcam_lib.so`），单二进制部署；禁用 Python 运行时与 OpenCV / gocv 等重型依赖。
- **内存目标**：常驻内存 ≤ 45 MB（适配板端 512MB RAM / 447MB Linux 可用内存）。
- **物理坐标系**：世界坐标系统一 **`+Z` 垂直向上**，单位固定 **`m`、`m/s`、`m/s²`**；支持通过 IMU 静止重力方向自动校正相机放在地面或三脚架上的仰拍（Pitch）与侧倾（Roll）倾角误差。
- **对外接口规范**：所有面向前端与外部调用（O5 Harness / CLI）的接口统一通过 `api/proto/minivbt/v1/` 使用 **Protobuf + gRPC + grpc-gateway** 定义，优先走 RPC，Server 层不再手写自定义 REST 接口。
- **单调时钟**：时间戳全链路统一 **`int64` 纳秒（`CLOCK_MONOTONIC`）**。
- **Go 编码规范**：
  - `internal/assemble` 中所有方法均为**可导出（Exported）**。
  - **全部代码注释统一使用英文（English comments）**。
  - Go Module：`github.com/ekreke/mini-vbt`。
- **硬件独占协调**：O5 Harness 采用 `"foreground.mode": "audio"`（独占麦/扬声器 + 回声消除），`mini-vbt` 独占摄像头与 NPU，运行时写入 `/maixapp/modelbest/run/busy` PID 标记。

---

## 里程碑与子任务拆解

### M0：仓库骨架初始化
- [x] `M0.1` 在 `/Users/john/dev/ekreke/mini-vbt` 切换至 `develop` 分支
- [x] `M0.2` 创建 `.gitignore`（忽略 `.agents/skills/` 与大体积回放包），将开发包中的 `pineacam` 与 `maixpy` Skill 复制到 `.agents/skills/`
- [x] `M0.3` `mkdir -p` 创建全部目录并 `touch` 创建空文件骨架
- [x] `M0.4` 写入本路线图文档 `docs/ROADMAP.md`

**验收标准**：目录树完整匹配；`git status` 不追踪 `.agents/skills/`；全部代码文件为空占位。

---

### M1：基础底座与 HAL / 离线回放
- [x] `M1.1` 初始化 `go.mod`（`github.com/ekreke/mini-vbt`）、`Makefile`、`README.md` 与 `internal/clock/monotonic.go`
- [x] `M1.2` 定义 `internal/model/{types,config,report}.go`（`+Z` 向上物理量、IMU 重力倾角自动校正模型、训练组配置、战报模型）
- [x] `M1.3` 实现 `internal/hal/{hal,hal_mock,hal_replay,busy_lock}.go`（统一 `Camera`/`NPU`/`IMU` 接口、零 OpenCV 离线帧流回放驱动、PID 忙碌锁）
- [x] `M1.4` 编写 `scripts/prepare_replay.sh`，拉取 1 条公开深蹲样例视频（见下方清单）转码为 `640×480` 帧流 + `meta.json` 并验证本机回放
- [x] `M1.5` 定义 `api/proto/minivbt/v1/{common,service}.proto` 与 `buf.yaml`/`buf.gen.yaml`，通过 gRPC + grpc-gateway 生成统一对外 RPC 契约代码

**验收标准**：`make proto` 与 `go test -race ./internal/clock ./internal/model ./internal/hal` 全绿；本机可通过 `ReplayCamera` 按准确帧率步进回放视频帧。

---

### M2：VBT（模块 A）与 ROM（模块 C）核心引擎
- [x] `M2.1` 实现 `internal/vision/{calibration,vbt_tracker,pose_parser}.go`（450mm 标准杠铃片像素-米标定、纯 Go 1€ Filter 低通平滑追踪、Halpe-26 含脚部 6 点与 COCO17 兼容骨骼解析）
- [x] `M2.2` 实现 `internal/kinematics/vbt_engine.go`（离心优先 + 硬拉向心优先相位切分、MV/PV、动态功率 $P=m(g+a_z)v_z$、Bar Path 降采样轨迹、速度流失率 VL%）
- [x] `M2.3` 实现 `internal/kinematics/rom_engine.go`（髋/膝/Halpe-26 真实踝背屈/肩关节角度、深蹲深度与单侧遮挡自适应对称性）
- [x] `M2.4` 编写 L1 合成运动学真值单测（`testdata/fixtures/`）与 L2 公开深蹲视频回放回归测试（`scripts/prepare_annotations.py` + `squat_sample_annotations.jsonl`）

**验收标准**：合成真值测试速度与角度误差 `< 1%`；`go test -race ./internal/vision ./internal/kinematics` 全绿。

---

### M3：多模态 LLM 抽象层与会话/存储闭环
- [x] `M3.1` 实现 `internal/llm/{provider,multimodal,mock_client}.go`（统一抽象 Chat / Vision / Audio / ToolCall 能力）
- [x] `M3.2` 实现 `internal/llm/{map_client,openai_compat}.go`（对接面壁 MAP `MiniCPM-V` / `VoxCPM2` / `MiniCPM5` 及第三方 OpenAI 兼容多模态模型）
- [x] `M3.3` 实现 `internal/storage/{store,sqlite_store}.go`（`sessions` / `sets` / `reps` / `rom_records` / `hr_samples` 表结构与历史周期查询）
- [x] `M3.4` 实现 `internal/session/{manager,recovery,reporter}.go`（VL% 阈值停组判断、组间恢复建议与 Fitbit Air 心率扩展口、跨周期战报对比生成）

**验收标准**：Mock LLM + SQLite 联调通过；可自动生成对比上周同动作有效容量、平均速度趋势与 VL% 达标组数的 Markdown/卡片战报。

---

### M4：Agent Harness 工具服务与局域网 Web 看板
- [x] `M4.1` 实现 `internal/harness/{tools,http_handler,mcp_handler}.go` 与 `configs/o5_tools.example.json`（暴露 `set_config`、`get_live_status`、`get_recovery_advice`、`export_session_report`、`query_history` 及会话控制工具）
- [x] `M4.2` 实现 `internal/server/{router,hub}.go` 与 `web/dist/index.html`（直接注册 Proto 生成的 gRPC + grpc-gateway Handler，`go:embed` 打入单二进制，适配手机浏览器与 Android App WebView）
- [x] `M4.3` 实现 `internal/assemble/app.go`（全部方法可导出）与 `cmd/mini-vbt/main.go`（优雅退出与信号处理）

**验收标准**：`curl` 模拟 O5 Harness 调用工具接口生效；手机浏览器 / WebView 实时展示速度曲线、杠铃轨迹、ROM 角度与战报卡片。

---

### M5：松果派 CGo 真机对接与 120FPS 性能压测（已完成）
- [x] `M5.1` 实现 `internal/hal/{ax_bridge.h,ax_bridge.cpp,hal_ax620e.go,hal_ax620e_stub.go,yolo11_pose_decode.go,imu_ax620e.go}`，极薄 C/C++ 胶水层直调 `libax_engine.so`（`yolo11n_pose` VNPU 零拷贝）与 `libmaixcam_lib.so`（`ov_os04d10` 30/60/120FPS）
- [x] `M5.2` 实现 `internal/hal/recorder.go`（一键录包，同时兼容 `ReplayCamera` 与 `vbt-eval`）与 `scripts/deploy_songguo.sh`（仅部署至隔离目录，不修改板端预装目录）
- [x] `M5.3` 松果派真机执行 L2 离线视频回放与 L3 桌面 120FPS 压测，验证 `119.85 FPS` 裸采 / `72–93.5 FPS` 整机采集、CGo NPU 延迟 `P50 10.31ms / P95 11.34ms`、常驻内存 `37.2 MB`（≤ 45MB）、CMM 0 泄漏及 `/maixapp/modelbest/run/busy` 锁行为

**验收标准**：单二进制部署至 `songguo`，无需 Python 或 OpenCV。已完成 L2 回放与 L3 真机压测，验证 120FPS 采集稳定性、常驻内存 ≤ 45MB 和硬件独占锁行为，记录 NPU 推理延迟。

---

## 待定事项：主动提醒与语音播报

M5 真机验收完成后，再根据实拍和训练体验决定是否实施及排期。以下事项不纳入 M4、M5 验收。现有 VL% 停组判断、实时遥测和组间恢复建议保持不变。

- **训练事件与 Web 提醒（原 M4.4）**：通过 Proto 定义 `vl_stop_recommended`、`set_completed`、`rest_ready` 等事件和订阅 RPC。由 Hub 向看板推送提醒卡片，支持可选提示音、边沿触发和冷却去重。通过 `AppConfig.alerts` 管理总开关、分项开关、冷却时间和播报通道。默认启用 Web 提醒，关闭本地扬声器直写。
- **板端语音播报（原 M5.4）**：优先由 O5 统一调度扬声器和回声消除。可评估复用 `llm.Provider.SynthesizeSpeech` 及离线提示音缓存。仅在与 O5 前台音频不冲突时启用本地播放，禁止绕过 O5 互斥占用声卡。

如后续启用，验证每次触发停组阈值时看板无需轮询即可收到一次提醒，且语音播报不会抢占 O5 音频设备或引发回声误唤醒。

---

## 离线测试视频与公开数据集清单

| 类别 | 资源 | 内容 | 适用场景 |
| :--- | :--- | :--- | :--- |
| HuggingFace | [`webbrain-one/gym-exercises`](https://huggingface.co/datasets/webbrain-one/gym-exercises) | 健身动作示范视频（`.mp4`/`.webm`，含深蹲） | ROM 姿态评估回归 |
| HuggingFace | [`RickyRiccio/Real_Time_Exercise_Recognition_Dataset`](https://huggingface.co/datasets/RickyRiccio/Real_Time_Exercise_Recognition_Dataset) | 真实 + 合成实时健身视频（Squat / Barbell Curl / Shoulder Press） | ROM + 动作计数鲁棒性 |
| HuggingFace | [`linoyts/wan_doing_single_squat`](https://huggingface.co/datasets/linoyts/wan_doing_single_squat) | 负重杠铃深蹲视频片段 | VBT + ROM 深蹲冒烟 |
| GitHub | [`NeythonLecStreitz/BarbellTrackingCode`](https://github.com/NeythonLecStreitz/BarbellTrackingCode) | 内含 `test_squat.mov` 杠铃深蹲样例 | VBT 首条端到端验证 |
| GitHub | [`kostecky/VBT-Barbell-Tracker`](https://github.com/kostecky/VBT-Barbell-Tracker) | 内含 `press.mp4` 杠铃追踪样例 | VBT 速度基准对照 |
| 扩展标注集 | Roboflow Universe (`Barbell Tracker`) / `Fitness-AQA` | 杠铃片目标检测标注与深蹲质量评估 | 二期微调专用 `yolo11n_barbell.axmodel` |
