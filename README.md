<div align="center">

![Mini VBT Logo](assets/logo_master.png)

# Mini VBT

**百元松果派打造的免贴标、60/120FPS 边缘 VBT + 全双工 AI 力量教练 + Google Health 闭环**

[![Platform](https://img.shields.io/badge/Hardware-PineaCAM%20AX620E%20(512MB)-0ea5e9)](#真机性能与盲测门禁指标)
[![Runtime](https://img.shields.io/badge/Runtime-Single%20Go%2BCGo%20Binary%20(Zero%20Python)-10b981)](#系统架构)
[![Capture](https://img.shields.io/badge/Capture-119.85%20FPS%20%7C%2042.25%20MB%20RSS-f59e0b)](#真机性能与盲测门禁指标)
[![AI Coach](https://img.shields.io/badge/AI%20Coach-MiniCPM--o--5.5%20%2B%20MiniCPM--V--4.7%20%2B%20VoxCPM2-8b5cf6)](#系统架构)
[![Tools](https://img.shields.io/badge/O5%20Harness%20%26%20MCP-14%20Tools-ec4899)](#o5-harness-与-mcp-工具集成14-个标准工具)
[![Health](https://img.shields.io/badge/Google%20Health-Offline--First%20Outbox%20Sync-2563eb)](#3-分钟配置-google-health-oauth-与弱网分流代理)

</div>

---

**Mini VBT** 是一款面向 **松果派 PineaCAM（MaixCAM2 / AX620E / 512MB RAM / `ov_os04d10` 120FPS / 3.2 TOPS NPU）** 从零打造的开源边缘速度依从训练（Velocity-Based Training, VBT）与关节活动度（ROM）力量教练系统。

全栈采用 **Go + 极薄 CGo 胶水层单二进制架构**，零 Python 运行时、零 OpenCV 依赖，在 512 MB 内存的百元端侧设备上实现 **免贴标杠铃测速、60/120FPS 实时采集、首页图标一键启动、双轨多模态 AI 力量教练、14 个 O5 Harness / MCP 标准工具** 以及 **弱网友好的 Google Health 生理准备度双向闭环**。

---

## 为什么做 Mini VBT：痛点对比

| 维度 | 传统商业 VBT（GymAware / Vitruve 等） | **Mini VBT on PineaCAM** |
| :--- | :--- | :--- |
| **硬件成本** | ¥2,000 – ¥15,000+，高门槛专有硬件 | **百元级松果派（MaixCAM2 / AX620E）**，开源可复现 |
| **追踪方式** | 物理拉线、反光贴标或杠铃端捆绑专用传感器 | **完全免贴标（Markerless）**：视觉杠铃追踪 + YOLO11n-Pose 骨架门控 + IMU 重力倾角自动校正（世界系 `+Z` 向上） |
| **帧率与边缘算力** | 多依赖手机 App 或封闭嵌入式固件 | **119.85 FPS** 360p 裸采 / **59.81 FPS** 解耦 LCD 预览 / **10.31 ms P50** 零拷贝 NPU |
| **内存与部署形态** | 封闭黑盒或重型移动端 App | **单 Go+CGo 二进制**，常驻内存 **42.25 MB**（≤ 45 MB 红线），**松果派首页应用一键启动** + 640×480 VO 触控 HUD + 局域网手机看板 |
| **实时 AI 力量教练** | 仅展示数字曲线，无实时交互式教练 | **双轨多模态教练**：全双工 `MiniCPM-o-5.5` 实时语音/视觉对话与 Function Calling + 组间自主负荷处方 |
| **动作视觉复盘 & 语音播报** | 无或需人工录制回看 | **`MiniCPM-V-4.7-35B-A3B`** 组末关键帧姿态诊断 + **`VoxCPM2`** 语音实时播报每组均速与 VL% 停组预警 |
| **健康数据与恢复闭环** | 与睡眠/HRV/静息心率割裂 | **Google Health REST v4 离线优先双向同步**（睡眠/HRV/心率驱动恢复建议 + Outbox 断点续传 + 本地 `POST /v1/health/ingest` 免 OAuth 推送） |
| **Agent 开放生态** | 无标准 Agent 工具协议 | 原生暴露 **14 个 O5 Harness HTTP & MCP JSON-RPC 2.0 工具**，天然融入语音与多模态 Agent 编排 |

---

## 系统架构

```mermaid
flowchart LR
    subgraph HW["AX620E 边缘硬件层 (Go + 极薄 CGo)"]
        CAM["ov_os04d10 摄像头\n640x360@120 / 640x480@60"]
        NPU["YOLO11n-Pose NPU\nlibax_engine 3.2 TOPS 零拷贝"]
        IMU["板载 IMU\n静止重力 Pitch/Roll 自动校正"]
        LCD["VO LCD 640x480\n零分配 HUD + 触控/按键控制"]
    end

    subgraph CORE["边缘视觉与运动学引擎"]
        TRK["Markerless 杠铃追踪\n450mm 标定 + 1-Euro Filter"]
        VBT["VBT / ROM 运动学引擎\nMV / PV / 动态功率 / VL% / 关节角"]
        DB["SQLite 本地存储\nsessions / sets / reps / rom / hr"]
        BUS["CoachEventBus\n动作事件 / VL% 停组预警 / 关键帧捕获"]
    end

    subgraph AI["双轨多模态 AI 教练 (ModelBest MAP)"]
        RT["全双工实时轨\nMiniCPM-o-5.5 WebSocket (Omni/Audio)\nRealtime Function Calling"]
        REST["异步复盘与播报轨\nMiniCPM-V-4.7-35B-A3B 视觉动作复盘\nMiniCPM5-15B-A2.5B 周期总结 + VoxCPM2 TTS"]
    end

    subgraph API["开放工具与交互层"]
        TOOLS["14 个标准工具\nO5 Harness (/harness/tools)\nMCP Server (/mcp)"]
        WEB["gRPC + grpc-gateway (/v1/*)\n嵌入式局域网 Web / WebView 看板"]
        AUD["音频调度器\nWeb 播报 (默认) / 可选板端 ALSA"]
    end

    subgraph HEALTH["Google Health 离线优先闭环"]
        OUTBOX["Offline-First Outbox\n指数退避重试 + 独立代理分流"]
        GAPI["Google Health REST API v4\n睡眠 / HRV / 静息心率 <-> 训练记录"]
        INGEST["本地 Companion 推送\nPOST /v1/health/ingest"]
    end

    CAM --> TRK
    CAM --> LCD
    NPU --> TRK
    NPU --> VBT
    IMU --> VBT
    TRK --> VBT
    VBT --> DB
    VBT --> BUS
    VBT --> LCD

    BUS --> RT
    BUS --> REST
    RT <--> TOOLS
    REST --> TOOLS
    REST --> AUD
    RT --> AUD

    TOOLS <--> VBT
    TOOLS <--> OUTBOX
    VBT --> WEB
    OUTBOX <--> GAPI
    INGEST --> OUTBOX
```

---

## 真机性能与盲测门禁指标

所有性能数据均在 **松果派 PineaCAM（AX620E / 512 MB RAM）真机** 实测获得，拒绝估算与模拟数字：

| 评测维度 | 实测指标 | 设计目标 / 红线 | 实现说明 |
| :--- | :--- | :--- | :--- |
| **高速裸采帧率（360p120）** | **`119.85 FPS`** | ≥ 115 FPS | CGo 直调 `libmaixcam_lib.so`（`ov_os04d10` 640×360） |
| **解耦实时 LCD 预览帧率** | **`59.81 FPS`** | ≥ 55 FPS | 采集、VO LCD 显示与 NPU/追踪流水线完全解耦 |
| **YOLO11n-Pose NPU 推理延迟** | **`10.31 ms`（P50） / `11.34 ms`（P95）** | ≤ 15 ms | `libax_engine.so` VNPU 零拷贝推理 |
| **常驻内存占用（VmRSS）** | **`42.25 MB`** | ≤ 45 MB | 单 Go+CGo 二进制，`GOGC=35` + `GOMEMLIMIT=15MiB` |
| **CMM 显存泄漏** | **`0 KB`** | 0 KB | 连续长稳压测期间 CMM 内存零泄漏 |
| **LCD HUD 渲染分配** | **`0 allocs/op`** | 0 allocs/op | 预分配帧缓冲与位图字体渲染，杜绝 GC 停顿 |

> **可复现盲测门禁（`vbt-eval`）**：项目内置与回归测试同源的 `cmd/vbt-eval` 评测器，支持 `dev`（单片段诊断 + 失败帧导出）、`gate`（全集 SHA-256 校验 + 结合板端性能 JSON 的门禁判定）与 `board`（板端算力基准采样）三种模式，并自动生成 `repro_cmd.txt` 确保每次评测 100% 可复现。

---

## 快速开始与完整复现指南

### 1. 本机离线回放（Mock 零密钥 & 面壁 MAP 真模型）

```bash
# 1. 编译本机可执行文件
make build

# 2. 准备公开深蹲回放样例（或指定本地视频：./scripts/prepare_replay.sh --input /path/to/squat.mp4）
make replay-data

# 3A. 零密钥 Mock 模式启动（开箱体验 VBT / ROM / Web 看板 / Harness / MCP）
./bin/mini-vbt \
  -config configs/mini-vbt.example.yaml \
  -hal-mode replay \
  -replay-dir testdata/replays/squat_sample

# 3B. 接入面壁 MAP 多模态教练启动（严禁将真实 Key 写入仓库，统一通过环境变量注入）
cp configs/mini-vbt.example.yaml configs/mini-vbt.yaml
# 可在 configs/mini-vbt.yaml 中将 llm.provider 改为 "map"，或通过 -llm-provider map 启动参数覆盖
export MODELBEST_API_KEY="your_modelbest_map_api_key"
./bin/mini-vbt \
  -config configs/mini-vbt.yaml \
  -hal-mode replay \
  -replay-dir testdata/replays/squat_sample \
  -llm-provider map
```

启动后即可访问：
- 局域网 / 手机 Web 看板：`http://127.0.0.1:8080/`
- O5 Harness 工具列表：`http://127.0.0.1:8080/harness/tools`
- MCP JSON-RPC 2.0 端点：`http://127.0.0.1:8080/mcp`
- gRPC 服务：`127.0.0.1:50051`

> 完整配置字段说明见 [configs/mini-vbt.example.yaml](configs/mini-vbt.example.yaml)，内置已验证的 MAP 模型 ID：`MiniCPM5-15B-A2.5B`、`MiniCPM-V-4.7-35B-A3B`、`VoxCPM2` 与全双工 `MiniCPM-o-5.5`。

---

### 2. 松果派 AX620E CGo 交叉编译与首页应用一键安装

前置条件：本机已安装 `zig`（用于 `aarch64-linux-gnu.2.35` CGo 交叉编译）且 `~/.ssh/config` 已配置 `songguo` 主机。

```bash
# 1. 首次从松果派同步板端动态库到 .maixpy/sysroot（只读拉取）
make sync-sysroot

# 2. Zig CGo 交叉编译 AX620E ARM64 单二进制（产出 bin/mini-vbt-ax620e-arm64）
make build-ax620e

# 3. 安全检查 + 部署到隔离目录 /root/mini-vbt 并一键注册松果派首页应用（/maixapp/apps/mini_vbt/）
./scripts/deploy_songguo.sh --install-app
```

**部署安全保证**：
- `scripts/deploy_songguo.sh` 部署前会只读检查 `/maixapp/modelbest/run/busy` 硬件占用锁，发现活跃进程会立即安全中止；
- 二进制与配置仅部署至隔离目录 `/root/mini-vbt`，首页图标包仅写入 `/maixapp/apps/mini_vbt/` 并刷新 `app.info`，绝不触碰其他预装目录或板端凭据；
- 支持 `--dry-run` 预演、`--check` 状态检查与 `--uninstall-app` 一键无痕卸载首页图标。

**板端常用启动命令**：

```bash
# 标准 640x480 实时 LCD 触控 HUD 模式（与首页图标启动一致）
ssh songguo "cd /root/mini-vbt && ./mini-vbt -config /root/mini-vbt/config.yaml -lcd"

# 可选：启用板端 ALSA 扬声器直出语音提示（仅在未与 O5 前台音频冲突时开启；默认走 Web 播报）
ssh songguo "cd /root/mini-vbt && ./mini-vbt -config /root/mini-vbt/config.yaml -lcd -board-audio"
```

---

### 3. 盲测评估门禁（`vbt-eval`）

```bash
# 编译本机与 ARM64 评测二进制
make build-eval
make build-eval-arm64

# 开发模式：快速评估回放清单并输出逐帧 CSV 与失败帧诊断
./bin/vbt-eval -mode dev -manifest <manifest.json> -out eval-out/dev

# 门禁模式：校验全部视频/PTS SHA-256，并联合板端性能报告执行全项门禁判定
./bin/vbt-eval -mode gate -manifest <manifest.json> -perf <board_perf.json> -out eval-out/gate

# 板端性能采样模式（在松果派上运行 vbt-eval-linux-arm64 生成 perf.json）
./vbt-eval-linux-arm64 -mode board -manifest <manifest.json> -out eval-out/board
```

---

### 4. O5 Harness 与 MCP 工具集成（14 个标准工具）

`mini-vbt` 通过统一注册表同时暴露 **O5 Harness HTTP Action**（`GET /harness/tools`、`POST /harness/tools/{name}`）与 **MCP JSON-RPC 2.0**（`POST /mcp`），并与内置 `MiniCPM-o-5.5` / `MiniCPM-V-4.7` Function Calling 共享同一套 14 工具契约（完整 Manifest 见 [configs/o5_tools.example.json](configs/o5_tools.example.json)）：

| 分类 | 工具名称 | 核心能力 |
| :--- | :--- | :--- |
| **训练控制（4）** | `set_config` / `start_set` / `stop_set` / `end_session` | 配置动作/负荷/VL% 阈值、启停训练组、结束会话并生成跨周期战报 |
| **状态与分析（4）** | `get_live_status` / `get_recovery_advice` / `export_session_report` / `query_history` | 实时速度与 ROM 遥测、组间恢复建议、跨周 Markdown 战报、历史组检索 |
| **多模态 AI 教练（4）** | `capture_snapshot` / `prescribe_next_set` / `analyze_set_form` / `speak_cue` | 实时抓帧、基于速度/VL%/恢复度自动处方下一组负荷、多模态动作诊断、语音播报 |
| **Google Health 闭环（2）** | `get_health_readiness` / `sync_session_to_google_health` | 拉取睡眠/HRV/静息心率准备度、同步已完成训练或触发 Outbox 批量重试 |

快速验证调用示例：

```bash
# 查看 14 个工具完整 JSON Schema
curl -s http://127.0.0.1:8080/harness/tools | jq '.tools | length'

# 通过 Harness 配置深蹲 100kg、20% VL 停组阈值并开组
curl -s -X POST http://127.0.0.1:8080/harness/tools/start_set \
  -H 'Content-Type: application/json' \
  -d '{"config":{"exercise":"squat","load_kg":100,"velocity_loss_threshold_pct":20,"enable_rom":true}}'

# 通过 MCP JSON-RPC 2.0 列出全部工具
curl -s -X POST http://127.0.0.1:8080/mcp \
  -H 'Content-Type: application/json' \
  -d '{"jsonrpc":"2.0","id":1,"method":"tools/list","params":{}}'
```

> **与 O5 前台音频协同**：`configs/o5_tools.example.json` 声明 `"foreground": {"mode": "audio"}`，由 O5 统一调度麦克风/扬声器与回声消除；`mini-vbt` 专注独占摄像头与 NPU 并维护 `/maixapp/modelbest/run/busy` PID 标记。

---

### 5. 3 分钟配置 Google Health OAuth 与弱网分流代理

Mini VBT 的 Google Health 集成采用 **Offline-First 离线优先设计**：所有 OAuth 令牌与待上传训练记录本地持久化于 `data/google_health_state.json`，即便在健身房地下室断网或 Google 接口不可达，也**绝不阻塞边缘测速、绝不向前端抛 500**。

#### Step 1：创建 OAuth 2.0 凭据（1 分钟）
1. 在 Google Cloud Console 启用 Google Health API，创建 **OAuth 2.0 Web Application** 客户端；
2. 将授权回调地址加入 Authorized redirect URIs：
   - 本机调试：`http://127.0.0.1:8080/v1/health/google/callback`
   - 松果派真机：`http://<板卡局域网IP>:8080/v1/health/google/callback`（同步修改 YAML 中 `google_health.redirect_url`）。

#### Step 2：注入环境变量与独立代理分流（1 分钟）
仅通过环境变量注入密钥，**禁止写入配置文件或提交到 Git**：

```bash
export GOOGLE_HEALTH_CLIENT_ID="your-client-id.apps.googleusercontent.com"
export GOOGLE_HEALTH_CLIENT_SECRET="your-client-secret"

# 可选：独立代理分流（仅作用于 Google Health OAuth/API 流量，不影响国内 MAP 模型与局域网访问）
# 支持 http://、https:// 或 socks5://，也可在 configs/mini-vbt.yaml 的 google_health.proxy_url 中配置
export GOOGLE_HEALTH_PROXY="http://127.0.0.1:7890"
```

#### Step 3：完成授权、连通性探测与 Outbox 断点续传（1 分钟）

```bash
# 1. 探测 Google Health 连通性（快速 2.5s 建连超时，不阻塞主链路）
curl -s -X POST http://127.0.0.1:8080/v1/health/google/probe

# 2. 在浏览器打开授权链接（或点击 Web 看板中的「连接 Google Health」按钮）
open "http://127.0.0.1:8080/v1/health/google/auth?redirect=1"

# 3. 查看授权状态、缓存准备度与 Outbox 队列状态
curl -s http://127.0.0.1:8080/v1/health/google/status

# 4. 断网期间自动落盘 Outbox；网络恢复后自动指数退避重传（30s -> 1800s），也可一键手动补传
curl -s -X POST http://127.0.0.1:8080/v1/health/google/retry-outbox
```

#### 免 OAuth / 离线本地 Companion 模式（`POST /v1/health/ingest`）
如果当前环境无 Google 账号或不便配置代理，手机端 Health Connect 伴侣应用或穿戴设备桥接脚本可直接向局域网内的 Mini VBT 推送生理快照，立即参与组间恢复度评估与 AI 负荷处方：

```bash
curl -s -X POST http://127.0.0.1:8080/v1/health/ingest \
  -H 'Content-Type: application/json' \
  -d '{
    "source": "health_connect_companion",
    "latest_hr_bpm": 78,
    "resting_hr_bpm": 56,
    "hrv_rmssd_ms": 64.5,
    "sleep_duration_min": 455
  }'
```

---

## 目录结构与开发文档

```text
mini-vbt/
├── api/proto/minivbt/v1/       # Protobuf / gRPC / grpc-gateway 契约定义
├── assets/logo_master.png      # 16-bit 像素风举重机器人官方 Logo
├── cmd/
│   ├── mini-vbt/               # 边缘主程序入口（Go + CGo 单二进制）
│   └── vbt-eval/               # 同源盲测评估与门禁工具（dev / gate / board）
├── configs/
│   ├── mini-vbt.example.yaml   # 全量配置模板（含 MAP / Audio / Agent / Google Health）
│   └── o5_tools.example.json   # O5 Harness 14 工具声明清单
├── internal/
│   ├── assemble/               # 依赖装配与应用生命周期编排
│   ├── audio/                  # Web 语音播报与可选板端 ALSA 调度器
│   ├── coach/                  # CoachEventBus、关键帧抓取、自动负荷调节与双轨 AI 教练
│   ├── hal/                    # AX620E CGo 桥接（Camera/NPU/IMU/VO LCD）、Mock/Replay、忙碌锁
│   ├── harness/                # 14 工具注册表、O5 Harness HTTP & MCP JSON-RPC 2.0 服务
│   ├── health/                 # Google Health REST v4 客户端、Offline-First Outbox、本地 Ingest
│   ├── kinematics/             # VBT（MV/PV/功率/VL%）与 ROM 关节活动度引擎
│   ├── llm/                    # 多模态 LLM 抽象（MAP REST + MiniCPM-o-5.5 Realtime + OpenAI 兼容）
│   ├── model/                  # 世界系 +Z 物理模型、配置校验、战报结构
│   ├── server/                 # gRPC + grpc-gateway + 实时遥测流 Hub
│   ├── session/                # 训练会话状态机、停组预警、恢复建议与跨周战报
│   ├── storage/                # SQLite 轻量本地持久化
│   ├── ui/                     # 零分配 640x480 VO LCD 触控 HUD
│   └── vision/                 # 免贴标杠铃追踪、450mm 标定、1-Euro Filter、骨骼解析
├── packaging/songguo_app/      # 松果派首页应用包（app.yaml / icon.png / mini_vbt）
├── scripts/                    # 离线回放准备与松果派安全部署脚本
└── web/                        # go:embed 嵌入式局域网 Web / Android WebView 看板
```

- 完整里程碑、物理坐标系红线与公开测试数据集清单请参阅 [docs/ROADMAP.md](docs/ROADMAP.md)。
- 本地单测与竞态检查：`make test`（支持按里程碑运行 `make test-m1` ~ `make test-m4`）。
