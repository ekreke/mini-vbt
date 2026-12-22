#!/usr/bin/env bash
set -euo pipefail

# Default public squat sample from docs/ROADMAP.md (NeythonLecStreitz/BarbellTrackingCode).
DEFAULT_URL="https://raw.githubusercontent.com/NeythonLecStreitz/BarbellTrackingCode/master/test_squat.mov"
OUT_DIR="testdata/replays/squat_sample"
INPUT_FILE=""
URL="$DEFAULT_URL"
PIXEL_FORMAT="rgb24"
FPS="30"
WIDTH="640"
HEIGHT="480"

usage() {
  cat <<EOF
Usage: $0 [options]

Downloads (or reads a local) squat sample video and transcodes it into a
zero-OpenCV fixed-size raw frame stream + meta.json for hal.ReplayCamera.

Options:
  --input <file>        Use a local video file instead of downloading
  --url <url>           Source video URL (default: ${DEFAULT_URL})
  --out <dir>           Output directory (default: ${OUT_DIR})
  --format <rgb24|nv12> Output raw pixel format (default: ${PIXEL_FORMAT})
  --fps <num>           Output frame rate (default: ${FPS})
  --width <num>         Output frame width (default: ${WIDTH})
  --height <num>        Output frame height (default: ${HEIGHT})
  -h, --help            Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --input)  INPUT_FILE="$2"; shift 2 ;;
    --url)    URL="$2"; shift 2 ;;
    --out)    OUT_DIR="$2"; shift 2 ;;
    --format) PIXEL_FORMAT="$2"; shift 2 ;;
    --fps)    FPS="$2"; shift 2 ;;
    --width)  WIDTH="$2"; shift 2 ;;
    --height) HEIGHT="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage; exit 1 ;;
  esac
done

case "$PIXEL_FORMAT" in
  rgb24)
    FRAME_BYTES=$(( WIDTH * HEIGHT * 3 ))
    ;;
  nv12)
    if (( WIDTH % 2 != 0 || HEIGHT % 2 != 0 )); then
      echo "Error: nv12 requires even width and height, got ${WIDTH}x${HEIGHT}" >&2
      exit 1
    fi
    FRAME_BYTES=$(( WIDTH * HEIGHT * 3 / 2 ))
    ;;
  *)
    echo "Error: unsupported pixel format '${PIXEL_FORMAT}' (use rgb24 or nv12)" >&2
    exit 1
    ;;
esac

mkdir -p "$OUT_DIR"

SOURCE_LABEL=""
if [[ -n "$INPUT_FILE" ]]; then
  if [[ ! -f "$INPUT_FILE" ]]; then
    echo "Error: input file not found: $INPUT_FILE" >&2
    exit 1
  fi
  SRC_PATH="$INPUT_FILE"
  SOURCE_LABEL="$(basename "$INPUT_FILE")"
else
  command -v curl >/dev/null 2>&1 || { echo "Error: curl is required to download sample video." >&2; exit 1; }
  SOURCE_LABEL="$(basename "$URL")"
  SRC_PATH="${OUT_DIR}/${SOURCE_LABEL}"
  if [[ ! -s "$SRC_PATH" ]]; then
    echo "Downloading sample video from ${URL} ..."
    curl -fL --retry 3 --connect-timeout 15 -o "${SRC_PATH}.part" "$URL"
    mv "${SRC_PATH}.part" "$SRC_PATH"
  else
    echo "Reusing cached source video at ${SRC_PATH}"
  fi
fi

FRAMES_FILE="frames.${PIXEL_FORMAT}"
FRAMES_PATH="${OUT_DIR}/${FRAMES_FILE}"

transcode_with_macos_swift() {
  if [[ "$PIXEL_FORMAT" != "rgb24" ]]; then
    echo "Error: macOS AVFoundation fallback currently supports --format rgb24 only (install/fix ffmpeg for nv12)." >&2
    exit 1
  fi
  echo "ffmpeg unavailable; using macOS AVFoundation (swift) fallback ..."
  swift - "$SRC_PATH" "$FRAMES_PATH" "$WIDTH" "$HEIGHT" "$FPS" <<'SWIFT'
import AVFoundation
import CoreGraphics
import CoreImage
import Foundation

guard CommandLine.arguments.count == 6 else {
    fputs("Usage: swift transcode <input> <output> <width> <height> <fps>\n", stderr)
    exit(1)
}

let inputPath = CommandLine.arguments[1]
let outputPath = CommandLine.arguments[2]
let outW = Int(CommandLine.arguments[3])!
let outH = Int(CommandLine.arguments[4])!
guard let targetFPS = Double(CommandLine.arguments[5]), targetFPS.isFinite, targetFPS > 0 else {
    fputs("Error: expected a positive finite FPS\n", stderr)
    exit(1)
}
let frameInterval = 1.0 / targetFPS

let asset = AVURLAsset(url: URL(fileURLWithPath: inputPath))

var videoTrack: AVAssetTrack?
var durationSec = 0.0
var preferredTransform = CGAffineTransform.identity
if #available(macOS 13.0, *) {
    let sem = DispatchSemaphore(value: 0)
    Task {
        videoTrack = try? await asset.loadTracks(withMediaType: .video).first
        if let dur = try? await asset.load(.duration) {
            durationSec = CMTimeGetSeconds(dur)
        }
        if let t = videoTrack, let xf = try? await t.load(.preferredTransform) {
            preferredTransform = xf
        }
        sem.signal()
    }
    sem.wait()
} else {
    videoTrack = asset.tracks(withMediaType: .video).first
    durationSec = CMTimeGetSeconds(asset.duration)
    if let t = videoTrack {
        preferredTransform = t.preferredTransform
    }
}
guard let track = videoTrack else {
    fputs("Error: no video track found in \(inputPath)\n", stderr)
    exit(1)
}

// Map AVAssetTrack preferredTransform to CGImagePropertyOrientation for upright display.
func orientationFromTransform(_ t: CGAffineTransform) -> CGImagePropertyOrientation {
    let angle = atan2(t.b, t.a) * 180.0 / .pi
    let deg = Int((angle.rounded() + 360).truncatingRemainder(dividingBy: 360))
    switch deg {
    case 90:  return .right
    case 180: return .down
    case 270: return .left
    default:  return .up
    }
}
let videoOrientation = orientationFromTransform(preferredTransform)
let ciContext = CIContext(options: [.useSoftwareRenderer: false])

guard durationSec.isFinite, durationSec > 0,
      let frameCount = Int(exactly: (durationSec * targetFPS).rounded()) else {
    fputs("Error: invalid video duration or frame count\n", stderr)
    exit(1)
}
let expectedFrames = max(1, frameCount)
let reader = try AVAssetReader(asset: asset)
let outputSettings: [String: Any] = [
    kCVPixelBufferPixelFormatTypeKey as String: Int(kCVPixelFormatType_32BGRA)
]
let trackOutput = AVAssetReaderTrackOutput(track: track, outputSettings: outputSettings)
trackOutput.alwaysCopiesSampleData = false
reader.add(trackOutput)

guard reader.startReading() else {
    fputs("Error: failed to start reading video: \(String(describing: reader.error))\n", stderr)
    exit(1)
}

FileManager.default.createFile(atPath: outputPath, contents: nil)
guard let fh = FileHandle(forWritingAtPath: outputPath) else {
    fputs("Error: cannot open output file \(outputPath)\n", stderr)
    exit(1)
}
defer { try? fh.close() }

let colorSpace = CGColorSpaceCreateDeviceRGB()
let rgbaStride = outW * 4
var rgbaBuf = [UInt8](repeating: 0, count: outW * outH * 4)
var rgbBuf = [UInt8](repeating: 0, count: outW * outH * 3)

func writeCurrentRGB() {
    rgbBuf.withUnsafeBytes { ptr in
        fh.write(Data(bytesNoCopy: UnsafeMutableRawPointer(mutating: ptr.baseAddress!), count: rgbBuf.count, deallocator: .none))
    }
}

func renderPixelBuffer(_ pixelBuffer: CVPixelBuffer) -> Bool {
    let ciImage = CIImage(cvPixelBuffer: pixelBuffer).oriented(videoOrientation)
    let extent = ciImage.extent
    guard let cgImg = ciContext.createCGImage(ciImage, from: extent) else {
        return false
    }
    let srcW = cgImg.width
    let srcH = cgImg.height

    rgbaBuf.withUnsafeMutableBytes { rawPtr in
        memset(rawPtr.baseAddress!, 0, outW * outH * 4)
        let dstBitmapInfo = CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue)
        if let dstCtx = CGContext(data: rawPtr.baseAddress!, width: outW, height: outH, bitsPerComponent: 8, bytesPerRow: rgbaStride, space: colorSpace, bitmapInfo: dstBitmapInfo.rawValue) {
            dstCtx.interpolationQuality = .medium
            let scale = min(Double(outW) / Double(srcW), Double(outH) / Double(srcH))
            let drawW = Double(srcW) * scale
            let drawH = Double(srcH) * scale
            let drawX = (Double(outW) - drawW) * 0.5
            let drawY = (Double(outH) - drawH) * 0.5
            dstCtx.draw(cgImg, in: CGRect(x: drawX, y: drawY, width: drawW, height: drawH))
        }
    }

    var dstIdx = 0
    var srcIdx = 0
    let totalPixels = outW * outH
    for _ in 0..<totalPixels {
        rgbBuf[dstIdx] = rgbaBuf[srcIdx]
        rgbBuf[dstIdx + 1] = rgbaBuf[srcIdx + 1]
        rgbBuf[dstIdx + 2] = rgbaBuf[srcIdx + 2]
        dstIdx += 3
        srcIdx += 4
    }
    return true
}

// Constant-frame-rate (CFR) resampling with lazy rendering:
// Each source frame covers [pts_k, pts_{k+1}), duplicating across gaps when source FPS < target FPS
// and skipping unreferenced source frames without rendering when source FPS > target FPS.
var pendingBuffer: CVPixelBuffer? = nil
var writtenFrames = 0

func writeUntil(_ buffer: CVPixelBuffer, endTime: Double) {
    func needsFrame() -> Bool {
        writtenFrames < expectedFrames && Double(writtenFrames) * frameInterval < endTime - 1e-6
    }
    guard needsFrame() else { return }
    guard renderPixelBuffer(buffer) else {
        fputs("Error: cannot render video frame\n", stderr)
        exit(1)
    }
    while needsFrame() {
        writeCurrentRGB()
        writtenFrames += 1
    }
}

while let sampleBuffer = trackOutput.copyNextSampleBuffer() {
    let pts = CMSampleBufferGetPresentationTimeStamp(sampleBuffer).seconds
    guard pts.isFinite, let pixelBuffer = CMSampleBufferGetImageBuffer(sampleBuffer) else {
        continue
    }
    if let prev = pendingBuffer {
        writeUntil(prev, endTime: pts)
    }
    pendingBuffer = pixelBuffer
}

guard reader.status == .completed else {
    fputs("Error: incomplete decode: \(String(describing: reader.error))\n", stderr)
    exit(1)
}
guard let last = pendingBuffer else {
    fputs("Error: decoded 0 frames from \(inputPath)\n", stderr)
    exit(1)
}
// Fill only the remaining slots, even when downsampling skips the last source frame.
writeUntil(last, endTime: .infinity)
SWIFT
}

echo "Transcoding ${SOURCE_LABEL} -> ${FRAMES_PATH} (${WIDTH}x${HEIGHT} @ ${FPS}fps, ${PIXEL_FORMAT}) ..."
if command -v ffmpeg >/dev/null 2>&1 && ffmpeg -version >/dev/null 2>&1; then
  ffmpeg -hide_banner -loglevel error -y \
    -i "$SRC_PATH" \
    -vf "scale=${WIDTH}:${HEIGHT}:force_original_aspect_ratio=decrease,pad=${WIDTH}:${HEIGHT}:(ow-iw)/2:(oh-ih)/2,fps=${FPS}" \
    -pix_fmt "$PIXEL_FORMAT" \
    -f rawvideo \
    "$FRAMES_PATH"
elif [[ "$(uname -s)" == "Darwin" ]] && command -v swift >/dev/null 2>&1; then
  transcode_with_macos_swift
else
  echo "Error: working ffmpeg is required to transcode video." >&2
  exit 1
fi

TOTAL_BYTES=$(wc -c < "$FRAMES_PATH" | tr -d ' ')
if (( TOTAL_BYTES == 0 )); then
  echo "Error: transcoded raw stream is empty." >&2
  exit 1
fi
if (( TOTAL_BYTES % FRAME_BYTES != 0 )); then
  echo "Error: stream size ${TOTAL_BYTES} is not a multiple of frame_bytes ${FRAME_BYTES}." >&2
  exit 1
fi

FRAME_COUNT=$(( TOTAL_BYTES / FRAME_BYTES ))
CREATED_AT="$(date -u +"%Y-%m-%dT%H:%M:%SZ")"

cat > "${OUT_DIR}/meta.json" <<EOF
{
  "source": "${SOURCE_LABEL}",
  "width": ${WIDTH},
  "height": ${HEIGHT},
  "fps": ${FPS},
  "pixel_format": "${PIXEL_FORMAT}",
  "frame_count": ${FRAME_COUNT},
  "frame_bytes": ${FRAME_BYTES},
  "frames_file": "${FRAMES_FILE}",
  "created_at": "${CREATED_AT}"
}
EOF

echo "Replay dataset ready at ${OUT_DIR}:"
echo "  frames_file : ${FRAMES_FILE} (${TOTAL_BYTES} bytes)"
echo "  resolution  : ${WIDTH}x${HEIGHT} (${PIXEL_FORMAT}, ${FRAME_BYTES} bytes/frame)"
echo "  frame_count : ${FRAME_COUNT} frames @ ${FPS} FPS"
