#!/usr/bin/env bash
set -euo pipefail

# Deploy mini-vbt to an isolated user directory on Songguo / MaixCAM2 (AX620E).
# Safety guarantee: never modifies /maixapp, system partitions, or board credentials.

HOST="songguo"
REMOTE_DIR="/root/mini-vbt"
BIN_PATH="bin/mini-vbt-ax620e-arm64"
CONFIG_PATH=""
DRY_RUN=0
CHECK_ONLY=0

readonly BUSY_LOCK_PATH="/maixapp/modelbest/run/busy"

usage() {
	cat <<'EOF'
Usage: deploy_songguo.sh [options]

Deploy the ARM64 mini-vbt binary to an isolated directory on a Songguo / MaixCAM2 board.
Never touches /maixapp preinstalled directories, system partitions, or credentials.

Options:
  --host <host>      SSH host or alias (default: songguo)
  --dir <path>       Isolated remote directory (default: /root/mini-vbt)
  --bin <path>       Local ARM64 binary path (default: bin/mini-vbt-ax620e-arm64)
  --config <path>    Optional local YAML config to upload to <dir>/config.yaml
  --dry-run          Print planned operations without modifying the board
  --check            Check SSH connectivity, busy lock, and remote install state only
  -h, --help         Show this help message
EOF
}

log() {
	printf '[deploy_songguo] %s\n' "$*"
}

die() {
	printf '[deploy_songguo] ERROR: %s\n' "$*" >&2
	exit 1
}

validate_remote_dir() {
	local raw="$1"
	if [[ -z "${raw}" ]]; then
		die "--dir must not be empty"
	fi
	if [[ "${raw}" != /* ]]; then
		die "--dir must be an absolute path (got: ${raw})"
	fi
	if [[ "${raw}" == *".."* ]]; then
		die "--dir must not contain path traversal '..' (got: ${raw})"
	fi
	if [[ "${raw}" =~ [[:space:]\;\|\&\$\`\'\"\\] ]]; then
		die "--dir contains unsafe characters (got: ${raw})"
	fi

	# Normalize trailing slashes (preserving "/" so the root guard rejects it).
	local norm="${raw}"
	while [[ "${norm}" != "/" && "${norm}" == */ ]]; do
		norm="${norm%/}"
	done

	case "${norm}" in
		/|/maixapp|/maixapp/*|/opt|/opt/*|/usr|/usr/*|/etc|/etc/*|/bin|/bin/*|/sbin|/sbin/*|/lib|/lib/*|/boot|/boot/*|/dev|/dev/*|/proc|/proc/*|/sys|/sys/*)
			die "Refusing unsafe deployment target '${norm}': must deploy to an isolated directory (e.g. /root/mini-vbt), never under /, /maixapp, /opt, /usr, or /etc"
			;;
	esac

	REMOTE_DIR="${norm}"
}

while [[ $# -gt 0 ]]; do
	case "$1" in
		--host)
			[[ $# -ge 2 ]] || die "--host requires an argument"
			HOST="$2"
			shift 2
			;;
		--dir)
			[[ $# -ge 2 ]] || die "--dir requires an argument"
			REMOTE_DIR="$2"
			shift 2
			;;
		--bin)
			[[ $# -ge 2 ]] || die "--bin requires an argument"
			BIN_PATH="$2"
			shift 2
			;;
		--config)
			[[ $# -ge 2 ]] || die "--config requires an argument"
			CONFIG_PATH="$2"
			shift 2
			;;
		--dry-run)
			DRY_RUN=1
			shift
			;;
		--check)
			CHECK_ONLY=1
			shift
			;;
		-h|--help)
			usage
			exit 0
			;;
		*)
			die "Unknown option: $1 (use --help for usage)"
			;;
	esac
done

validate_remote_dir "${REMOTE_DIR}"

SSH_OPTS=(-o BatchMode=yes -o ConnectTimeout=5)

check_ssh() {
	log "Checking SSH connectivity to '${HOST}'..."
	if ! ssh "${SSH_OPTS[@]}" "${HOST}" "uname -a" >/dev/null 2>&1; then
		die "SSH connection to '${HOST}' failed. Verify ~/.ssh/config and board reachability."
	fi
	local remote_uname
	remote_uname="$(ssh "${SSH_OPTS[@]}" "${HOST}" "uname -s -m")"
	log "Connected to '${HOST}' (${remote_uname})"
}

# Read-only inspection of /maixapp/modelbest/run/busy; never creates or removes lock files.
check_busy_lock() {
	log "Checking hardware busy lock (${BUSY_LOCK_PATH}) [read-only]..."
	local status
	status="$(ssh "${SSH_OPTS[@]}" "${HOST}" "sh -s -- '${BUSY_LOCK_PATH}'" <<'EOF'
lock_path="$1"
if [ ! -e "$lock_path" ]; then
	echo "FREE"
	exit 0
fi
pid="$(tr -d '[:space:]' < "$lock_path" 2>/dev/null || true)"
if [ -z "$pid" ]; then
	echo "STALE:empty"
	exit 0
fi
if kill -0 "$pid" 2>/dev/null || [ -d "/proc/$pid" ]; then
	cmd="$(tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null | sed 's/[[:space:]]*$//' || true)"
	echo "BUSY:${pid}:${cmd}"
else
	echo "STALE:${pid}"
fi
EOF
)"
	case "${status}" in
		FREE)
			log "Hardware busy lock is free."
			return 0
			;;
		STALE:*)
			local stale_pid="${status#STALE:}"
			log "Hardware busy lock exists with stale/non-running PID (${stale_pid}); leaving ${BUSY_LOCK_PATH} untouched."
			return 0
			;;
		BUSY:*)
			local rest="${status#BUSY:}"
			local busy_pid="${rest%%:*}"
			local busy_cmd="${rest#*:}"
			log "Hardware busy lock is OCCUPIED by PID ${busy_pid}${busy_cmd:+ (${busy_cmd})}."
			if [[ "${CHECK_ONLY}" -eq 1 ]]; then
				return 0
			fi
			die "Aborting deployment/restart because ${BUSY_LOCK_PATH} is held by active PID ${busy_pid}. Stop the active process before deploying/restarting."
			;;
		*)
			die "Unexpected busy lock probe result: ${status}"
			;;
	esac
}

print_ready_commands() {
	cat <<EOF

Ready-to-run commands on ${HOST} (isolated dir: ${REMOTE_DIR}):

  1) Standard 640x480@30/60 live / screen-play mode:
     ssh ${HOST} "cd ${REMOTE_DIR} && ./mini-vbt -config ${REMOTE_DIR}/config.yaml"

  2) 640x360@120 high-FPS stress mode:
     ssh ${HOST} "cd ${REMOTE_DIR} && sed -e 's/^camera_height:.*/camera_height: 360/' -e 's/^camera_fps:.*/camera_fps: 120.0/' ${REMOTE_DIR}/config.yaml > ${REMOTE_DIR}/config-120fps.yaml && ./mini-vbt -config ${REMOTE_DIR}/config-120fps.yaml"

  3) Offline L2 replay mode:
     ssh ${HOST} "cd ${REMOTE_DIR} && ./mini-vbt -config ${REMOTE_DIR}/config.yaml -hal-mode replay -replay-dir ${REMOTE_DIR}/replays/<clip_dir>"

EOF
}

if [[ "${DRY_RUN}" -eq 1 ]]; then
	log "DRY RUN enabled (no remote modifications will be performed)."
	log "Plan:"
	log "  - Verify SSH connectivity to '${HOST}'"
	log "  - Read-only check of '${BUSY_LOCK_PATH}'"
	if [[ "${CHECK_ONLY}" -eq 0 ]]; then
		log "  - Ensure local binary '${BIN_PATH}' exists"
		log "  - Create isolated directory '${REMOTE_DIR}' (and '${REMOTE_DIR}/replays', '${REMOTE_DIR}/recordings')"
		log "  - Atomically upload '${BIN_PATH}' -> '${REMOTE_DIR}/mini-vbt' via temp file + chmod +x + mv"
		if [[ -n "${CONFIG_PATH}" ]]; then
			log "  - Atomically upload '${CONFIG_PATH}' -> '${REMOTE_DIR}/config.yaml'"
		else
			log "  - Write default '${REMOTE_DIR}/config.yaml' only if missing (never overwrite existing config)"
		fi
		log "  - Verify '${REMOTE_DIR}/mini-vbt -version' executes cleanly on board"
	fi
	print_ready_commands
	exit 0
fi

check_ssh
check_busy_lock

if [[ "${CHECK_ONLY}" -eq 1 ]]; then
	log "Checking remote deployment directory '${REMOTE_DIR}'..."
	ssh "${SSH_OPTS[@]}" "${HOST}" "sh -s -- '${REMOTE_DIR}'" <<'EOF'
remote_dir="$1"
if [ -d "$remote_dir" ]; then
	echo "[deploy_songguo] Remote dir exists: $remote_dir"
	ls -la "$remote_dir"
else
	echo "[deploy_songguo] Remote dir not created yet: $remote_dir"
fi
EOF
	print_ready_commands
	exit 0
fi

if [[ ! -f "${BIN_PATH}" ]]; then
	die "Local binary '${BIN_PATH}' not found. Run 'make build-ax620e' first."
fi
if [[ -n "${CONFIG_PATH}" && ! -f "${CONFIG_PATH}" ]]; then
	die "Local config file '${CONFIG_PATH}' not found."
fi

log "Creating isolated directory '${REMOTE_DIR}' on '${HOST}'..."
ssh "${SSH_OPTS[@]}" "${HOST}" "mkdir -p '${REMOTE_DIR}' '${REMOTE_DIR}/replays' '${REMOTE_DIR}/recordings'"

TMP_BIN="${REMOTE_DIR}/.mini-vbt.tmp.$$"
log "Uploading '${BIN_PATH}' -> '${HOST}:${REMOTE_DIR}/mini-vbt' atomically..."
scp "${SSH_OPTS[@]}" "${BIN_PATH}" "${HOST}:${TMP_BIN}"
ssh "${SSH_OPTS[@]}" "${HOST}" "chmod +x '${TMP_BIN}' && mv -f '${TMP_BIN}' '${REMOTE_DIR}/mini-vbt'"

if [[ -n "${CONFIG_PATH}" ]]; then
	TMP_CFG="${REMOTE_DIR}/.config.yaml.tmp.$$"
	log "Uploading explicit config '${CONFIG_PATH}' -> '${HOST}:${REMOTE_DIR}/config.yaml' atomically..."
	scp "${SSH_OPTS[@]}" "${CONFIG_PATH}" "${HOST}:${TMP_CFG}"
	ssh "${SSH_OPTS[@]}" "${HOST}" "mv -f '${TMP_CFG}' '${REMOTE_DIR}/config.yaml'"
else
	log "Ensuring default '${REMOTE_DIR}/config.yaml' exists (preserving existing config if present)..."
	ssh "${SSH_OPTS[@]}" "${HOST}" "sh -s -- '${REMOTE_DIR}' '${BUSY_LOCK_PATH}'" <<'EOF'
remote_dir="$1"
busy_lock_path="$2"
cfg_path="${remote_dir}/config.yaml"
if [ -f "$cfg_path" ]; then
	echo "[deploy_songguo] Preserving existing ${cfg_path}"
	exit 0
fi
tmp_cfg="${remote_dir}/.config.yaml.tmp.$$"
cat > "$tmp_cfg" <<YAML
# Default mini-vbt runtime configuration for Songguo / MaixCAM2 (AX620E).
# Never place plaintext API keys in this file; export MODELBEST_API_KEY in the shell instead.

hal_mode: "ax620e"
tracker_mode: "markerless"
camera_width: 640
camera_height: 480
camera_fps: 60.0
camera_format: "rgb24"
pose_model_path: "/root/models/yolo11n_pose.mud"
npu_pose_interval_ms: 33
enable_async_pose: true
record_include_pts: true

grpc_addr: ":50051"
http_addr: ":8080"
sqlite_path: "${remote_dir}/mini-vbt.db"
busy_lock_path: "${busy_lock_path}"
enable_imu_tilt_correction: true

llm:
  provider: "mock"
  base_url: "https://api.modelbest.cn/v1"
  api_key_env: "MODELBEST_API_KEY"
  voice: "default"
  timeout_sec: 15
YAML
mv -f "$tmp_cfg" "$cfg_path"
echo "[deploy_songguo] Wrote default ${cfg_path}"
EOF
fi

log "Verifying '${REMOTE_DIR}/mini-vbt -version' on '${HOST}'..."
ssh "${SSH_OPTS[@]}" "${HOST}" "sh -s -- '${REMOTE_DIR}/mini-vbt'" <<'EOF'
bin_path="$1"
out="$("$bin_path" -version 2>&1)" && status=0 || status=$?
if [ "$status" -eq 0 ]; then
	echo "[deploy_songguo] Binary verification passed: ${out:-ok}"
	exit 0
fi
# Backward-compatible check if -version is parsed as a value-taking flag rather than a print-and-exit flag.
case "$out" in
	*"flag needs an argument: -version"*)
		"$bin_path" -h >/dev/null 2>&1 || {
			echo "[deploy_songguo] Binary -h verification failed" >&2
			exit 1
		}
		echo "[deploy_songguo] Binary verification passed (ELF/shared libs loaded cleanly; -version takes a string value)."
		exit 0
		;;
	*)
		echo "[deploy_songguo] Binary verification failed (exit ${status}): ${out}" >&2
		exit "$status"
		;;
esac
EOF

log "Deployment to '${HOST}:${REMOTE_DIR}' completed successfully."
print_ready_commands
