.PHONY: proto proto-lint test test-m1 test-m2 test-m3 test-m4 build build-arm64 build-eval build-eval-arm64 sync-sysroot build-ax620e replay-data clean

BINARY_NAME := mini-vbt
EVAL_BINARY := vbt-eval
BIN_DIR := bin

ZIG ?= zig
AX620E_SYSROOT ?= $(CURDIR)/.maixpy/sysroot
SONGGUO_HOST ?= songguo

proto-lint:
	buf lint

proto: proto-lint
	buf dep update
	buf generate

test:
	go test -race ./...

test-m1:
	go test -race -v ./internal/clock ./internal/model ./internal/hal

test-m2:
	go test -race -v ./internal/vision ./internal/kinematics

test-m3:
	go test -race -v ./internal/llm ./internal/storage ./internal/session

test-m4:
	go test -race -v ./internal/server ./internal/harness ./internal/assemble

build:
	@mkdir -p $(BIN_DIR)
	go build -o $(BIN_DIR)/$(BINARY_NAME) ./cmd/mini-vbt

build-arm64:
	@mkdir -p $(BIN_DIR)
	CGO_ENABLED=0 GOOS=linux GOARCH=arm64 go build -ldflags="-s -w" -o $(BIN_DIR)/$(BINARY_NAME)-linux-arm64 ./cmd/mini-vbt

build-eval:
	mkdir -p $(BIN_DIR) && go build -o $(BIN_DIR)/$(EVAL_BINARY) ./cmd/vbt-eval

build-eval-arm64:
	mkdir -p $(BIN_DIR) && CGO_ENABLED=0 GOOS=linux GOARCH=arm64 go build -ldflags="-s -w" -o $(BIN_DIR)/$(EVAL_BINARY)-linux-arm64 ./cmd/vbt-eval

sync-sysroot:
	@mkdir -p "$(AX620E_SYSROOT)"
	ssh "$(SONGGUO_HOST)" 'cd / && tar -cf - usr/lib/libmaixcam_lib.so.1.2.5 opt/lib/libax_*.so opt/usr/lib/libsamplerate.so* opt/usr/lib/libtinyalsa.so*' | tar -C "$(AX620E_SYSROOT)" -xf -
	@if [ -f "$(AX620E_SYSROOT)/usr/lib/libmaixcam_lib.so.1.2.5" ] && [ ! -e "$(AX620E_SYSROOT)/usr/lib/libmaixcam_lib.so" ]; then \
		ln -sf libmaixcam_lib.so.1.2.5 "$(AX620E_SYSROOT)/usr/lib/libmaixcam_lib.so"; \
	fi

build-ax620e:
	@mkdir -p $(BIN_DIR)
	CGO_ENABLED=1 GOOS=linux GOARCH=arm64 \
		CC="$(ZIG) cc -target aarch64-linux-gnu.2.35" \
		CXX="$(ZIG) c++ -target aarch64-linux-gnu.2.35" \
		CGO_LDFLAGS="-L$(AX620E_SYSROOT)/usr/lib -L$(AX620E_SYSROOT)/opt/lib -L$(AX620E_SYSROOT)/opt/usr/lib -Wl,-rpath,/opt/lib:/usr/lib:/opt/usr/lib -Wl,--allow-shlib-undefined" \
		go build -tags ax620e -ldflags="-s -w" -o $(BIN_DIR)/$(BINARY_NAME)-ax620e-arm64 ./cmd/mini-vbt

replay-data:
	chmod +x scripts/prepare_replay.sh
	./scripts/prepare_replay.sh

clean:
	rm -rf $(BIN_DIR)
