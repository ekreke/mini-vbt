.PHONY: proto proto-lint test test-m1 test-m2 test-m3 test-m4 build build-arm64 replay-data clean

BINARY_NAME := mini-vbt
BIN_DIR := bin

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

replay-data:
	chmod +x scripts/prepare_replay.sh
	./scripts/prepare_replay.sh

clean:
	rm -rf $(BIN_DIR)
