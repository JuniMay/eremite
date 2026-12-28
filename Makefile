# Minimal Cargo wrapper and macOS application bundle rules for eremite.
# All Rust artifacts live under build/cargo (configured in .cargo/config.toml).

CARGO ?= cargo
PYTHON ?= python3
BUILD := build
THREADS ?= gcd
ifneq ($(filter-out gcd pthread,$(THREADS)),)
$(error THREADS must be gcd or pthread)
endif

OBJC_SRC := $(wildcard core/objc/*.c core/objc/*.m core/objc/*.h)

APP_VERSION := $(shell sed -n 's/^version = "\(.*\)"/\1/p' app/Cargo.toml)
ICON_SIZES := 16 32 128 256 512
BUNDLE_STAGE := $(BUILD)/bundle/eremite.app

.PHONY: all build cli server app bundle test guard-test gpu-test server-test searxng-check app-test app-wired-test clippy format format-check clean

all: build

build: cli server app

cli:
	@mkdir -p $(BUILD)
	EREMITE_THREADS=$(THREADS) $(CARGO) build --release --locked -p eremite-core --features engine --bin eremite
	cp $(BUILD)/cargo/release/eremite $(BUILD)/eremite.new && mv -f $(BUILD)/eremite.new $(BUILD)/eremite

# Build the server with eremite-core's engine feature enabled. Replace the output
# by rename so a running server keeps its inode.
server:
	@mkdir -p $(BUILD)
	EREMITE_THREADS=$(THREADS) $(CARGO) build --release --locked -p eremite-server
	cp $(BUILD)/cargo/release/eremite-server $(BUILD)/eremite-server.new && mv -f $(BUILD)/eremite-server.new $(BUILD)/eremite-server

# Build the desktop app separately so Cargo does not enable eremite-core/engine
# for it; the app talks to the server over HTTP and links no GPU/media shims.
app:
	@mkdir -p $(BUILD)
	$(CARGO) build --release --locked -p eremite-app
	cp $(BUILD)/cargo/release/eremite-app $(BUILD)/eremite-app.new && mv -f $(BUILD)/eremite-app.new $(BUILD)/eremite-app

test:
	EREMITE_THREADS=$(THREADS) $(CARGO) test --release --locked -p eremite-core --features engine

# Run core unit tests under macOS Guard Malloc and malloc scribble/guard edges.
guard-test:
	@set -o pipefail; bin=$$(EREMITE_THREADS=$(THREADS) $(CARGO) test --release --locked -p eremite-core --features engine --lib --no-run --message-format=json \
	  | python3 -c 'import json,sys; print(next(m["executable"] for l in sys.stdin if l.startswith("{") for m in [json.loads(l)] if m.get("reason")=="compiler-artifact" and m.get("profile",{}).get("test") and m.get("executable")))') && \
	  MallocScribble=1 MallocPreScribble=1 MallocGuardEdges=1 "$$bin" && \
	  DYLD_INSERT_LIBRARIES=/usr/lib/libgmalloc.dylib "$$bin" --test-threads=1

gpu-test:
	EREMITE_THREADS=$(THREADS) $(CARGO) test --release --locked -p eremite-core --features engine --test gpu -- --ignored --test-threads=1

server-test: server searxng-check
	EREMITE_THREADS=$(THREADS) $(CARGO) test --release --locked -p eremite-server

# Check the embedded Python even on machines without SearXNG. An explicit
# installation path must work, including when the folder is missing.
searxng-check:
	@set -e; \
	if [ -n "$$EREMITE_SEARXNG_DIR" ] || [ -d "$$HOME/.eremite/searxng" ]; then \
		export EREMITE_SEARXNG_DIR="$${EREMITE_SEARXNG_DIR:-$$HOME/.eremite/searxng}"; \
		set -- --include-ignored; \
	else \
		echo "Skipping live SearXNG check (no installation)."; \
	fi; \
	PYTHONDONTWRITEBYTECODE=1 EREMITE_THREADS=$(THREADS) $(CARGO) test --release --locked \
		-p eremite-server --lib -- --exact --nocapture --test-threads=1 "$$@" \
		codex::search::tests::build_searxng_command_wraps_with_watcher_when_venv_python_exists \
		codex::search::tests::searxng_answers_after_its_start_and_not_after_its_stop

# Verify the actual release inputs, then exercise the same controls from disk.
app-test:
	$(PYTHON) -I -B scripts/check-saved-states.py --cargo "$(CARGO)"
	$(CARGO) test --release --locked -p eremite-app
	EREMITE_TEST_PYTHON="$(PYTHON)" $(CARGO) test --release --locked -p eremite-app --features snapshots --bin eremite-app

# Use the normal release inventory, then dispatch events inside the native replay window.
app-wired-test:
	$(PYTHON) -I -B scripts/check-saved-states.py --cargo "$(CARGO)"
	$(PYTHON) -I -B scripts/saved-states-fixture.py --check --binary "$(BUILD)/cargo/release/eremite-app"
	$(CARGO) build --release --locked -p eremite-app --example window-checks --features snapshots
	$(PYTHON) -I -B scripts/saved-states-fixture.py --replay --binary "$(BUILD)/cargo/release/examples/window-checks"

clippy:
	EREMITE_THREADS=$(THREADS) $(CARGO) clippy --workspace --release --locked --all-targets -- -D warnings
	EREMITE_THREADS=$(THREADS) $(CARGO) clippy --release --locked -p eremite-core --features engine --all-targets -- -D warnings

$(BUILD)/eremite.icns: app/icon/eremite.svg
	@mkdir -p $(BUILD)
	rm -rf $(BUILD)/eremite.iconset && mkdir -p $(BUILD)/eremite.iconset
	for size in $(ICON_SIZES); do \
	  sips -s format png -z $$size $$size $< \
	    --out $(BUILD)/eremite.iconset/icon_$${size}x$${size}.png >/dev/null && \
	  sips -s format png -z $$((size * 2)) $$((size * 2)) $< \
	    --out $(BUILD)/eremite.iconset/icon_$${size}x$${size}@2x.png >/dev/null || exit 1; \
	done
	iconutil -c icns $(BUILD)/eremite.iconset -o $@
	rm -rf $(BUILD)/eremite.iconset

# Pack eremite.app with eremite-server next to eremite-app inside Contents/MacOS.
bundle: searxng-check app server $(BUILD)/eremite.icns app/Info.plist
	rm -rf $(BUILD)/bundle && mkdir -p $(BUNDLE_STAGE)/Contents/MacOS $(BUNDLE_STAGE)/Contents/Resources
	cp app/Info.plist $(BUNDLE_STAGE)/Contents/Info.plist
	plutil -insert CFBundleShortVersionString -string $(APP_VERSION) $(BUNDLE_STAGE)/Contents/Info.plist
	plutil -insert CFBundleVersion -string $(APP_VERSION) $(BUNDLE_STAGE)/Contents/Info.plist
	cp $(BUILD)/eremite-app $(BUILD)/eremite-server $(BUNDLE_STAGE)/Contents/MacOS/
	cp $(BUILD)/eremite.icns $(BUNDLE_STAGE)/Contents/Resources/
	codesign --force --sign - $(BUNDLE_STAGE)/Contents/MacOS/eremite-server
	codesign --force --sign - $(BUNDLE_STAGE)
	rm -rf $(BUILD)/eremite.app && mv $(BUNDLE_STAGE) $(BUILD)/eremite.app && rmdir $(BUILD)/bundle

# Never format .metal shaders under core/kernels/.
format:
	$(if $(OBJC_SRC),clang-format -i $(OBJC_SRC))
	$(CARGO) fmt --all

format-check:
	$(if $(OBJC_SRC),clang-format --dry-run --Werror $(OBJC_SRC))
	$(CARGO) fmt --all -- --check

clean:
	rm -rf $(BUILD)
