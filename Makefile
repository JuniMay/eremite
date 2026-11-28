# eremite: the engine library, the command-line program, the tests and the
# compilation database that clangd reads.
#
#   make                build/liberemite.a, build/eremite and every test program
#   make test           run the tests that need neither a GPU nor model files
#   make gpu-test       run the tests that need a GPU but no model files
#   make server         build/eremite-server, the HTTP server in server/
#   make server-test    run the server's tests; those that need model files
#                       run when EREMITE_CHECKPOINT names a checkpoint
#   make app            build/eremite-app, the desktop app in app/
#   make app-test       run the desktop app's tests
#   make bundle         build/eremite.app: the desktop app as a Mac app, with
#                       the server inside, that Finder and the Dock open
#   make format         format the sources in place with clang-format and
#                       rustfmt
#   make format-check   fail if clang-format or rustfmt would change a source
#   make clean          remove build/ and compile_commands.json
#
#   THREADS=pthread     build the threads layer on POSIX threads instead of
#                       Grand Central Dispatch (src/platform/threads.h)
#   SANITIZE=1          build with AddressSanitizer and UndefinedBehaviorSanitizer
#
# Every .c, .m and .S file under src/ goes into the library, except src/cli/,
# which is the command-line program. Every tests/<group>/<name>.c becomes
# build/tests/<group>-<name>.

CC := clang
BUILD := build
OBJ := $(BUILD)/obj
CFLAGS := -std=c23 -O2 -Wall -Wextra -Isrc

# Libraries found through pkg-config: yyjson; libjpeg from jpeg-turbo, which
# decodes JPEG images as Pillow decodes them; and libwebp, which encodes WebP
# images, a format that ImageIO does not write.
PKGS := yyjson libjpeg libwebp
CFLAGS += $(shell pkg-config --cflags $(PKGS))
LDLIBS := $(shell pkg-config --libs $(PKGS))

# Metal, Foundation and the Objective-C runtime, for the GPU layer.
LDLIBS += -framework Metal -framework Foundation -lobjc

# ICU, in which the tokenizer runs its regular expressions and normalization.
LDLIBS += -licucore

# IOKit, through which the memory statistics read the GPU driver's memory.
LDLIBS += -framework IOKit

# ImageIO and CoreGraphics, which decode images in formats other than JPEG.
LDLIBS += -framework ImageIO -framework CoreGraphics

# AVFoundation, CoreMedia, CoreVideo and AudioToolbox, which encode and decode
# MP4 video and audio clips.
LDLIBS += -framework AVFoundation -framework CoreMedia -framework CoreVideo -framework AudioToolbox

THREADS ?= gcd
THREADS_FLAG_gcd := -DEREMITE_THREADS_GCD
THREADS_FLAG_pthread := -DEREMITE_THREADS_PTHREAD
$(if $(THREADS_FLAG_$(THREADS)),,$(error THREADS is gcd or pthread))
CFLAGS += $(THREADS_FLAG_$(THREADS))

# Undefined behavior aborts the program instead of only being reported.
SANITIZE ?=
ifneq ($(SANITIZE),)
CFLAGS += -g -fno-omit-frame-pointer -fsanitize=address,undefined -fno-sanitize-recover=all
endif

# Every object and program is built for one configuration: when THREADS or
# SANITIZE differs from the last build's, that build's outputs are removed
# first.
CONFIG := threads=$(THREADS) sanitize=$(SANITIZE)
-include $(BUILD)/config.mk
ifneq ($(BUILT_CONFIG),$(CONFIG))
$(shell rm -rf $(OBJ) $(BUILD)/tests $(BUILD)/eremite $(BUILD)/liberemite.a; mkdir -p $(BUILD); \
  echo 'BUILT_CONFIG := $(CONFIG)' > $(BUILD)/config.mk)
endif

SOURCES := $(shell find src -name '*.c' -o -name '*.m' -o -name '*.S' 2>/dev/null)
LIB_SRC := $(filter-out src/cli/%,$(SOURCES))
LIB_OBJ := $(LIB_SRC:%=$(OBJ)/%.o)
LIB := $(if $(LIB_SRC),$(BUILD)/liberemite.a)
CLI := $(if $(wildcard src/cli/main.c),$(BUILD)/eremite)

TEST_SRC := $(wildcard tests/*/*.c)
TEST_GROUPS := $(sort $(patsubst tests/%/,%,$(dir $(TEST_SRC))))
TESTS := $(foreach t,$(TEST_SRC),$(BUILD)/tests/$(subst /,-,$(t:tests/%.c=%)))
group_tests = $(filter $(BUILD)/tests/$(1)-%,$(TESTS))
# Each test runs with a time limit, so that a hang fails the run: after
# TEST_SECONDS, the test and the processes it started end. 0 sets no limit.
# The server's tests run under one limit together; with the model tests, set
# TEST_SECONDS to fit them.
TEST_SECONDS ?= 600
TIME_LIMIT := $(BUILD)/tests/time-limit

# A test links the whole library unless it sets TEST_LIBS to something
# smaller. Tests that include a library source to replace its calls rely on
# archive linking, which skips members whose symbols are already defined.
TEST_LIBS = $(LIB)
TEST_CFLAGS =

FORMAT_SRC = $(shell find src tests -name '*.c' -o -name '*.m' -o -name '*.h' 2>/dev/null)

.PHONY: all test gpu-test server server-test app app-test bundle format format-check clean
all: $(LIB) $(CLI) $(TESTS) $(TIME_LIMIT) compile_commands.json

# Each compiled file writes its entry of the compilation database beside its
# output, with the command as written here.
database_entry = printf '{"directory": "%s", "file": "%s", "command": "%s"},\n' '$(CURDIR)' '$(1)' '$(2)' > $(3)

$(OBJ)/%.o: %
	@mkdir -p $(@D)
	$(CC) $(CFLAGS) -MMD -MP -c $< -o $@
	@$(call database_entry,$<,$(CC) $(CFLAGS) -c $< -o $@,$(@:.o=.json))

$(BUILD)/liberemite.a: $(LIB_OBJ)
	rm -f $@
	ar rcs $@ $^

$(BUILD)/eremite: src/cli/main.c $(LIB)
	@mkdir -p $(OBJ)/src/cli
	$(CC) $(CFLAGS) -MMD -MP -MF $(OBJ)/src/cli/main.d -o $@ $< $(LIB) $(LDLIBS)
	@$(call database_entry,$<,$(CC) $(CFLAGS) -c $<,$(OBJ)/src/cli/main.json)

define test_rule
$(BUILD)/tests/$(1)-%: tests/$(1)/%.c $$(LIB)
	@mkdir -p $$(@D)
	$$(CC) $$(CFLAGS) $$(TEST_CFLAGS) -Itests -MMD -MP -MF $$@.d -o $$@ $$< $$(TEST_LIBS) $$(LDLIBS)
	@$$(call database_entry,$$<,$$(CC) $$(CFLAGS) $$(TEST_CFLAGS) -Itests -c $$<,$$@.json)
endef
$(foreach g,$(TEST_GROUPS),$(eval $(call test_rule,$(g))))

# clangd's compilation database, from the entries beside each object and program.
compile_commands.json: $(LIB_OBJ) $(CLI) $(TESTS)
	@mkdir -p $(BUILD)
	@{ echo '['; find $(OBJ) $(BUILD)/tests -name '*.json' -exec cat {} + | sed '$$ s/,$$//'; echo ']'; } > $@

$(TIME_LIMIT): tests/time_limit.c
	@mkdir -p $(@D)
	$(CC) $(CFLAGS) -o $@ $<

test: $(TIME_LIMIT) $(CLI) $(call group_tests,unit)
	@set -e; for t in $(call group_tests,unit); do echo "== $$t"; $(TIME_LIMIT) $(TEST_SECONDS) $$t; done

gpu-test: $(TIME_LIMIT) $(call group_tests,gpu)
	@set -e; for t in $(call group_tests,gpu); do echo "== $$t"; $(TIME_LIMIT) $(TEST_SECONDS) $$t; done

# The server, in Rust. cargo builds it in build/cargo, which
# server/.cargo/config.toml also sets for cargo commands inside server/, and
# links build/liberemite.a. A new program replaces the old one by a rename, so
# that a running server keeps its own file.
CARGO ?= cargo
SERVER := $(wildcard server/Cargo.toml)
# What the terminal UI reads of the server's status, in status-view/, which the
# server and the desktop app share.
STATUS_VIEW := $(wildcard status-view/Cargo.toml)
STATUS_VIEW_INPUTS := $(if $(STATUS_VIEW),status-view/Cargo.toml $(shell find status-view/src -name '*.rs'))
SERVER_INPUTS := $(if $(SERVER),server/Cargo.toml server/Cargo.lock server/build.rs $(shell find server/src -name '*.rs')) $(STATUS_VIEW_INPUTS)

$(BUILD)/eremite-server: $(LIB) $(SERVER_INPUTS)
	$(CARGO) build --release --locked --manifest-path server/Cargo.toml --target-dir $(BUILD)/cargo
	cp $(BUILD)/cargo/release/eremite-server $@.new && mv -f $@.new $@

server: $(BUILD)/eremite-server

# The tests that start a server run build/eremite-server, so it is built
# first.
server-test: $(LIB) $(TIME_LIMIT) $(BUILD)/eremite-server
	$(TIME_LIMIT) $(TEST_SECONDS) $(CARGO) test --release --locked --manifest-path status-view/Cargo.toml --target-dir $(BUILD)/cargo
	$(TIME_LIMIT) $(TEST_SECONDS) $(CARGO) test --release --locked --manifest-path server/Cargo.toml --target-dir $(BUILD)/cargo

# The desktop app, in Rust with GPUI. It reads the server over HTTP and links
# no engine code, so it needs neither build/liberemite.a nor the server. It
# shares build/cargo with the server. It holds the models' catalog and the
# icons in app/icons and app/icon from its build, so a change to them
# rebuilds it.
APP := $(wildcard app/Cargo.toml)
APP_INPUTS := $(if $(APP),app/Cargo.toml app/Cargo.lock $(shell find app/src -name '*.rs') \
  scripts/models.json $(wildcard app/icons/*.svg app/icon/*.svg)) $(STATUS_VIEW_INPUTS)

$(BUILD)/eremite-app: $(APP_INPUTS)
	$(CARGO) build --release --locked --manifest-path app/Cargo.toml --target-dir $(BUILD)/cargo
	cp $(BUILD)/cargo/release/eremite-app $@.new && mv -f $@.new $@

app: $(BUILD)/eremite-app

app-test:
	$(CARGO) test --release --locked --manifest-path app/Cargo.toml --target-dir $(BUILD)/cargo

# eremite.app: the desktop app as a Mac app, with the server inside it, next
# to the app's program, where the app looks for it. Finder, the Dock and
# Spotlight open it, and it moves to Applications whole. Its icon is the
# app's, drawn by sips at each size of an icon set and packed by iconutil.
# It is signed ad hoc, which suits this Mac and no other.
APP_VERSION := $(shell sed -n 's/^version = "\(.*\)"/\1/p' app/Cargo.toml)
# The sizes of an icon set, in points; each comes at twice its pixels too.
ICON_SIZES := 16 32 128 256 512
# Where the bundle is made before it takes the place of the last one.
BUNDLE_STAGE := $(BUILD)/bundle/eremite.app

$(BUILD)/eremite.icns: app/icon/eremite.svg
	rm -rf $(BUILD)/eremite.iconset && mkdir -p $(BUILD)/eremite.iconset
	for size in $(ICON_SIZES); do \
	  sips -s format png -z $$size $$size $< \
	    --out $(BUILD)/eremite.iconset/icon_$${size}x$${size}.png >/dev/null && \
	  sips -s format png -z $$((size * 2)) $$((size * 2)) $< \
	    --out $(BUILD)/eremite.iconset/icon_$${size}x$${size}@2x.png >/dev/null || exit 1; \
	done
	iconutil -c icns $(BUILD)/eremite.iconset -o $@
	rm -rf $(BUILD)/eremite.iconset

$(BUILD)/eremite.app: $(BUILD)/eremite-app $(BUILD)/eremite-server $(BUILD)/eremite.icns app/Info.plist
	rm -rf $(BUILD)/bundle && mkdir -p $(BUNDLE_STAGE)/Contents/MacOS $(BUNDLE_STAGE)/Contents/Resources
	cp app/Info.plist $(BUNDLE_STAGE)/Contents/Info.plist
	plutil -insert CFBundleShortVersionString -string $(APP_VERSION) $(BUNDLE_STAGE)/Contents/Info.plist
	plutil -insert CFBundleVersion -string $(APP_VERSION) $(BUNDLE_STAGE)/Contents/Info.plist
	cp $(BUILD)/eremite-app $(BUILD)/eremite-server $(BUNDLE_STAGE)/Contents/MacOS/
	cp $(BUILD)/eremite.icns $(BUNDLE_STAGE)/Contents/Resources/
	codesign --force --sign - $(BUNDLE_STAGE)/Contents/MacOS/eremite-server
	codesign --force --sign - $(BUNDLE_STAGE)
	rm -rf $@ && mv $(BUNDLE_STAGE) $@ && rmdir $(BUILD)/bundle

bundle: $(BUILD)/eremite.app

format:
	$(if $(FORMAT_SRC),clang-format -i $(FORMAT_SRC))
	$(if $(SERVER),$(CARGO) fmt --manifest-path server/Cargo.toml)
	$(if $(STATUS_VIEW),$(CARGO) fmt --manifest-path status-view/Cargo.toml)
	$(if $(APP),$(CARGO) fmt --manifest-path app/Cargo.toml)

format-check:
	$(if $(FORMAT_SRC),clang-format --dry-run --Werror $(FORMAT_SRC))
	$(if $(SERVER),$(CARGO) fmt --check --manifest-path server/Cargo.toml)
	$(if $(STATUS_VIEW),$(CARGO) fmt --check --manifest-path status-view/Cargo.toml)
	$(if $(APP),$(CARGO) fmt --check --manifest-path app/Cargo.toml)

clean:
	rm -rf $(BUILD) compile_commands.json

-include $(LIB_OBJ:.o=.d) $(OBJ)/src/cli/main.d $(TESTS:=.d)
