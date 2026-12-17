.PHONY: check test eval build install prune

check:
	cargo fmt --check
	node --check web/reader.js
	cargo clippy --locked --all-targets -- -D warnings

test:
	cargo test --locked
	cargo clean -p porf

eval:
	cargo run --locked -- eval

build:
	cargo clean -p porf --release
	cargo build --locked --release

install:
	sh deploy/macos.sh install

prune:
	sh deploy/macos.sh prune
	@du -sh target 2>/dev/null || true
