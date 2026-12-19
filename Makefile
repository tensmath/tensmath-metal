# Checks to run before every commit. `make check` runs them all, and any warning counts as an error.
#
#   fmt      the code is formatted with rustfmt
#   ascii    comments and Markdown hold ASCII characters only (COMMENTING.md)
#   clippy   clippy and the crate's lints (see [lints] in Cargo.toml) pass
#   doc      the API docs build, with no broken links and no missing docs
#   test     the tests pass. On a Mac with Apple silicon every kernel is compared with tensmath's CPU function bit for
#            bit; elsewhere those tests say there is no Metal device and pass, and what is checked is that the crate
#            builds
#
# Building needs no Xcode: the kernels are compiled from their source by the Metal framework at run time.

.PHONY: check fmt ascii clippy doc test

check: fmt ascii clippy doc test

fmt:
	cargo fmt --all -- --check

# A non-ASCII byte after a comment marker on a line of source, or anywhere in a Markdown file, is refused: the lines
# are printed. String literals and data files are not looked at (COMMENTING.md, "ASCII only").
ascii:
	@! git ls-files '*.rs' '*.metal' | LC_ALL=C xargs grep -n '//.*[^[:print:][:space:]]' /dev/null
	@! git ls-files '*.sh' '*.yml' '*.toml' Makefile | LC_ALL=C xargs grep -n '#.*[^[:print:][:space:]]' /dev/null
	@! git ls-files '*.md' | LC_ALL=C xargs grep -n '[^[:print:][:space:]]' /dev/null

clippy:
	cargo clippy --all-targets -- -D warnings

doc:
	RUSTDOCFLAGS="-D warnings" cargo doc --no-deps

test:
	cargo test
	cargo test --release
