#!/bin/sh
# PORF per-user service, installed only on explicit invocation.
set -eu
umask 077
cd "$(dirname "$0")/.."
root=$PWD
label=local.porf.newsroom
domain="gui/$(id -u)"
folder="$HOME/Library/LaunchAgents"
plist="$folder/$label.plist"
case "${1:-status}" in
  stop) launchctl bootout "$domain/$label" ;;
  uninstall)
    launchctl bootout "$domain/$label" 2>/dev/null || true
    rm -f "$plist" ;;
  status) launchctl print "$domain/$label" ;;
  start) launchctl bootstrap "$domain" "$plist" ;;
  install)
    cargo clean -p porf --release
    cargo build --locked --release
    mkdir -p "$folder" var/bin
    install -m 700 target/release/porf var/bin/porf.new
    mv -f var/bin/porf.new var/bin/porf
    cargo clean -p porf --release
    rm -f target/release/atelier* target/debug/atelier*
    tmp=$(mktemp "$folder/.porf.XXXXXX")
    trap 'rm -f "$tmp"' EXIT
    plutil -create xml1 "$tmp"
    put(){ plutil -insert "$1" -string "$2" "$tmp"; }
    put Label "$label"
    put WorkingDirectory "$root"
    plutil -insert ProgramArguments -array "$tmp"
    put ProgramArguments.0 "$root/var/bin/porf"
    put ProgramArguments.1 run
    plutil -insert RunAtLoad -bool true "$tmp"
    plutil -insert KeepAlive -bool true "$tmp"
    plutil -insert ThrottleInterval -integer 30 "$tmp"
    plutil -insert Umask -integer 63 "$tmp"
    plutil -insert EnvironmentVariables -dictionary "$tmp"
    put EnvironmentVariables.HOME "$HOME"
    put EnvironmentVariables.PATH "$HOME/.cargo/bin:$HOME/.local/bin:/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin"
    put StandardErrorPath "$root/var/newsroom.log"
    put StandardOutPath "$root/var/newsroom.log"
    plutil -lint "$tmp"
    launchctl bootout "$domain/$label" 2>/dev/null || true
    for _ in 1 2 3 4 5; do
      launchctl print "$domain/$label" >/dev/null 2>&1 || break
      sleep 0.3
    done
    mv "$tmp" "$plist"
    ok=0
    for _ in 1 2 3 4 5; do
      if launchctl bootstrap "$domain" "$plist" 2>/dev/null; then
        ok=1
        break
      fi
      sleep 1
    done
    [ "$ok" -eq 1 ] || launchctl bootstrap "$domain" "$plist"
    ;;
  prune)
    cargo clean -p porf
    cargo clean -p porf --release
    rm -rf target/debug/incremental target/release/incremental target/debug/atelier* target/release/atelier*
    ;;
  *) echo "usage: $0 install|start|status|stop|uninstall|prune" >&2; exit 2 ;;
esac
