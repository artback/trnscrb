#!/usr/bin/env bash
# Runs ON bee (as george). Deploys the layer-shell HUD shell (commit 7002524),
# verifies the HUD maps as a layer surface, and re-runs the paste-landing test.
#
#   scp bee-verify.sh george@192.168.1.209:/tmp/
#   ssh george@192.168.1.209 'scp trnscrb-shell.c /tmp/; bash /tmp/bee-verify.sh'
# (the shell .c is scp'd separately from the Mac: deploy/gtk/trnscrb-shell.c)
#
# Pre-flight: session unlocked (the paste test needs a focused window),
# Hyprland config reloaded/restarted if you want the main-window rule live.
set -uo pipefail

export XDG_RUNTIME_DIR=/run/user/1000
export WAYLAND_DISPLAY=wayland-1
SIG=$(ls -d /run/user/1000/hypr/*/ 2>/dev/null | head -1 | xargs -r basename)
export HYPRLAND_INSTANCE_SIGNATURE="$SIG"
export LD_LIBRARY_PATH="$HOME/.local/lib/trnscrb/swift-linux:$HOME/.local/lib/trnscrb/ct2"

echo "=== 0. hyprland signature: $SIG"

echo "=== 1. layer-shell runtime lib"
if ! ldconfig -p | grep -q gtk4-layer-shell; then
    if sudo -n pacman -S --needed gtk4-layer-shell 2>/dev/null; then
        echo "installed"
    else
        echo "SKIP: run 'sudo pacman -S --needed gtk4-layer-shell' by hand (layer HUD will use the window-rule fallback)"
    fi
fi
ldconfig -p | grep gtk4-layer-shell || echo "(lib absent — fallback mode)"

echo "=== 2. build new shell"
cc /tmp/trnscrb-shell.c -o /tmp/trnscrb-shell-test $(pkg-config --cflags --libs gtk4) -ldl \
    || { echo "BUILD FAILED"; exit 1; }
cp /tmp/trnscrb-shell-test "$HOME/.local/lib/trnscrb/bin/trnscrb-shell" \
    && echo "installed to ~/.local/lib/trnscrb/bin/trnscrb-shell"

echo "=== 3. restart shell"
UNIT=$(systemctl --user list-units --no-pager 2>/dev/null | awk '{print $1}' | grep -i 'trnscrb-shell' | head -1)
if [ -n "$UNIT" ]; then
    systemctl --user restart "$UNIT" && echo "restarted unit: $UNIT"
else
    pkill -f trnscrb-shell 2>/dev/null; sleep 1
    setsid "$HOME/.local/lib/trnscrb/bin/trnscrb-shell" > /tmp/shell-restart.log 2>&1 < /dev/null &
    echo "no unit found — launched detached (log /tmp/shell-restart.log)"
fi
sleep 4

echo "=== 4. layer HUD test (dictation -> hyprctl layers)"
python3 - <<'PY'
import socket, json, time
s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
s.connect("/run/user/1000/trnscrb.sock")
s.sendall((json.dumps({"cmd": "start_dictation", "preset": "message", "save": False}) + "\n").encode())
time.sleep(3)
PY
hyprctl layers 2>&1 | grep -A 3 -i "trnscrb" && echo "LAYER HUD PRESENT" || echo "LAYER HUD NOT IN LAYER LIST"
hyprctl clients 2>&1 | grep -i "trnscrb-hud" && echo "ALSO A REGULAR WINDOW (fallback mode?)" || true
python3 -c '
import socket, time
s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
s.connect("/run/user/1000/trnscrb.sock")
s.sendall(b"{\"cmd\": \"stop_dictation\"}\n")
time.sleep(1); s.close()'
echo "grim: /tmp/hud-test.png"
grim /tmp/hud-test.png && echo "shot taken"

echo "=== 5. paste-landing test"
SRC_BEFORE=$(pactl get-default-source)
SINK=$(pactl get-default-sink)
MONITOR_SRC="$SINK.monitor"
pactl set-default-source "$MONITOR_SRC" && echo "default source -> $MONITOR_SRC"
trap 'pactl set-default-source "$SRC_BEFORE" && echo "restored default source: $SRC_BEFORE"' EXIT

if [ ! -f /tmp/speech.wav ]; then
    echo "no /tmp/speech.wav — re-record one or copy it over; skipping paste test"
    exit 0
fi

# focused terminal window (opened last so it takes focus)
hyprctl eval "hl.dsp.exec_cmd(\"ghostty -e \\\"cat > /tmp/paste-test2.txt\\\"\")" 2>&1
sleep 2

python3 - <<'PY'
import socket, json, time
s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
s.connect("/run/user/1000/trnscrb.sock")
s.sendall((json.dumps({"cmd": "start_dictation", "preset": "message", "save": False}) + "\n").encode())
time.sleep(1)
PY
pw-play /tmp/speech.wav
sleep 2
python3 -c '
import socket, time
s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
s.connect("/run/user/1000/trnscrb.sock")
s.sendall(b"{\"cmd\": \"stop_dictation\"}\n")
time.sleep(2); s.close()'

sleep 3
echo "--- /tmp/paste-test2.txt ---"
cat /tmp/paste-test2.txt 2>/dev/null || echo "(file missing — injection did not land)"
echo "--- daemon log: injection lines ---"
grep -iE "inject|paste|wtype|wl-copy" ~/Library/Logs/trnscrb.log | tail -6
echo "grim: /tmp/paste-test.png"
grim /tmp/paste-test.png && echo "shot taken"
echo "=== done ==="