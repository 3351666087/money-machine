#!/usr/bin/env bash
# Install the conditional short-put paper book on the server (public data only, no keys, no orders).
#   scripts/install_optpaper.sh root@SERVER_IP
# Separate systemd service + hourly timer; book under /opt/money-machine/app/runs/paper/optput.
set -euo pipefail
HOST="${1:?usage: scripts/install_optpaper.sh root@SERVER_IP}"
cd "$(dirname "$0")/.."
KEY="${HOME}/.ssh/money_machine_ed25519"
SSH=(ssh -o BatchMode=yes -i "${KEY}")
APP=/opt/money-machine/app
tar -cf - src/moneymachine/optpaper.py | "${SSH[@]}" "${HOST}" "tar -xf - -C ${APP} && chown mm:mm ${APP}/src/moneymachine/optpaper.py"
"${SSH[@]}" "${HOST}" bash -s <<EOF
set -euo pipefail
cat > /etc/systemd/system/money-machine-optpaper.service <<UNIT
[Unit]
Description=money-machine conditional short-put paper book (one run)
After=network-online.target

[Service]
Type=oneshot
User=mm
WorkingDirectory=${APP}
Environment=HOME=/opt/money-machine LD_LIBRARY_PATH=/opt/money-machine/lib
ExecStart=${APP}/.venv/bin/python -m moneymachine.optpaper run-once
TimeoutStartSec=600
UNIT
cat > /etc/systemd/system/money-machine-optpaper.timer <<UNIT
[Unit]
Description=money-machine conditional short-put paper book, hourly

[Timer]
OnCalendar=*-*-* *:12:00
Persistent=true

[Install]
WantedBy=timers.target
UNIT
install -d -o mm -g mm ${APP}/runs/paper/optput
systemctl daemon-reload
systemctl enable --now money-machine-optpaper.timer
systemctl start money-machine-optpaper.service
systemctl --no-pager --lines=0 status money-machine-optpaper.service | head -4 || true
journalctl -u money-machine-optpaper.service -n 3 --no-pager -o cat
EOF
