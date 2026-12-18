#!/usr/bin/env bash
# Deploy the millisecond lab (public market data only: records events and simulates strategies; never trades).
#   scripts/deploy_mslab.sh root@SERVER [batch]      # copy code, (re)start mm-mslab with the given batch (default batch1)
# Separate from the trading app: own directory /opt/money-machine/mslab, own unit mm-mslab, imports only moneymachine.mslab.
set -euo pipefail
HOST="${1:?usage: scripts/deploy_mslab.sh root@SERVER [batch]}"
BATCH="${2:-batch1}"
SSH=(ssh -o BatchMode=yes -i "$HOME/.ssh/money_machine_ed25519")
ROOT=/opt/money-machine/mslab
"${SSH[@]}" "$HOST" "mkdir -p $ROOT/src/moneymachine/mslab $ROOT/data && touch $ROOT/src/moneymachine/__init__.py"
COPYFILE_DISABLE=1 tar --no-xattrs -C src/moneymachine/mslab -czf - --exclude __pycache__ . \
  | "${SSH[@]}" "$HOST" "tar -xzf - -C $ROOT/src/moneymachine/mslab && chown -R mm:mm $ROOT"
"${SSH[@]}" "$HOST" "cat > /etc/systemd/system/mm-mslab.service" <<UNIT
[Unit]
Description=money-machine millisecond lab (public data: record + simulate; never trades)
After=network-online.target

[Service]
User=mm
WorkingDirectory=$ROOT
Environment=PYTHONPATH=$ROOT/src
ExecStart=/opt/money-machine/app/.venv/bin/python -m moneymachine.mslab.run live --out $ROOT/data --batch $BATCH
Restart=always
RestartSec=5
MemoryMax=700M
CPUQuota=100%
Nice=5

[Install]
WantedBy=multi-user.target
UNIT
"${SSH[@]}" "$HOST" "systemctl daemon-reload && systemctl enable mm-mslab >/dev/null 2>&1 && systemctl restart mm-mslab && sleep 3 && systemctl is-active mm-mslab"
