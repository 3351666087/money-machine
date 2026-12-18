#!/bin/zsh
# Multi-day health + performance snapshot of the paper run (read-only), plus services and alerts.
#   scripts/status_report.sh root@SERVER_IP
set -euo pipefail
HOST=${1:?usage: scripts/status_report.sh root@SERVER_IP}
cd "$(dirname "$0")/.."
SSH=(ssh -i ~/.ssh/money_machine_ed25519 "${HOST}")
"${SSH[@]}" 'cd /opt/money-machine/app && runuser -u mm -- .venv/bin/python -' < scripts/status_report.py
"${SSH[@]}" 'echo "== services"; systemctl is-active money-machine-paper money-machine-collect money-machine-execlab money-machine-monitor.timer | tr "\n" " "; echo
echo "== memory (MB): paper $(( $(systemctl show money-machine-paper -p MemoryCurrent --value) / 1048576 )), collect $(( $(systemctl show money-machine-collect -p MemoryCurrent --value) / 1048576 )), execlab $(( $(systemctl show money-machine-execlab -p MemoryCurrent --value) / 1048576 ))"
echo "== disk: $(df -h / | tail -1 | awk "{print \$4\" free (\"\$5\" used)\"}")"
echo "== paper errors in log (21 days): $(journalctl -u money-machine-paper --since -21d --no-pager -o cat | grep -c -i -E "traceback|error")"
echo "== messages delivered (21 days; log tag lists the channels, e.g. [pushplus,email]), daily reports counted, others listed:"; journalctl -u money-machine-monitor --since -21d --no-pager -o cat | grep -E -A1 "INFO +\[[a-z,]+\] " > /tmp/mm_mail.txt; echo "  daily reports: $(grep -c "刷钱机日报" /tmp/mm_mail.txt)"; grep -v "刷钱机日报" /tmp/mm_mail.txt | grep -v "^--" | sed "s/^/  /" | tail -24; rm -f /tmp/mm_mail.txt
echo "== uptime: $(uptime -p)"; echo "== service restarts: paper $(systemctl show money-machine-paper -p NRestarts --value), since $(systemctl show money-machine-paper -p ActiveEnterTimestamp --value)"
echo "== open alerts:"; head -c 400 /opt/money-machine/app/runs/monitor_state.json; echo'
