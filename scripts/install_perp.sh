#!/usr/bin/env bash
# 把永续趋势真钱账户（欧易主账户，BTC/ETH 永续，多空趋势 2 倍）装到服务器上：独立的 systemd 服务 + 定时器
# money-machine-perp，和模拟盘、组合模拟账户是不同的进程和账本。真钱：服务里不设 MM_PERP_DEMO。在本机终端运行：
#
#   scripts/install_perp.sh root@服务器IP            # 上传代码和配置，安装服务；定时器保持关闭
#   scripts/install_perp.sh root@服务器IP --enable   # 同上，并打开定时器（每 5 分钟运行一次）
#   scripts/install_perp.sh root@服务器IP --disable  # 关掉定时器
#
# 规则见 research/2026-12-18_三倍永续多空趋势登记.md 和它的结果（按 2 倍运行），写在 src/moneymachine/perp/trader.py。
# 密钥不经过这个脚本：用 scripts/set_perp_keys.sh 写进服务器 .env（MM_PERP_API_KEY / MM_PERP_SECRET_KEY / MM_PERP_PASSPHRASE）。
# 会一起更新 combo（永续程序复用它的下单和记账代码）、realtrade、监控用的 monitor.py 和 cli.py：
# 监控每 5 分钟启动一个新进程，下一次运行就开始检查这个账户，并在日报里加上它。
# 账本和行情在 /opt/money-machine/app/runs/real/perp2x。
set -euo pipefail
HOST="${1:-}"
MODE="${2:-}"
if [[ -z "${HOST}" || ( -n "${MODE}" && "${MODE}" != "--enable" && "${MODE}" != "--disable" ) ]]; then
  echo "用法: scripts/install_perp.sh root@服务器IP [--enable|--disable]" >&2
  exit 1
fi
cd "$(dirname "$0")/.."
KEY="${HOME}/.ssh/money_machine_ed25519"
SSH=(ssh -o ServerAliveInterval=30)
[[ -f "${KEY}" ]] && SSH+=(-i "${KEY}")
APP=/opt/money-machine/app

H=$(date -u +%H); M=$(date -u +%M)
if [[ "${H}" == "23" && "${M}" -ge 45 ]] || [[ "${H}" == "00" && "${M}" -lt 30 ]]; then
  echo "现在是 ${H}:${M} UTC，在每天决策的时间段（23:45–00:30）里，不部署。" >&2
  exit 1
fi

echo "==> 本地测试"
.venv/bin/python -m pytest -q tests/test_perp.py tests/test_combo.py tests/test_realtrade.py | tail -1

echo "==> 上传 perp、combo、realtrade 代码、配置，以及监控模块"
tar -cf - src/moneymachine/perp/__init__.py src/moneymachine/perp/__main__.py src/moneymachine/perp/exchange.py \
  src/moneymachine/perp/trader.py src/moneymachine/perp/watch.py \
  src/moneymachine/combo/__init__.py src/moneymachine/combo/__main__.py src/moneymachine/combo/exchange.py \
  src/moneymachine/combo/market.py src/moneymachine/combo/rules.py src/moneymachine/combo/trader.py \
  src/moneymachine/combo/watch.py \
  src/moneymachine/realtrade/__init__.py src/moneymachine/realtrade/__main__.py \
  src/moneymachine/realtrade/exchange.py src/moneymachine/realtrade/trader.py src/moneymachine/realtrade/watch.py \
  configs/perp2x.toml src/moneymachine/monitor.py src/moneymachine/cli.py \
  | "${SSH[@]}" "${HOST}" "tar -xf - -C ${APP} && chown -R mm:mm ${APP}/src/moneymachine/perp ${APP}/src/moneymachine/combo \
      ${APP}/src/moneymachine/realtrade ${APP}/configs/perp2x.toml ${APP}/src/moneymachine/monitor.py ${APP}/src/moneymachine/cli.py"

echo "==> 安装服务"
"${SSH[@]}" "${HOST}" MODE="${MODE}" 'bash -s' <<'REMOTE'
set -euo pipefail
APP=/opt/money-machine/app
cat > /etc/systemd/system/money-machine-perp.service <<UNIT
[Unit]
Description=money-machine perp trend account on the OKX main account (real money, one run)

[Service]
Type=oneshot
User=mm
Group=mm
WorkingDirectory=${APP}
Environment=HOME=/opt/money-machine
Environment=LD_LIBRARY_PATH=/opt/money-machine/lib
ExecStart=${APP}/.venv/bin/python -m moneymachine.perp run-once --config configs/perp2x.toml
TimeoutStartSec=1500
Nice=5
MemoryMax=400M
UNIT
cat > /etc/systemd/system/money-machine-perp.timer <<UNIT
[Unit]
Description=run the perp trend account (OKX main account) every 5 minutes

[Timer]
OnCalendar=*:0/5
AccuracySec=10s
Persistent=false

[Install]
WantedBy=timers.target
UNIT
systemctl daemon-reload
install -d -o mm -g mm ${APP}/runs/real/perp2x
case "${MODE}" in
  --enable)
    if ! grep -q '^MM_PERP_API_KEY=.' ${APP}/.env 2>/dev/null; then
      echo "服务器 .env 里还没有 MM_PERP_API_KEY：先运行 scripts/set_perp_keys.sh" >&2
      exit 3
    fi
    systemctl enable --now money-machine-perp.timer >/dev/null
    systemctl start --no-block money-machine-perp.service
    echo "定时器已打开，并已立即运行一次" ;;
  --disable) systemctl disable --now money-machine-perp.timer >/dev/null 2>&1 || true; echo "定时器已关闭" ;;
  *)         echo "定时器状态不变（首次安装为关闭）" ;;
esac
echo "---- 不需要密钥的检查：今天按规则该怎么做（假设账户里有 47.83 USDT、没有仓位）----"
cd ${APP} && runuser -u mm -- env HOME=/opt/money-machine LD_LIBRARY_PATH=/opt/money-machine/lib \
  .venv/bin/python -m moneymachine.perp plan --assume-usdt 47.83 --config configs/perp2x.toml 2>&1 | grep -v " INFO " | tail -8
echo "---- 定时器 ----"
echo "永续：$(systemctl is-enabled money-machine-perp.timer 2>/dev/null || true)；组合：$(systemctl is-enabled money-machine-combo.timer 2>/dev/null || true)"
REMOTE
