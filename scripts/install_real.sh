#!/usr/bin/env bash
# 把真钱趋势账户（T1c，OKX 现货）装到服务器上：独立的 systemd 服务 + 定时器，和模拟盘是两个进程。
# 在本机终端运行：
#
#   scripts/install_real.sh root@服务器IP            # 上传代码和配置，安装服务；定时器保持关闭
#   scripts/install_real.sh root@服务器IP --enable   # 同上，并打开定时器（每 5 分钟运行一次）
#   scripts/install_real.sh root@服务器IP --disable  # 关掉定时器
#
# 规则见 research/2026-12-13_趋势策略上真钱评审规则.md。
# 密钥不经过这个脚本：请自己登录服务器，把 MM_REAL_API_KEY / MM_REAL_SECRET_KEY / MM_REAL_PASSPHRASE
# （模拟交易环境再加 MM_REAL_DEMO=1）写进 /opt/money-machine/app/.env。
# 不重启模拟盘。除了 realtrade 的代码和配置，还会更新监控用的 monitor.py 和 cli.py：
# 监控每 5 分钟启动一个新进程，下一次运行就用上新代码，开始检查这个账户，并在日报里加上它和资金费观察。
# 真钱账户的账本和行情在 /opt/money-machine/app/runs/real/t1c。
set -euo pipefail
HOST="${1:-}"
MODE="${2:-}"
if [[ -z "${HOST}" || ( -n "${MODE}" && "${MODE}" != "--enable" && "${MODE}" != "--disable" ) ]]; then
  echo "用法: scripts/install_real.sh root@服务器IP [--enable|--disable]" >&2
  exit 1
fi
cd "$(dirname "$0")/.."
KEY="${HOME}/.ssh/money_machine_ed25519"
SSH=(ssh -o ServerAliveInterval=30)
[[ -f "${KEY}" ]] && SSH+=(-i "${KEY}")
APP=/opt/money-machine/app

echo "==> 本地测试"
.venv/bin/python -m pytest -q tests/test_realtrade.py | tail -1

echo "==> 上传 realtrade 代码和配置，以及监控模块"
tar -cf - src/moneymachine/realtrade/__init__.py src/moneymachine/realtrade/__main__.py \
  src/moneymachine/realtrade/exchange.py src/moneymachine/realtrade/trader.py src/moneymachine/realtrade/watch.py \
  configs/real_t1c.toml src/moneymachine/monitor.py src/moneymachine/cli.py \
  | "${SSH[@]}" "${HOST}" "tar -xf - -C ${APP} && chown -R mm:mm ${APP}/src/moneymachine/realtrade \
      ${APP}/configs/real_t1c.toml ${APP}/src/moneymachine/monitor.py ${APP}/src/moneymachine/cli.py"

echo "==> 安装服务"
"${SSH[@]}" "${HOST}" MODE="${MODE}" 'bash -s' <<'REMOTE'
set -euo pipefail
APP=/opt/money-machine/app
cat > /etc/systemd/system/money-machine-real.service <<UNIT
[Unit]
Description=money-machine real trend account T1c (one run)

[Service]
Type=oneshot
User=mm
Group=mm
WorkingDirectory=${APP}
Environment=HOME=/opt/money-machine
Environment=LD_LIBRARY_PATH=/opt/money-machine/lib
ExecStart=${APP}/.venv/bin/python -m moneymachine.realtrade run-once --config configs/real_t1c.toml
TimeoutStartSec=1500
Nice=5
MemoryMax=400M
UNIT
cat > /etc/systemd/system/money-machine-real.timer <<UNIT
[Unit]
Description=run the real trend account every 5 minutes

[Timer]
OnCalendar=*:0/5
AccuracySec=10s
Persistent=false

[Install]
WantedBy=timers.target
UNIT
systemctl daemon-reload
install -d -o mm -g mm ${APP}/runs/real/t1c
case "${MODE}" in
  --enable)  systemctl enable --now money-machine-real.timer >/dev/null
             systemctl start --no-block money-machine-real.service   # 立即运行一次，监控不会因为"还没运行过"误报
             echo "定时器已打开，并已立即运行一次" ;;
  --disable) systemctl disable --now money-machine-real.timer >/dev/null 2>&1 || true; echo "定时器已关闭" ;;
  *)         echo "定时器状态不变（首次安装为关闭）" ;;
esac
echo "---- 不需要密钥的检查：今天按规则该怎么做（假设账户里有 100 USDT）----"
cd ${APP} && runuser -u mm -- env HOME=/opt/money-machine LD_LIBRARY_PATH=/opt/money-machine/lib \
  .venv/bin/python -m moneymachine.realtrade plan --assume-usdt 100 --config configs/real_t1c.toml 2>&1 | tail -4
echo "---- 监控模块检查：资金费观察这一行（只用公开行情）----"
runuser -u mm -- env HOME=/opt/money-machine LD_LIBRARY_PATH=/opt/money-machine/lib .venv/bin/python -c \
  "import time; from moneymachine.realtrade import watch; from moneymachine.monitor import funding_line; print(funding_line(int(time.time() * 1000)))"
echo "---- 定时器 ----"
systemctl is-enabled money-machine-real.timer 2>/dev/null || true
REMOTE

echo
echo "下一步（都在服务器上，由你自己操作）："
echo "  1. 把密钥写进 ${APP}/.env（模拟交易环境加一行 MM_REAL_DEMO=1）"
echo "  2. 检查密钥和账户：  cd ${APP} && runuser -u mm -- .venv/bin/python -m moneymachine.realtrade check"
echo "  3. 模拟交易环境的演练（阶段 0）：  scripts/real_stage0.sh ${HOST}"
echo "  4. 确认无误后打开定时器：  scripts/install_real.sh ${HOST} --enable"
