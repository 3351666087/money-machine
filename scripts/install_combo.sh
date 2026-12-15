#!/usr/bin/env bash
# 把组合前向试验（OKX 模拟账户：0.7 × 多空趋势 + 0.3 × 资金费套利）装到服务器上：独立的 systemd 服务 + 定时器
# money-machine-combo，和模拟盘、T1c 趋势账户是不同的进程和账本。只在模拟交易环境运行（服务里固定 MM_REAL_DEMO=1，
# 程序没有这个设置会拒绝运行）。在本机终端运行：
#
#   scripts/install_combo.sh root@服务器IP            # 上传代码和配置，安装服务；定时器保持关闭
#   scripts/install_combo.sh root@服务器IP --enable   # 同上，并打开定时器（每 5 分钟运行一次）
#   scripts/install_combo.sh root@服务器IP --disable  # 关掉定时器
#
# 规则见 research/2026-12-15_组合前向试验登记.md（规则写在 src/moneymachine/combo/rules.py，配置文件里没有规则参数）。
# 密钥不经过这个脚本：用的是服务器 .env 里已有的模拟交易密钥（MM_REAL_API_KEY / MM_REAL_SECRET_KEY / MM_REAL_PASSPHRASE）。
# 组合和 T1c 用同一个模拟账户：打开组合的定时器之前要先关掉 T1c 的（登记第 3 节），脚本会检查。
# 账户的一次性设置（自动借币）用 setup-demo 命令做，见最后的"下一步"。
# 不重启模拟盘。除了 combo 的代码和配置，还会更新 realtrade（组合复用它的下单代码；watch.py 加了给组合用的参数）
# 和监控用的 monitor.py、cli.py：监控每 5 分钟启动一个新进程，下一次运行就开始检查这个账户，并在日报里加上它。
# 组合的账本和行情在 /opt/money-machine/app/runs/real/combo。
set -euo pipefail
HOST="${1:-}"
MODE="${2:-}"
if [[ -z "${HOST}" || ( -n "${MODE}" && "${MODE}" != "--enable" && "${MODE}" != "--disable" ) ]]; then
  echo "用法: scripts/install_combo.sh root@服务器IP [--enable|--disable]" >&2
  exit 1
fi
cd "$(dirname "$0")/.."
KEY="${HOME}/.ssh/money_machine_ed25519"
SSH=(ssh -o ServerAliveInterval=30)
[[ -f "${KEY}" ]] && SSH+=(-i "${KEY}")
APP=/opt/money-machine/app

echo "==> 本地测试"
.venv/bin/python -m pytest -q tests/test_combo.py tests/test_realtrade.py | tail -1

echo "==> 上传 combo 和 realtrade 代码、配置，以及监控模块"
tar -cf - src/moneymachine/combo/__init__.py src/moneymachine/combo/__main__.py src/moneymachine/combo/exchange.py \
  src/moneymachine/combo/market.py src/moneymachine/combo/rules.py src/moneymachine/combo/trader.py \
  src/moneymachine/combo/watch.py \
  src/moneymachine/realtrade/__init__.py src/moneymachine/realtrade/__main__.py \
  src/moneymachine/realtrade/exchange.py src/moneymachine/realtrade/trader.py src/moneymachine/realtrade/watch.py \
  configs/demo_combo.toml src/moneymachine/monitor.py src/moneymachine/cli.py \
  | "${SSH[@]}" "${HOST}" "tar -xf - -C ${APP} && chown -R mm:mm ${APP}/src/moneymachine/combo ${APP}/src/moneymachine/realtrade \
      ${APP}/configs/demo_combo.toml ${APP}/src/moneymachine/monitor.py ${APP}/src/moneymachine/cli.py"

echo "==> 安装服务"
"${SSH[@]}" "${HOST}" MODE="${MODE}" 'bash -s' <<'REMOTE'
set -euo pipefail
APP=/opt/money-machine/app
cat > /etc/systemd/system/money-machine-combo.service <<UNIT
[Unit]
Description=money-machine combination forward trial on the OKX demo account (one run)

[Service]
Type=oneshot
User=mm
Group=mm
WorkingDirectory=${APP}
Environment=HOME=/opt/money-machine
Environment=LD_LIBRARY_PATH=/opt/money-machine/lib
# demo trading only, whatever .env says (the .env loader never overrides a variable that is already set)
Environment=MM_REAL_DEMO=1
ExecStart=${APP}/.venv/bin/python -m moneymachine.combo run-once --config configs/demo_combo.toml
TimeoutStartSec=1500
Nice=5
MemoryMax=400M
UNIT
cat > /etc/systemd/system/money-machine-combo.timer <<UNIT
[Unit]
Description=run the combination trial (demo account) every 5 minutes

[Timer]
OnCalendar=*:0/5
AccuracySec=10s
Persistent=false

[Install]
WantedBy=timers.target
UNIT
systemctl daemon-reload
install -d -o mm -g mm ${APP}/runs/real/combo
case "${MODE}" in
  --enable)
    # 同一个模拟账户上不能两个程序一起下单：T1c 的模拟定时器开着就不打开组合（登记第 3 节）
    if systemctl is-enabled money-machine-real.timer >/dev/null 2>&1 && grep -q '^MM_REAL_DEMO=1' ${APP}/.env 2>/dev/null; then
      echo "T1c 的模拟定时器还开着（和组合是同一个模拟账户）：先运行 scripts/install_real.sh 服务器 --disable，再打开组合" >&2
      exit 3
    fi
    systemctl enable --now money-machine-combo.timer >/dev/null
    systemctl start --no-block money-machine-combo.service   # 立即运行一次，监控不会因为"还没运行过"误报
    echo "定时器已打开，并已立即运行一次" ;;
  --disable) systemctl disable --now money-machine-combo.timer >/dev/null 2>&1 || true; echo "定时器已关闭" ;;
  *)         echo "定时器状态不变（首次安装为关闭）" ;;
esac
echo "---- 不需要密钥的检查：今天按规则该怎么做（假设账户里有 53,268 USDT、没有别的）----"
cd ${APP} && runuser -u mm -- env HOME=/opt/money-machine LD_LIBRARY_PATH=/opt/money-machine/lib \
  .venv/bin/python -m moneymachine.combo plan --assume-usdt 53268 --config configs/demo_combo.toml 2>&1 | tail -20
echo "---- 定时器 ----"
echo "组合：$(systemctl is-enabled money-machine-combo.timer 2>/dev/null || true)；T1c：$(systemctl is-enabled money-machine-real.timer 2>/dev/null || true)"
REMOTE

echo
echo "下一步（都在本机终端运行）："
echo "  1. 关掉 T1c 的模拟定时器：  scripts/install_real.sh ${HOST} --disable"
echo "  2. 检查账户并打开自动借币（会先显示账户设置，--yes 才真的改）："
echo "     ssh ${HOST} 'cd ${APP} && runuser -u mm -- env HOME=/opt/money-machine LD_LIBRARY_PATH=/opt/money-machine/lib MM_REAL_DEMO=1 .venv/bin/python -m moneymachine.combo setup-demo --yes'"
echo "  3. 看一眼按真实账户算出来的计划：  同上，把 'setup-demo --yes' 换成 'plan'"
echo "  4. 确认无误后打开定时器：  scripts/install_combo.sh ${HOST} --enable"
