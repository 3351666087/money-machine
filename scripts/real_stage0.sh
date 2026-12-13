#!/usr/bin/env bash
# 阶段 0 演练：在 OKX【模拟交易】环境里把下单全流程跑一遍，并打印对照通过标准的汇总。
# 在本机终端运行（先运行过 scripts/install_real.sh，并已把模拟交易的密钥和 MM_REAL_DEMO=1 写进服务器的 .env）：
#
#   scripts/real_stage0.sh root@服务器IP
#
# 只在模拟交易环境里运行：密钥不是模拟交易的，第 1 步就停。不碰模拟盘，不改任何配置。
# 做的事：检查密钥 → 把模拟账户自带的 BTC、ETH 卖成 USDT → 正常运行一次 → 下单演练 3 轮
# （每轮 BTC、ETH 各买入约 15 USDT 再卖出：先挂单，90 秒没成交改限价吃单）→ 下单途中强行中断再恢复
# → 紧急停止和恢复 → 汇总。全程大约 20–30 分钟。
set -euo pipefail
HOST="${1:-}"
if [[ -z "${HOST}" ]]; then
  echo "用法: scripts/real_stage0.sh root@服务器IP" >&2
  exit 1
fi
KEY="${HOME}/.ssh/money_machine_ed25519"
SSH=(ssh -o ServerAliveInterval=30)
[[ -f "${KEY}" ]] && SSH+=(-i "${KEY}")

"${SSH[@]}" "${HOST}" 'bash -s' <<'REMOTE'
set -uo pipefail
cd /opt/money-machine/app
R=(runuser -u mm -- env HOME=/opt/money-machine LD_LIBRARY_PATH=/opt/money-machine/lib .venv/bin/python -m moneymachine.realtrade)
quiet() { grep -v -i "warning" | tail -"${1:-3}"; }

echo "== 1. 密钥和账户 =="
out=$("${R[@]}" check 2>&1) || { echo "${out}" | tail -3; echo "检查没有通过，停止。"; exit 1; }
echo "${out}" | grep -v -i "warning"
if ! echo "${out}" | grep -q '"demo": true'; then
  echo "这组密钥不是模拟交易环境的（需要模拟交易的密钥，并在 .env 里写 MM_REAL_DEMO=1）。停止。"
  exit 1
fi
if systemctl is-active --quiet money-machine-real.timer; then
  echo "定时器开着：演练期间先关掉，结束后恢复。"
  systemctl stop money-machine-real.timer
  trap 'systemctl start money-machine-real.timer' EXIT
fi

echo "== 2. 把模拟账户自带的 BTC、ETH 卖成 USDT（同时演练紧急清仓）=="
"${R[@]}" flatten --yes 2>&1 | quiet 2
"${R[@]}" resume --yes 2>&1 | quiet 1
"${R[@]}" check 2>&1 | grep -A4 '"USDT"' | head -5

echo "== 3. 正常运行一次（按今天的规则）=="
"${R[@]}" run-once 2>&1 | quiet 1

echo "== 4. 下单演练 3 轮 =="
for k in 1 2 3; do
  echo "-- 第 ${k} 轮 --"
  "${R[@]}" drill --yes 2>&1 | quiet 12
done

echo "== 5. 下单途中强行中断，再由下一次运行收拾 =="
timeout -s INT 25 "${R[@]}" drill --yes >/dev/null 2>&1
echo "（已在第 25 秒中断）"
"${R[@]}" run-once 2>&1 | quiet 1

echo "== 6. 紧急停止和恢复 =="
"${R[@]}" stop 2>&1 | quiet 1
echo "停止后运行一次，应当显示 stopped：$("${R[@]}" run-once 2>&1 | quiet 1)"
"${R[@]}" resume --yes 2>&1 | quiet 1
echo "恢复后运行一次：$("${R[@]}" run-once 2>&1 | quiet 1)"

echo "== 7. 收尾：卖掉中断时可能留下的币 =="
"${R[@]}" flatten --yes 2>&1 | quiet 1
"${R[@]}" resume --yes 2>&1 | quiet 1

echo "== 8. 汇总（对照阶段 0 的通过标准）=="
"${R[@]}" report 2>&1 | grep -v -i "warning"
echo "-- 状态 --"
"${R[@]}" status 2>&1 | grep -v -i "warning"
REMOTE
