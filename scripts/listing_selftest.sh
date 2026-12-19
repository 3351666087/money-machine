#!/usr/bin/env bash
# 上币跟随程序的真单自检：在欧易主账户上，用最小仓位（约 1–6 USDT 名义，手续费约 0.002 USDT）把程序的下单路径
# 真实走一遍：开仓（optimal_limit_ioc，逐仓）→ 交易所追踪止损（move_order_stop，只减仓）→ 平仓（close-position）
# → 撤掉剩下的止损单 → 确认仓位和委托都清零。用的币是程序永远不会交易的（已在 Upbit 韩元区，如 DOGE），不碰 BTC/ETH，
# 不影响正在运行的跟随程序和趋势程序。在本机终端运行：
#
#   scripts/listing_selftest.sh root@服务器IP           # 上传自检代码并下真单
#   scripts/listing_selftest.sh root@服务器IP --plan    # 只看计划（选哪个币、多大），不下单
#
# 结果追加到服务器的 /opt/money-machine/app/runs/real/listing/selftest.jsonl。
set -euo pipefail
HOST="${1:-}"
MODE="${2:-}"
if [[ -z "${HOST}" || ( -n "${MODE}" && "${MODE}" != "--plan" ) ]]; then
  echo "用法: scripts/listing_selftest.sh root@服务器IP [--plan]" >&2
  exit 1
fi
cd "$(dirname "$0")/.."
KEY="${HOME}/.ssh/money_machine_ed25519"
SSH=(ssh -o ServerAliveInterval=30)
[[ -f "${KEY}" ]] && SSH+=(-i "${KEY}")
APP=/opt/money-machine/app
H=$(date -u +%H); M=$(date -u +%M)
if [[ "${H}" == "23" && "${M}" -ge 45 ]] || [[ "${H}" == "00" && "${M}" -lt 30 ]]; then
  echo "现在是 ${H}:${M} UTC，在交易程序的决策时间段（23:45–00:30）里，不跑自检。" >&2
  exit 1
fi
YES="--yes"
[[ "${MODE}" == "--plan" ]] && YES=""
echo "==> 上传自检代码"
tar -cf - src/moneymachine/listing/selftest.py \
  | "${SSH[@]}" "${HOST}" "tar -xf - -C ${APP} && chown mm:mm ${APP}/src/moneymachine/listing/selftest.py"
echo "==> 自检（${YES:-只看计划}）"
"${SSH[@]}" "${HOST}" "cd ${APP} && runuser -u mm -- env HOME=/opt/money-machine LD_LIBRARY_PATH=/opt/money-machine/lib \
  .venv/bin/python -m moneymachine.listing.selftest ${YES}"
