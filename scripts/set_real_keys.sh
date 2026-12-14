#!/usr/bin/env bash
# 把 T1c 账户的 OKX 密钥写进服务器的 .env。在本机终端运行：
#
#   scripts/set_real_keys.sh root@服务器IP --demo    # 模拟交易环境的密钥（阶段 0）
#   scripts/set_real_keys.sh root@服务器IP --live    # 真钱子账户的密钥（阶段 1 才用，需要先单独确认）
#
# 三个值在终端里输入，不回显，直接经 SSH 送到服务器：不写进本机的任何文件，不进命令历史。
# 服务器上只替换 MM_REAL_ 开头的几行，.env 里其他内容不动。写完后在服务器上检查一次密钥和账户。
# 从模拟环境换到真钱账户（或反过来）时：定时器会被关掉，旧环境的账本挪到 runs/real/t1c.demo-until-日期（或 .live-until-日期），
# 新环境从空账本开始。同一环境里换密钥不动账本。
set -euo pipefail
HOST="${1:-}"
MODE="${2:-}"
if [[ -z "${HOST}" || ( "${MODE}" != "--demo" && "${MODE}" != "--live" ) ]]; then
  echo "用法: scripts/set_real_keys.sh root@服务器IP --demo|--live" >&2
  exit 1
fi
DEMO=""
[[ "${MODE}" == "--demo" ]] && DEMO=1
KEY="${HOME}/.ssh/money_machine_ed25519"
SSH=(ssh -o ServerAliveInterval=30)
[[ -f "${KEY}" ]] && SSH+=(-i "${KEY}")

echo "依次粘贴三个值，每个粘贴后按回车（输入不会显示）："
read -r -s -p "API key: " K; echo
read -r -s -p "Secret key: " S; echo
read -r -s -p "Passphrase: " P; echo
if [[ -z "${K}" || -z "${S}" || -z "${P}" ]]; then
  echo "三个值都不能为空，什么都没有写。" >&2
  exit 1
fi

printf 'MM_REAL_API_KEY=%s\nMM_REAL_SECRET_KEY=%s\nMM_REAL_PASSPHRASE=%s\nMM_REAL_DEMO=%s\n' "${K}" "${S}" "${P}" "${DEMO}" \
  | "${SSH[@]}" "${HOST}" '
set -e
umask 077
F=/opt/money-machine/app/.env
D=/opt/money-machine/app/runs/real/t1c
touch "$F"
HAD=$(grep -c "^MM_REAL_API_KEY=." "$F" || true)
OLD=$(grep "^MM_REAL_DEMO=" "$F" | tail -1 | cut -d= -f2 || true)
{ grep -v "^MM_REAL_" "$F" || true; cat; } > "$F.new"
NEW=$(grep "^MM_REAL_DEMO=" "$F.new" | tail -1 | cut -d= -f2 || true)
chown mm:mm "$F.new"
chmod 600 "$F.new"
if [ "$HAD" -gt 0 ] && [ "$OLD" != "$NEW" ] && [ -e "$D/ledger.sqlite" ]; then
  # 模拟环境和真钱账户不能共用一本账（订单、成本统计、净值都会混在一起）：
  # 换环境时先关定时器，等正在进行的运行结束，把旧账本原样挪开，新环境从空账本开始。
  WAS=$(systemctl is-enabled money-machine-real.timer 2>/dev/null || true)
  systemctl disable --now money-machine-real.timer >/dev/null 2>&1 || true
  if command -v flock >/dev/null && [ -e "$D/lock" ]; then
    if ! flock -w 900 "$D/lock" true; then
      rm -f "$F.new"
      [ "$WAS" = enabled ] && systemctl enable --now money-machine-real.timer >/dev/null 2>&1
      echo "还有一次运行 15 分钟没结束：密钥没有写入，什么都没有改。"
      exit 1
    fi
  fi
  TAG=live; [ "$OLD" = 1 ] && TAG=demo
  KEEP="${D}.${TAG}-until-$(date -u +%Y%m%d-%H%M%S)"
  mv "$D" "$KEEP"
  install -d -o mm -g mm "$D"
  echo "环境变了（之前是 ${TAG}）：定时器已关闭；旧账本挪到 ${KEEP} ；新环境从空账本开始。"
fi
mv "$F.new" "$F"
echo "已写入服务器的 .env（只显示变量名）："
grep -o "^MM_REAL_[A-Z_]*" "$F" | tr "\n" " "
echo'
unset K S P

echo "==> 在服务器上检查密钥和账户"
"${SSH[@]}" "${HOST}" '
cd /opt/money-machine/app
if [ ! -f src/moneymachine/realtrade/__main__.py ]; then
  echo "服务器上还没有安装这个程序：先运行 scripts/install_real.sh，再运行一次本脚本的检查，或直接进行下一步。"
  exit 0
fi
runuser -u mm -- env HOME=/opt/money-machine LD_LIBRARY_PATH=/opt/money-machine/lib \
  .venv/bin/python -m moneymachine.realtrade check 2>&1 | grep -v -i "warning" | tail -12'
