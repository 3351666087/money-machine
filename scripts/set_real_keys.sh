#!/usr/bin/env bash
# 把 T1c 账户的 OKX 密钥写进服务器的 .env。在本机终端运行：
#
#   scripts/set_real_keys.sh root@服务器IP --demo    # 模拟交易环境的密钥（阶段 0）
#   scripts/set_real_keys.sh root@服务器IP --live    # 真钱子账户的密钥（阶段 1 才用，需要先单独确认）
#
# 三个值在终端里输入，不回显，直接经 SSH 送到服务器：不写进本机的任何文件，不进命令历史。
# 服务器上只替换 MM_REAL_ 开头的几行，.env 里其他内容不动。写完后在服务器上检查一次密钥和账户。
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
touch "$F"
{ grep -v "^MM_REAL_" "$F" || true; cat; } > "$F.new"
chown mm:mm "$F.new"
chmod 600 "$F.new"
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
