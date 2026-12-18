#!/usr/bin/env bash
# 把永续趋势真钱账户（欧易主账户）的 API 密钥写进服务器的 .env。在本机终端运行：
#
#   scripts/set_perp_keys.sh root@服务器IP                 # 三个值都写
#   scripts/set_perp_keys.sh root@服务器IP --passphrase    # 只重写 Passphrase（输错时用，API key 和 Secret 不动）
#
# 三个值在终端里输入，不回显，直接经 SSH 送到服务器：不写进本机的任何文件，不进命令历史。
# 服务器上只替换送过去的那几行（MM_PERP_ 开头），.env 里其他内容（包括组合模拟账户用的 MM_REAL_*）不动。
# 写完后在服务器上只读检查一次：密钥权限（不能有提现）、是否绑定 IP、账户模式、持仓模式、杠杆、余额。
set -euo pipefail
HOST="${1:-}"
ONLY="${2:-}"
if [[ -z "${HOST}" || ( -n "${ONLY}" && "${ONLY}" != "--passphrase" ) ]]; then
  echo "用法: scripts/set_perp_keys.sh root@服务器IP [--passphrase]" >&2
  exit 1
fi
KEY="${HOME}/.ssh/money_machine_ed25519"
SSH=(ssh -o ServerAliveInterval=30)
[[ -f "${KEY}" ]] && SSH+=(-i "${KEY}")

if [[ "${ONLY}" == "--passphrase" ]]; then
  echo "只重写 Passphrase（API key 和 Secret 保持服务器上已有的）。粘贴后按回车（输入不会显示）："
  read -r -s -p "Passphrase: " P; echo
  if [[ -z "${P}" ]]; then echo "不能为空，什么都没有写。" >&2; exit 1; fi
  LINES=$(printf 'MM_PERP_PASSPHRASE=%s\n' "${P}")
else
  echo "依次粘贴三个值，每个粘贴后按回车（输入不会显示）："
  read -r -s -p "API key: " K; echo
  read -r -s -p "Secret key: " S; echo
  read -r -s -p "Passphrase: " P; echo
  if [[ -z "${K}" || -z "${S}" || -z "${P}" ]]; then
    echo "三个值都不能为空，什么都没有写。" >&2
    exit 1
  fi
  LINES=$(printf 'MM_PERP_API_KEY=%s\nMM_PERP_SECRET_KEY=%s\nMM_PERP_PASSPHRASE=%s\n' "${K}" "${S}" "${P}")
fi

printf '%s\n' "${LINES}" \
  | "${SSH[@]}" "${HOST}" '
set -e
umask 077
F=/opt/money-machine/app/.env
touch "$F"
IN=$(cat)
NAMES=$(printf "%s\n" "$IN" | cut -d= -f1 | paste -sd"|" -)
{ grep -v -E "^(${NAMES})=" "$F" || true; printf "%s\n" "$IN"; } > "$F.new"
chown mm:mm "$F.new"
chmod 600 "$F.new"
mv "$F.new" "$F"
echo "已写入服务器的 .env（只显示变量名）："
grep -o "^MM_PERP_[A-Z_]*" "$F" | tr "\n" " "
echo'
unset K S P LINES

echo "==> 在服务器上只读检查密钥和账户"
"${SSH[@]}" "${HOST}" '
cd /opt/money-machine/app
if [ ! -f src/moneymachine/perp/__main__.py ]; then
  echo "服务器上还没有安装这个程序：先运行 scripts/install_perp.sh"
  exit 0
fi
runuser -u mm -- env HOME=/opt/money-machine LD_LIBRARY_PATH=/opt/money-machine/lib \
  .venv/bin/python -m moneymachine.perp check 2>&1 | grep -v " INFO " | tail -40'
