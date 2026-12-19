#!/usr/bin/env bash
# 把 Upbit 上币跟随程序（规则 F，欧易主账户逐仓永续）装到服务器上：一个常驻的 systemd 服务 money-machine-listing。
# 它读 mslab 公告监视器的 seen.jsonl（/opt/money-machine/mslab/ann），所以只能在服务器上跑。在本机终端运行：
#
#   scripts/install_listing.sh root@服务器IP            # 上传代码和配置，写好服务文件；不启动
#   scripts/install_listing.sh root@服务器IP --paper    # 同上，并以纸面模式启动（不需要密钥，不下单）
#   scripts/install_listing.sh root@服务器IP --demo     # 同上，模拟盘下单（MM_REAL_* 模拟盘密钥）
#   scripts/install_listing.sh root@服务器IP --live     # 同上，真钱（MM_PERP_* 主账户密钥）——需要用户明确同意
#   scripts/install_listing.sh root@服务器IP --disable  # 停掉并关闭服务
#
# 规则：research/2026-12-19_毫秒实验室_Upbit上币登记.md；参数和硬上限：configs/listing.toml、src/moneymachine/listing/config.py。
# 账本在 /opt/money-machine/app/runs/real/listing（纸面 paper/，模拟盘 demo/）。
# --live 会先在主账户上把候选永续设为逐仓 10 倍（setup-leverage --yes），再以真钱模式启动。
set -euo pipefail
HOST="${1:-}"
MODE="${2:-}"
case "${MODE}" in ""|--paper|--demo|--live|--disable) ;; *) HOST="" ;; esac
if [[ -z "${HOST}" ]]; then
  echo "用法: scripts/install_listing.sh root@服务器IP [--paper|--demo|--live|--disable]" >&2
  exit 1
fi
cd "$(dirname "$0")/.."
KEY="${HOME}/.ssh/money_machine_ed25519"
SSH=(ssh -o ServerAliveInterval=30)
[[ -f "${KEY}" ]] && SSH+=(-i "${KEY}")
APP=/opt/money-machine/app

H=$(date -u +%H); M=$(date -u +%M)
if [[ "${H}" == "23" && "${M}" -ge 45 ]] || [[ "${H}" == "00" && "${M}" -lt 30 ]]; then
  echo "现在是 ${H}:${M} UTC，在交易程序的决策时间段（23:45–00:30）里，不部署。" >&2
  exit 1
fi

echo "==> 本地测试"
.venv/bin/python -m pytest -q tests/test_listing.py | tail -1

echo "==> 上传 listing 代码和配置"
tar -cf - src/moneymachine/listing/__init__.py src/moneymachine/listing/__main__.py src/moneymachine/listing/config.py \
  src/moneymachine/listing/engine.py src/moneymachine/listing/exchange.py src/moneymachine/listing/ledger.py \
  src/moneymachine/listing/rules.py configs/listing.toml \
  | "${SSH[@]}" "${HOST}" "tar -xf - -C ${APP} && chown -R mm:mm ${APP}/src/moneymachine/listing ${APP}/configs/listing.toml"

echo "==> 安装服务"
"${SSH[@]}" "${HOST}" MODE="${MODE}" 'bash -s' <<'REMOTE'
set -euo pipefail
APP=/opt/money-machine/app
case "${MODE}" in
  --live) FLAG="--live" ;;
  --demo) FLAG="--demo" ;;
  *)      FLAG="" ;;
esac
cat > /etc/systemd/system/money-machine-listing.service <<UNIT
[Unit]
Description=money-machine Upbit listing follower on OKX (rule F; ${FLAG:-paper})
After=network-online.target

[Service]
Type=simple
User=mm
Group=mm
WorkingDirectory=${APP}
Environment=HOME=/opt/money-machine
Environment=LD_LIBRARY_PATH=/opt/money-machine/lib
ExecStart=${APP}/.venv/bin/python -m moneymachine.listing run --config configs/listing.toml ${FLAG}
Restart=always
RestartSec=10
Nice=-5
MemoryMax=400M

[Install]
WantedBy=multi-user.target
UNIT
systemctl daemon-reload
install -d -o mm -g mm ${APP}/runs/real/listing
cd ${APP}
echo "---- 会交易的永续（公开数据）----"
runuser -u mm -- env HOME=/opt/money-machine LD_LIBRARY_PATH=/opt/money-machine/lib \
  .venv/bin/python -m moneymachine.listing universe --config configs/listing.toml 2>&1 | grep -v " INFO " | head -2 | cut -c1-400 || true
case "${MODE}" in
  --live)
    if ! grep -q '^MM_PERP_API_KEY=.' ${APP}/.env 2>/dev/null; then
      echo "服务器 .env 里没有 MM_PERP_API_KEY" >&2; exit 3
    fi
    echo "---- 给候选永续设好逐仓杠杆（开仓时就不用再花一次请求）----"
    runuser -u mm -- env HOME=/opt/money-machine LD_LIBRARY_PATH=/opt/money-machine/lib \
      .venv/bin/python -m moneymachine.listing setup-leverage --config configs/listing.toml --yes 2>&1 | grep -v " INFO " | tail -3 \
      || echo "（有的没设上：开仓时程序会再设）"
    systemctl enable money-machine-listing.service >/dev/null; systemctl restart money-machine-listing.service
    echo "已以真钱模式启动" ;;
  --demo|--paper)
    systemctl enable money-machine-listing.service >/dev/null; systemctl restart money-machine-listing.service
    echo "已以 ${MODE#--} 模式启动" ;;
  --disable)
    systemctl disable --now money-machine-listing.service >/dev/null 2>&1 || true; echo "服务已停止并关闭" ;;
  *) echo "服务文件已写好，未启动（$(systemctl is-active money-machine-listing.service 2>/dev/null || true)）" ;;
esac
sleep 3
systemctl --no-pager --lines=8 status money-machine-listing.service 2>/dev/null | tail -8 || true
REMOTE
