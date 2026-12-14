#!/usr/bin/env bash
# 从候选币名单（store/ml/candidates.txt）里删掉 OKX 已经下架的永续合约。
#
#   scripts/drop_candidate.sh PNUT-USDT-SWAP [更多合约...]          # 本机的名单：在项目目录里运行
#   scripts/server.sh root@服务器IP drop-candidate PNUT-USDT-SWAP   # 服务器上的名单（把本脚本传过去运行）
#
# 只删不加，而且只删 OKX 明确回答"合约不存在"（代码 51001）的合约：
#   - 还在交易的合约拒绝删除。删掉它，模拟盘各组就拿不到它的行情和合约参数，等于改了各组能交易的范围；
#   - OKX 查不到（网络、限流、看不懂的回答）时不动名单；
#   - 一次给几个合约时，有一个不符合就一个都不删。
# 改之前先备份成 candidates.txt.bak-日期-时间（UTC）。不重启任何服务，也不需要重启：
#   - 运行中的模拟盘只在启动时读这个文件；合约下架后它自己会停用该合约（有持仓按最后价格了结）；
#   - 监控每小时读一次这个文件，之后"候选币已下架"的告警自动恢复。
# 为什么不用 mm ml data 重新生成名单：那会同时加入新的币，改变运行中各组能交易的范围。
# 环境变量 MM_CANDIDATES 可以指向别的名单文件（测试用）。
set -euo pipefail
FILE="${MM_CANDIDATES:-store/ml/candidates.txt}"
API="https://www.okx.com/api/v5/public/instruments?instType=SWAP&instId="

if [[ $# -lt 1 ]]; then
  echo "用法: scripts/drop_candidate.sh 合约名 [合约名...]   例如 PNUT-USDT-SWAP" >&2
  exit 1
fi
if [[ ! -f "${FILE}" ]]; then
  echo "找不到 ${FILE}（要在项目目录里运行）" >&2
  exit 1
fi
for sym in "$@"; do
  if [[ ! "${sym}" =~ ^[A-Z0-9]+-USDT-SWAP$ ]]; then
    echo "不是 OKX USDT 永续合约的名字: ${sym}" >&2
    exit 1
  fi
done

drop=()
for sym in "$@"; do
  if ! grep -qxF -e "${sym}" "${FILE}"; then
    echo "${sym}: 不在名单里，跳过"
    continue
  fi
  if ! ans=$(curl -sS -m 20 "${API}${sym}"); then
    echo "${sym}: 查询 OKX 失败，名单没有改动" >&2
    exit 2
  fi
  case "${ans}" in
    *'"code":"51001"'*)
      drop+=("${sym}") ;;
    *'"code":"0"'*"\"instId\":\"${sym}\""*)
      echo "${sym}: OKX 上还有这个合约，拒绝删除。名单没有改动" >&2
      exit 3 ;;
    *)
      echo "${sym}: OKX 没有回答\"合约不存在\"，名单没有改动。回答是: ${ans:0:200}" >&2
      exit 2 ;;
  esac
done
if [[ ${#drop[@]} -eq 0 ]]; then
  echo "没有要删的，名单没有改动"
  exit 0
fi

before=$(grep -c . "${FILE}" || true)
bak="${FILE}.bak-$(date -u +%Y%m%d-%H%M%S)"
tmp="${FILE}.new.$$"
trap 'rm -f "${tmp}"' EXIT
pats=()
for sym in "${drop[@]}"; do pats+=(-e "${sym}"); done
cp -p "${FILE}" "${tmp}"                                  # 保留原文件的权限
grep -vxF "${pats[@]}" "${FILE}" > "${tmp}" || true       # 一行不剩时 grep 返回 1，下面会拦住
after=$(grep -c . "${tmp}" || true)
if [[ ${after} -lt 1 || $((before - after)) -ne ${#drop[@]} ]]; then
  echo "删除后的行数不对（${before} → ${after}，要删 ${#drop[@]} 个），名单没有改动" >&2
  exit 4
fi
cp -p "${FILE}" "${bak}"
mv "${tmp}" "${FILE}"                                     # 原子替换：读的一方看到旧文件或新文件，不会看到一半
echo "已从 ${FILE} 删除: ${drop[*]}（${before} → ${after} 个）；备份在 ${bak}"
