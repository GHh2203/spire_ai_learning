#!/usr/bin/env bash
# 一键安装大湾区大学集群 SSH 配置、固化已验证 ED25519 主机指纹并测试连通性
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "$HOME/.ssh"
chmod 700 "$HOME/.ssh"

touch "$HOME/.ssh/known_hosts"
chmod 600 "$HOME/.ssh/known_hosts"

# 1. 写入已核验的集群 1 / 集群 2 ED25519 主机指纹 (幂等去重)
while IFS= read -r line; do
    [ -z "$line" ] && continue
    host_tag="$(printf '%s' "$line" | awk '{print $1}')"
    if ! grep -qF "$host_tag" "$HOME/.ssh/known_hosts" 2>/dev/null; then
        printf '%s\n' "$line" >> "$HOME/.ssh/known_hosts"
        echo "[OK] 已写入可信主机指纹: $host_tag"
    fi
done < "$SCRIPT_DIR/known_hosts.gbu"

# 2. 追加 SSH Host 配置块 (幂等，保留原有配置并自动备份)
touch "$HOME/.ssh/config"
chmod 600 "$HOME/.ssh/config"
if ! grep -q "Host gbu-h100" "$HOME/.ssh/config" 2>/dev/null; then
    cp "$HOME/.ssh/config" "$HOME/.ssh/config.bak.$(date +%Y%m%d_%H%M%S)"
    printf '\n' >> "$HOME/.ssh/config"
    cat "$SCRIPT_DIR/ssh_config.gbu.template" >> "$HOME/.ssh/config"
    echo "[OK] 已将 spire5070 / gbu-cluster1 / gbu-h100 配置写入 ~/.ssh/config"
else
    echo "[INFO] ~/.ssh/config 中已存在 gbu-h100 配置块，跳过重复追加"
fi

# 3. 检查并修正两把集群私钥权限
missing_key=0
for k in gbu_cluster1.key gbu_cluster2.key; do
    kp="$HOME/.ssh/$k"
    if [ -f "$kp" ]; then
        chmod 600 "$kp"
        echo "[OK] 检测到私钥 $kp (权限已设为 600)"
    else
        echo "[WARN] 尚未找到私钥 $kp —— 请将对应集群下载的 id_rsa 放到该路径"
        missing_key=1
    fi
done

if [ "$missing_key" -eq 0 ]; then
    echo "=== 正在测试集群免密连通性 ==="
    ssh -o BatchMode=yes gbu-cluster1 hostname && echo "[OK] gbu-cluster1 (login01) 连通成功！" || echo "[FAIL] gbu-cluster1 登录失败，请检查密钥"
    ssh -o BatchMode=yes gbu-h100 hostname && echo "[OK] gbu-h100 (login02) 连通成功！" || echo "[FAIL] gbu-h100 登录失败，请检查密钥"
fi
