#!/usr/bin/env bash
set -euo pipefail

if [[ ${1:-} != --execute ]]; then
    echo 'Usage: sudo bash cleanup_jetson.sh --execute'
    echo 'Deletes old dm projects, datasets, media, caches and all Docker data on this Jetson.'
    exit 1
fi
[[ $EUID == 0 && $(uname -m) == aarch64 && -d /home/dm/.ssh ]]

systemctl disable --now dots-tts.service 2>/dev/null || true
rm -f /etc/systemd/system/dots-tts.service
systemctl daemon-reload
if command -v docker >/dev/null; then
    docker ps -aq | xargs -r docker rm -f
    docker system prune --all --force --volumes
    docker volume ls -q | xargs -r docker volume rm
fi
rm -rf -- /home/dm/Development /home/dm/gsplat_server_jobs /home/dm/.modelscope
for directory in Desktop Documents Downloads Music Pictures Public Templates Videos; do
    if [[ -d /home/dm/$directory ]]; then
        find "/home/dm/$directory" -mindepth 1 -maxdepth 1 -exec rm -rf -- {} +
    fi
done
find /home/dm/.cache -mindepth 1 -maxdepth 1 ! -name huggingface -exec rm -rf -- {} +
find /mnt/sdcard -mindepth 1 -maxdepth 1 ! -name lost+found ! -name day_to_night -exec rm -rf -- {} +
apt-get clean
journalctl --vacuum-size=100M
df -h / /mnt/sdcard
