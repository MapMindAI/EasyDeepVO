#!/usr/bin/env bash
set -euo pipefail
[[ $EUID == 0 ]]
source "$(dirname -- "$0")/environment.sh"

python3 - <<'PY'
import configparser
from pathlib import Path

path = Path('/etc/gdm3/custom.conf')
configuration = configparser.ConfigParser()
configuration.optionxform = str
configuration.read(path)
configuration['daemon']['AutomaticLoginEnable'] = 'true'
configuration['daemon']['AutomaticLogin'] = 'dm'
with path.open('w') as destination:
    configuration.write(destination)
PY
cat > /etc/systemd/system/day-to-night.service <<UNIT
[Unit]
Description=FLUX 3 BF16 image editing and day-to-night API
Wants=network-online.target
After=network-online.target
RequiresMountsFor=$FLUX_MODEL_DIRECTORY $FLUX_UPSAMPLER_DIRECTORY
StartLimitIntervalSec=1800
StartLimitBurst=3

[Service]
Type=simple
User=dm
Group=dm
WorkingDirectory=$deployment_directory
ExecStart=/bin/bash $day_to_night_directory/run_server.sh
Restart=on-failure
RestartSec=15
TimeoutStopSec=30
KillMode=control-group
UMask=0077
NoNewPrivileges=true
PrivateTmp=true

[Install]
WantedBy=multi-user.target
UNIT
systemctl daemon-reload
systemctl enable day-to-night.service
