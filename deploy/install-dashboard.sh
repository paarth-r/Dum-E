#!/bin/sh
# Installs the camera dashboard as a service on the arm's computer (run with sudo).
# After this: http://sauron.local/camA
set -e
cd "$(dirname "$0")"
cp dume-dashboard.service dume-mdns-alias.service /etc/systemd/system/
systemctl daemon-reload
systemctl enable --now dume-mdns-alias.service dume-dashboard.service
systemctl --no-pager --lines=0 status dume-mdns-alias.service dume-dashboard.service | grep -E "Loaded|Active"
