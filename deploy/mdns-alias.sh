#!/bin/sh
# Answer to an extra .local name with this machine's addresses (the interface with the default route).
name="$1"
v4="$(ip -4 route get 1.1.1.1 | sed -n 's/.* src \([0-9.]*\).*/\1/p')"
dev="$(ip -4 route get 1.1.1.1 | sed -n 's/.* dev \([^ ]*\).*/\1/p')"
v6="$(ip -6 addr show dev "$dev" scope global | sed -n 's/.*inet6 \([0-9a-f:]*\)\/.*/\1/p' | head -1)"
[ -n "$v6" ] && /usr/bin/avahi-publish -a -R "$name" "$v6" &
exec /usr/bin/avahi-publish -a -R "$name" "$v4"
