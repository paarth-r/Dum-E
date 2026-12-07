#!/usr/bin/python3
"""Answer to an extra .local name with this machine's IPv4 and IPv6 addresses.

Both records go into one Avahi entry group. Two separate `avahi-publish` processes (or two
lines in /etc/avahi/hosts) collide with each other on the same name, and publishing IPv4
alone makes a Mac wait 5 s for the missing IPv6 answer before every connection.
Runs on the host's own Python (python3-dbus), not in the dume container.
"""
import subprocess
import sys

import dbus
from dbus.mainloop.glib import DBusGMainLoop
from gi.repository import GLib

name = sys.argv[1] if len(sys.argv) > 1 else "sauron.local"


def addresses():
    route = subprocess.run(["ip", "-4", "route", "get", "1.1.1.1"], capture_output=True, text=True).stdout.split()
    dev, v4 = route[route.index("dev") + 1], route[route.index("src") + 1]
    out = [v4]
    lines = subprocess.run(["ip", "-6", "-o", "addr", "show", "dev", dev, "scope", "global"],
                           capture_output=True, text=True).stdout.splitlines()
    # Prefer the stable address over the rotating "temporary" privacy one.
    for line in sorted(lines, key=lambda s: "temporary" in s):
        out.append(line.split()[3].split("/")[0])
        break
    return out


DBusGMainLoop(set_as_default=True)
bus = dbus.SystemBus()
server = dbus.Interface(bus.get_object("org.freedesktop.Avahi", "/"), "org.freedesktop.Avahi.Server")
group = dbus.Interface(bus.get_object("org.freedesktop.Avahi", server.EntryGroupNew()),
                       "org.freedesktop.Avahi.EntryGroup")
NO_REVERSE = dbus.UInt32(16)  # AVAHI_PUBLISH_NO_REVERSE: the address already reverse-maps to the real name
for addr in addresses():
    group.AddAddress(dbus.Int32(-1), dbus.Int32(-1), NO_REVERSE, name, addr)
    print(f"{name} -> {addr}", flush=True)
group.Commit()
GLib.MainLoop().run()
