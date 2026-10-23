#!/bin/sh
# The gpu-tunnel container: forward gpu-tunnel:8100 to the rented GPU's own
# 127.0.0.1:8100 (gpu/server.py), over SSH, reconnecting for ever.
# gpu/rent.py writes the address and a copy of the key to .gpu/, mounted at /gpu.
set -u
while true; do
  if [ ! -f /gpu/instance.json ] || [ ! -f /gpu/ssh_key ]; then
    echo "no GPU instance on record yet (gpu/rent.py up); checking again in 30 s"
    sleep 30
    continue
  fi
  host=$(jq -r .host /gpu/instance.json)
  port=$(jq -r .port /gpu/instance.json)
  # A key mounted from Windows has open permissions, which ssh refuses
  install -m 600 /gpu/ssh_key /tmp/key
  echo "tunnel to $host:$port"
  ssh -N -i /tmp/key -p "$port" \
      -o StrictHostKeyChecking=accept-new -o UserKnownHostsFile=/tmp/known_hosts \
      -o ServerAliveInterval=15 -o ServerAliveCountMax=3 -o ExitOnForwardFailure=yes \
      -o LogLevel=ERROR \
      -L 0.0.0.0:8100:127.0.0.1:8100 "root@$host"
  echo "tunnel closed; reconnecting in 5 s"
  sleep 5
done
