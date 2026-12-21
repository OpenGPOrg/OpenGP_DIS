# OpenGP Cloud Server Deployment Guide

This guide documents the three cloud control-plane / relay servers used for WAN testing across friends' machines, their public IP addresses, current status, and exact deployment commands.

---

## 1. Server Inventory & Live Status

| Service | Public IP | Port / Proto | Status | Action Needed |
|---|---|---|---|---|
| **OpenGP Coordinator** (`coordinator/coordinator.py`) | `129.159.229.155` | `8765` / TCP (WebSocket) | Running | **Redeploy updated `coordinator.py`** (disables 40s WS keepalive timeout during long prefill) |
| **VSI_P2P Signaling Server** | `140.245.231.0` | `8766` / TCP (WebSocket) | Running | Already live (no changes needed) |
| **libp2p Circuit Relay v2** (`opengp_libp2p_relay`) | `140.245.231.0` | `4001` / TCP + UDP | **Not deployed** | **Deploy & run** for WAN `libp2p` hole punching + relay fallback |

---

## 2. Redeploy OpenGP Coordinator (`129.159.229.155:8765`)

The updated `coordinator/coordinator.py` on `feat/libp2p` sets `ping_interval=None, ping_timeout=None` and `--stale-timeout 600.0` so long prefills do not drop WebSocket connections.

### 2.1 Copy updated `coordinator.py` from your local repo
```bash
scp -i <your-oracle-key.pem> coordinator/coordinator.py ubuntu@129.159.229.155:~/opengp-coordinator/coordinator.py
```

### 2.2 Open firewall & restart on `129.159.229.155`
Ensure Oracle Cloud Security List allows **TCP ingress port `8765`** from `0.0.0.0/0`, then SSH into `129.159.229.155`:
```bash
sudo iptables -I INPUT 6 -m state --state NEW -p tcp --dport 8765 -j ACCEPT
sudo netfilter-persistent save 2>/dev/null || true

pkill -f coordinator.py || true
cd ~/opengp-coordinator
source .venv/bin/activate
nohup python3 -u coordinator.py --host 0.0.0.0 --port 8765 > coordinator.log 2>&1 < /dev/null &
sleep 1 && tail -n 10 coordinator.log
```
Expected log line:
```text
[Coordinator] INFO: Listening on ws://0.0.0.0:8765 (stale_timeout=600.0s)
```

---

## 3. Deploy `opengp_libp2p_relay` (`140.245.231.0:4001`)

`opengp_libp2p_relay` is a lightweight Go binary providing Circuit Relay v2 + AutoNAT so peers behind NAT/firewalls can exchange addresses and perform DCUtR UDP hole punching (or fall back to relayed QUIC/TCP if symmetric NAT blocks punching).

### 3.1 Build the binary locally for your Oracle VM architecture
Check `uname -m` on `140.245.231.0` first:

- **If `x86_64` (`amd64`):**
  Already built at `build/opengp_libp2p_relay` when CMake runs, or build directly:
  ```bash
  cd vendor/libp2p_bridge
  CGO_ENABLED=0 GOOS=linux GOARCH=amd64 go build -o ../../build/opengp_libp2p_relay ./cmd/relay
  ```
- **If `aarch64` (`arm64`, Oracle Ampere A1):**
  ```bash
  cd vendor/libp2p_bridge
  CGO_ENABLED=0 GOOS=linux GOARCH=arm64 go build -o ../../build/opengp_libp2p_relay_arm64 ./cmd/relay
  ```

### 3.2 Upload to `140.245.231.0`
```bash
scp -i <your-oracle-key.pem> build/opengp_libp2p_relay ubuntu@140.245.231.0:~/opengp_libp2p_relay
```
*(Use `opengp_libp2p_relay_arm64` if your VM is ARM64.)*

### 3.3 Open ports & start on `140.245.231.0`
In **Oracle Cloud Console → VCN → Security Lists**, add Ingress Rules for `0.0.0.0/0`:
- **TCP** destination port **`4001`**
- **UDP** destination port **`4001`**

Then on `140.245.231.0`:
```bash
chmod +x ~/opengp_libp2p_relay
sudo iptables -I INPUT 6 -p tcp --dport 4001 -j ACCEPT
sudo iptables -I INPUT 6 -p udp --dport 4001 -j ACCEPT
sudo netfilter-persistent save 2>/dev/null || true

nohup ~/opengp_libp2p_relay --port 4001 --public-ip 140.245.231.0 > ~/libp2p_relay.log 2>&1 < /dev/null &
sleep 1 && cat ~/libp2p_relay.log
```

### 3.4 Copy the printed Relay Multiaddr
The relay prints its Peer ID and ready-to-paste multiaddr, for example:
```text
/ip4/140.245.231.0/udp/4001/quic-v1/p2p/12D3KooW...
```
Share that string with your friends so they paste it into `communicator.libp2p.relay_addrs` in `config/executor_config.json`.

---

## 4. VSI_P2P Signaling Server (`140.245.231.0:8766`)

Currently running on `140.245.231.0:8766`. If you ever need to check or restart it:
```bash
ss -tulpn | grep 8766
```
Ensure Oracle Cloud Security List + `iptables` allow **TCP port `8766`** from `0.0.0.0/0`.

---

## 5. Quick Reachability Check (From Any Client)

```bash
python3 -c '
import socket
for name, h, p in [
    ("Coordinator", "129.159.229.155", 8765),
    ("VSI Signal",  "140.245.231.0",   8766),
    ("libp2p Relay","140.245.231.0",   4001),
]:
    try:
        socket.create_connection((h, p), timeout=3).close()
        print(name, "-> OK")
    except Exception as e:
        print(name, "-> FAIL:", e)
'
```
