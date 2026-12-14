#!/usr/bin/env python3
"""RunPod REST API v2 controller for pico-split-jepa.

Reads Bearer token from `RUNPOD_API_KEY` (or optional `RUNPOD_ENV_FILE`) without
ever logging or printing the key. Supports balance check, cheap GPU provisioning,
SSH wait, and instant termination.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
import time
import urllib.error
import urllib.request

PUBKEY_PATH = pathlib.Path.home() / ".ssh" / "id_rsa.pub"
DEFAULT_IMAGE = "runpod/pytorch:3.1.0-cu1290-torch291-ubuntu2404"

PRESETS = {
    "phase0": [
        ("NVIDIA GeForce RTX 5090", "COMMUNITY"),
        ("NVIDIA GeForce RTX 4090", "COMMUNITY"),
        ("NVIDIA GeForce RTX 5090", "SECURE"),
        ("NVIDIA GeForce RTX 4090", "SECURE"),
        ("NVIDIA RTX PRO 6000 Blackwell Server Edition", "COMMUNITY"),
    ],
    "5090": [
        ("NVIDIA GeForce RTX 5090", "COMMUNITY"),
        ("NVIDIA GeForce RTX 5090", "SECURE"),
    ],
    "blackwell": [
        ("NVIDIA RTX PRO 6000 Blackwell Server Edition", "COMMUNITY"),
        ("NVIDIA A100 80GB PCIe", "COMMUNITY"),
        ("NVIDIA H100 PCIe", "COMMUNITY"),
        ("NVIDIA RTX PRO 6000 Blackwell Server Edition", "SECURE"),
    ],
}


def _get_key() -> str:
    key = os.environ.get("RUNPOD_API_KEY", "").strip()
    if key:
        return key
    env_file = os.environ.get("RUNPOD_ENV_FILE", "").strip()
    if env_file:
        lines = [
            ln.strip()
            for ln in pathlib.Path(env_file).read_text().splitlines()
            if ln.strip() and not ln.strip().startswith("#")
        ]
        for ln in lines:
            if ln.startswith("RUNPOD_API_KEY="):
                val = ln.split("=", 1)[1].strip().strip('"').strip("'")
                if val:
                    return val
        if lines:
            raw = lines[0]
            if "=" in raw:
                raw = raw.split("=", 1)[1].strip().strip('"').strip("'")
            if raw:
                return raw
    raise RuntimeError("Set RUNPOD_API_KEY in your environment")


def api(method: str, path: str, payload: dict | None = None):
    url = f"https://api.runpod.io/v2{path}"
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(
        url,
        data=data,
        method=method,
        headers={
            "Authorization": f"Bearer {_get_key()}",
            "Content-Type": "application/json",
            "User-Agent": "curl/8.7.1",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            body = resp.read().decode()
            return resp.status, (json.loads(body) if body else {})
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()


def cmd_balance():
    _, bal = api("GET", "/billing/balance")
    _, pods = api("GET", "/pods")
    print("Balance:", json.dumps(bal))
    pod_list = pods if isinstance(pods, list) else pods.get("data", [])
    print(f"Active pods: {len(pod_list)}")
    for p in pod_list:
        print(" ", p.get("id"), p.get("name"), p.get("status"), p.get("gpu"), p.get("costPerHr"))


def cmd_create(name: str, preset: str, disk: int, volume_disk: int, wait_ssh: bool):
    pubkey = PUBKEY_PATH.read_text().strip()
    candidates = PRESETS.get(preset, [(preset, "COMMUNITY"), (preset, "SECURE")])
    pod = None
    for gpu_id, cloud in candidates:
        payload = {
            "name": name,
            "image": DEFAULT_IMAGE,
            "cloud": cloud,
            "gpu": {"id": gpu_id, "count": 1},
            "disk": disk,
            "ports": ["22/tcp"],
            "env": {"PUBLIC_KEY": pubkey},
        }
        if volume_disk > 0:
            payload["volumeInGb"] = volume_disk
        code, res = api("POST", "/pods", payload)
        print(f"Try {gpu_id} ({cloud}): HTTP {code}")
        if code in (200, 201):
            pod = res
            break
        print("  err:", str(res)[:240])
    if pod is None:
        sys.exit(1)

    pod_id = pod["id"]
    print(f"Created pod {pod_id} ({pod.get('gpu')}, cloud={pod.get('cloud')})")
    if not wait_ssh:
        print(json.dumps(pod, indent=2))
        return

    t0 = time.time()
    while time.time() - t0 < 240:
        _, info = api("GET", f"/pods/{pod_id}")
        ssh = (info.get("ssh") or {}).get("direct")
        host = (ssh or {}).get("host")
        port = (ssh or {}).get("port")
        if not (host and port):
            for p in (info.get("runtime") or {}).get("ports") or []:
                if p.get("private") == 22 and p.get("ip") and p.get("public"):
                    host, port = p["ip"], p["public"]
                    break
        if host and port:
            print(f"READY pod_id={pod_id} host={host} port={port}")
            print(f"SSH: ssh -o StrictHostKeyChecking=no -p {port} root@{host}")
            return
        print(f"  waiting ({int(time.time()-t0)}s) status={info.get('status')} ...")
        time.sleep(5)
    print("Timed out waiting for SSH!")
    sys.exit(2)


def cmd_terminate(pod_id: str):
    code, res = api("POST", f"/pods/{pod_id}/action", {"action": "terminate"})
    print(f"terminate {pod_id}: HTTP {code}", str(res)[:200])


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("balance")
    sp_c = sub.add_parser("create")
    sp_c.add_argument("--name", default="jepa-phase0")
    sp_c.add_argument("--preset", default="phase0")
    sp_c.add_argument("--disk", type=int, default=60)
    sp_c.add_argument("--volume-disk", type=int, default=0)
    sp_c.add_argument("--no-wait", action="store_true")
    sp_g = sub.add_parser("get")
    sp_g.add_argument("pod_id")
    sp_t = sub.add_parser("terminate")
    sp_t.add_argument("pod_id")

    args = ap.parse_args()
    if args.cmd == "balance":
        cmd_balance()
    elif args.cmd == "create":
        cmd_create(args.name, args.preset, args.disk, args.volume_disk, not args.no_wait)
    elif args.cmd == "get":
        _, info = api("GET", f"/pods/{args.pod_id}")
        print(json.dumps(info, indent=2))
    elif args.cmd == "terminate":
        cmd_terminate(args.pod_id)


if __name__ == "__main__":
    main()
