"""Minimal RunPod controller (GraphQL). Key read from F:/new paper/.env, never printed.

usage: python runpod_ctl.py create | status <pod> | terminate <pod> | balance
"""
import json, os, sys
from pathlib import Path
import requests
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[2] / ".env")
KEY = os.environ["RUNPOD_API_KEY"]
URL = "https://api.runpod.io/graphql"
IMAGE = "runpod/pytorch:2.2.0-cu1290-torch2130-ubuntu2404"
PUB = Path(__file__).resolve().parents[2] / ".ssh" / "runpod_ed25519.pub"


def gql(q, v=None):
    r = requests.post(URL, headers={"Authorization": f"Bearer {KEY}"}, json={"query": q, "variables": v or {}}, timeout=90)
    d = r.json()
    if d.get("errors"):
        raise SystemExit(f"GraphQL error: {[e.get('message') for e in d['errors']]}")
    return d["data"]


def gpu_id(name="RTX 4090"):
    for g in gql("query { gpuTypes { id displayName } }")["gpuTypes"]:
        if g["displayName"] == name:
            return g["id"]
    raise SystemExit(f"GPU type {name} not found")


def create():
    q = """mutation($in: PodFindAndDeployOnDemandInput) { podFindAndDeployOnDemand(input: $in) {
             id costPerHr desiredStatus machine { gpuDisplayName } } }"""
    v = {"in": {"cloudType": "ALL", "gpuCount": 1, "gpuTypeId": gpu_id(), "name": "lingmon",
                "imageName": IMAGE, "containerDiskInGb": 90, "volumeInGb": 0, "minVcpuCount": 8,
                "minMemoryInGb": 30, "ports": "22/tcp", "supportPublicIp": True,
                "allowedCudaVersions": ["12.9", "13.0", "13.1"],
                "env": [{"key": "PUBLIC_KEY", "value": PUB.read_text().strip()}]}}
    print(json.dumps(gql(q, v)["podFindAndDeployOnDemand"]))


def status(pod):
    q = """query($in: PodFilter!) { pod(input: $in) { id desiredStatus costPerHr
             runtime { uptimeInSeconds ports { ip isIpPublic privatePort publicPort type } } } }"""
    print(json.dumps(gql(q, {"in": {"podId": pod}})["pod"]))


def terminate(pod):
    gql("mutation($in: PodTerminateInput!) { podTerminate(input: $in) }", {"in": {"podId": pod}})
    print("terminated", pod)


def balance():
    me = gql("query { myself { clientBalance currentSpendPerHr pods { id name desiredStatus } } }")["myself"]
    print(json.dumps(me))


if __name__ == "__main__":
    c = sys.argv[1]
    {"create": create, "balance": balance}.get(c, lambda: None)() if c in ("create", "balance") else \
        {"status": status, "terminate": terminate}[c](sys.argv[2])
