"""Assemble bots/neural_net_v3.py = tools/nn/bot_template.py + a weights JSON (written by tools/nn/train.py).

  python tools/nn/build_bot.py weights.json [-o bots/neural_net_v3.py] [--set NAME=VALUE ...]

The weights are embedded as base64 float16 (see bot_template._load_net): the game refuses bot scripts over 200 000
characters, which a decimal-literal 31 k-parameter net would exceed. The weights file is read and written on disk
only - never print or Read it into a conversation. `--set` overrides a module-level constant of the template, e.g.
--set BRAKE_CAP_MODE=1.
"""
import argparse
import base64
import json
import os
import re
import struct

HERE = os.path.dirname(os.path.abspath(__file__))
TEMPLATE = os.path.join(HERE, "bot_template.py")
MAX_CODE = 200000          # server.py MAX_CODE: characters in an uploaded bot script


def flat(w):
    out = []
    for k in ("1", "2", "3"):
        for row in w["w" + k]:
            out += row
        out += w["b" + k]
    return out


def build(weights_path, out_path, overrides=()):
    w = json.load(open(weights_path))
    src = open(TEMPLATE).read()
    n_in, h1, h2, n_out = len(w["w1"][0]), len(w["w1"]), len(w["w2"]), len(w["w3"])
    assert len(w["w2"][0]) == h1 and len(w["w3"][0]) == h2 + n_in
    vals = flat(w)
    raw = struct.pack("<%de" % len(vals), *vals)
    b64 = base64.b64encode(raw).decode()
    lines = ["    \"%s\"" % b64[i:i + 100] for i in range(0, len(b64), 100)]
    marker = "NET_SHAPE = None\nNET_B64 = None\n"
    assert marker in src
    note = "# %d-%d-%d-%d tanh MLP with input skip, %d parameters (float16)%s\n" % (
        n_in, h1, h2, n_out, len(vals), ("; " + w["meta"]["note"]) if w.get("meta", {}).get("note") else "")
    src = src.replace(marker, note + "NET_SHAPE = (%d, %d, %d, %d)\nNET_B64 = (\n%s)\n" % (n_in, h1, h2, n_out, "\n".join(lines)))
    for ov in overrides:
        name, val = ov.split("=", 1)
        src, n = re.subn(r"(?m)^%s = .*?(\s*#.*)?$" % re.escape(name), lambda m: "%s = %s%s" % (name, val, m.group(1) or ""), src, count=1)
        if not n:
            raise SystemExit("no constant %s in the template" % name)
    if len(src) > MAX_CODE:
        raise SystemExit("bot is %d characters, over the game's %d limit" % (len(src), MAX_CODE))
    open(out_path, "w").write(src)
    return n_in, len(src)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("weights")
    ap.add_argument("-o", "--out", default=os.path.join(HERE, "..", "..", "bots", "neural_net_v3.py"))
    ap.add_argument("--set", action="append", default=[])
    a = ap.parse_args()
    n, size = build(a.weights, a.out, a.set)
    print("wrote %s (%d inputs, %d characters of the 200000 allowed)" % (a.out, n, size))
