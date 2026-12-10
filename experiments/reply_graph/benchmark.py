"""Paired CPU benchmark for the topology of a small fixed-reply classifier."""
import argparse
import hashlib
import json
import os
import re
import tempfile
import zlib
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

SITES, CHANNELS, AXES, FEATURES = 16, 4, 4, 512
ROUNDS, COUPLING, RATE = 2, 1 / 3.25, 0.003
DATA = Path(__file__).with_name("replies.json")


def lattice():
    return np.array([[i ^ (1 << axis) for i in range(SITES)] for axis in range(AXES)])


def validate_graph(graph):
    nodes = np.arange(SITES)
    assert graph.shape == (AXES, SITES)
    assert np.all(graph != nodes)
    assert all(np.array_equal(axis[axis], nodes) for axis in graph)
    assert all(len(set(row)) == AXES for row in graph.T)
    reached = {0}
    for _ in range(SITES):
        reached.update(graph[:, list(reached)].ravel().tolist())
    assert len(reached) == SITES


def rewired(seed):
    """Switch endpoints within a port's matching. Preserve one link per port."""
    rng = np.random.default_rng(seed)
    for _ in range(100):
        graph = lattice()
        for _ in range(800):
            port = rng.integers(AXES)
            a, c = rng.choice(SITES, 2, replace=False)
            b, d = graph[port, [a, c]]
            if c == b or d in graph[:, a] or b in graph[:, c]:
                continue
            graph[port, [a, d, c, b]] = [d, a, b, c]
        # A triangle rules out a relabeled hypercube. This explicitly conditions
        # the control ensemble on a property typical of random 4-regular graphs.
        triangles = any(set(graph[:, a]) & set(graph[:, b])
                        for a in range(SITES) for b in graph[:, a])
        if triangles:
            try:
                validate_graph(graph)
            except AssertionError:
                continue
            return graph
    raise RuntimeError("Could not draw a connected non-hypercube control")


def tokens(text):
    return re.findall(r"[a-z0-9']+", text.lower())


def features(words):
    vec = np.zeros(FEATURES, dtype=np.float32)
    for word in words:
        padded = "^" + word + "$"
        terms = ["w/" + word] + ["g/" + padded[i:i+3] for i in range(len(padded)-2)]
        for term in terms:
            h = zlib.crc32(term.encode())
            vec[h % FEATURES] += 1 if h & (1 << 31) else -1
    return vec / max(np.linalg.norm(vec), 1)


def load_data(path):
    rows = json.loads(path.read_bytes())
    if len(rows) != 10 or len({r["reply"] for r in rows}) != 10:
        raise ValueError("Expected ten distinct reply classes")
    seen, splits = set(), {}
    for split in ("train", "test"):
        xs, ys = [], []
        for target, row in enumerate(rows):
            if not isinstance(row[split], list) or not row[split]:
                raise ValueError(f"Missing {split} examples for {row['reply']}")
            for phrase in row[split]:
                words = tuple(tokens(phrase))
                if not words or words in seen:
                    raise ValueError(f"Empty or repeated normalized phrase: {phrase!r}")
                seen.add(words)
                xs.append(features(words))
                ys.append(target)
        splits[split] = np.stack(xs), np.array(ys)
    return rows, splits


def initialize(seed):
    rng = np.random.default_rng(seed)

    def sample(shape, scale):
        return rng.normal(0, scale, shape).astype(np.float32)

    return dict(encoder=sample((FEATURES, 64), .12), bias=np.zeros(64, np.float32),
                links=sample((AXES, SITES, CHANNELS, CHANNELS), .3),
                head=sample((64, 10), .125), offset=np.zeros(10, np.float32))


def forward(x, p, graph):
    # Site-major layout lets NumPy batch the learned 4-by-4 link maps.
    h = np.tanh(x @ p["encoder"] + p["bias"]).reshape(-1, SITES, CHANNELS).transpose(1, 0, 2)
    states = [h]
    for _ in range(ROUNDS):
        pre = h.copy()
        for port, neighbor in enumerate(graph):
            pre += COUPLING * (h[neighbor] @ p["links"][port])
        h = np.tanh(pre)
        states.append(h)
    flat = h.transpose(1, 0, 2).reshape(len(x), -1)
    logits = flat @ p["head"] + p["offset"]
    logits -= logits.max(axis=1, keepdims=True)
    probs = np.exp(logits)
    return probs / probs.sum(axis=1, keepdims=True), flat, states


def gradients(x, y, p, graph):
    probs, flat, states = forward(x, p, graph)
    probs[np.arange(len(y)), y] -= 1
    delta = probs / len(y)
    g = dict(head=flat.T @ delta, offset=delta.sum(axis=0), links=np.zeros_like(p["links"]))
    dh = (delta @ p["head"].T).reshape(-1, SITES, CHANNELS).transpose(1, 0, 2)
    for layer in reversed(range(ROUNDS)):
        dz = dh * (1 - states[layer + 1] ** 2)
        dh = dz.copy()
        for port, neighbor in enumerate(graph):
            inputs = states[layer][neighbor]
            g["links"][port] += COUPLING * (inputs.swapaxes(1, 2) @ dz)
            # Each port is a permutation, so indexed accumulation has no repeats.
            dh[neighbor] += COUPLING * (dz @ p["links"][port].swapaxes(1, 2))
    de = (dh * (1 - states[0] ** 2)).transpose(1, 0, 2).reshape(len(x), -1)
    g.update(encoder=x.T @ de, bias=de.sum(axis=0))
    return g


def score(x, y, p, graph):
    probs = forward(x, p, graph)[0]
    pred = probs.argmax(axis=1)
    return dict(accuracy=float(np.mean(pred == y)),
                nll=float(-np.log(np.maximum(probs[np.arange(len(y)), y], 1e-30)).mean()),
                predictions=pred.tolist())


def train(initial, batches, graph, splits):
    p = {k: v.copy() for k, v in initial.items()}
    m = {k: np.zeros_like(v) for k, v in p.items()}
    v = {k: np.zeros_like(value) for k, value in p.items()}
    x, y = splits["train"]
    for t, indices in enumerate(batches, 1):
        grad = gradients(x[indices], y[indices], p, graph)
        for k in p:
            m[k] = .9 * m[k] + .1 * grad[k]
            v[k] = .999 * v[k] + .001 * grad[k] ** 2
            p[k] -= RATE * (m[k] / (1 - .9**t)) / (np.sqrt(v[k] / (1 - .999**t)) + 1e-8)
    return {split: score(*data, p, graph) for split, data in splits.items()}


def fingerprint(arrays):
    dig = hashlib.sha256()
    for array in arrays:
        dig.update(np.ascontiguousarray(array).tobytes())
    return dig.hexdigest()


def run(args):
    rows, splits = load_data(args.data)
    base = lattice()
    validate_graph(base)
    controls = [rewired(args.graph_seed+i) for i in range(args.graphs)]
    if len({g.tobytes() for g in controls}) != len(controls):
        raise ValueError("Repeated control graph; choose another graph seed")
    runs, deltas = [], []
    for i in range(args.seeds):
        seed = args.seed + i
        initial = initialize(seed)
        count = sum(v.size for v in initial.values())
        assert count == 34506
        batches = np.random.default_rng([seed, 1]).integers(
            len(splits["train"][1]), size=(args.steps, args.batch_size))
        baseline = train(initial, batches, base, splits)
        random_runs = [train(initial, batches, g, splits) for g in controls]
        acc = baseline["test"]["accuracy"]
        others = [r["test"]["accuracy"] for r in random_runs]
        delta = acc - float(np.mean(others))
        deltas.append(delta)
        runs.append(dict(seed=seed, init_sha256=fingerprint(initial.values()),
                         minibatches_sha256=fingerprint([batches]), lattice=baseline,
                         controls=random_runs, accuracy_delta_pp=round(100*delta, 6)))
        print(f"seed {seed}: lattice {acc:.1%} | controls "
              + ", ".join(f"{v:.1%}" for v in others) + f" | delta {100*delta:+.2f} pp", flush=True)
    differences = np.round(deltas, 10)
    summary = dict(mean_lattice_accuracy=float(np.mean([r["lattice"]["test"]["accuracy"] for r in runs])),
                   mean_control_accuracy=float(np.mean([c["test"]["accuracy"] for r in runs for c in r["controls"]])),
                   mean_paired_delta_pp=float(100 * differences.mean()),
                   seed_wins=int((differences > 0).sum()), ties=int((differences == 0).sum()),
                   seed_losses=int((differences < 0).sum()))
    print(f"Mean paired difference {summary['mean_paired_delta_pp']:+.2f} percentage points; "
          f"{summary['seed_wins']} wins / {summary['ties']} ties / {summary['seed_losses']} losses.")
    return dict(protocol="reply-graph-v1", parameters=count, data_sha256=hashlib.sha256(args.data.read_bytes()).hexdigest(),
                dataset=rows, numpy=np.__version__, rounds=ROUNDS, coupling=COUPLING, learning_rate=RATE,
                steps=args.steps, batch_size=args.batch_size, lattice_ports=base.tolist(),
                controls=[dict(seed=args.graph_seed+i, ports=g.tolist()) for i,g in enumerate(controls)],
                runs=runs, summary=summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, help="new JSON report (defaults to a timestamped file in the current directory)")
    for name, default in [("steps",200),("batch-size",32),("seeds",5),("graphs",3),("seed",41),("graph-seed",2026)]:
        parser.add_argument("--"+name, type=int, default=default)
    args = parser.parse_args()
    if min(args.steps, args.batch_size, args.seeds, args.graphs) < 1 or min(args.seed, args.graph_seed) < 0:
        parser.error("counts must be positive and seeds nonnegative")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    dest = args.output or Path(f"reply-graph-{stamp}.json")
    if dest.exists():
        parser.error(f"report already exists: {dest}")
    report = run(args)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False, mode="w") as tmp:
        try:
            json.dump(report, tmp, indent=2, allow_nan=False)
            tmp.flush()
            os.link(tmp.name, dest)
        finally:
            os.unlink(tmp.name)
    print(f"Report: {dest.resolve()}")


if __name__ == "__main__":
    main()
