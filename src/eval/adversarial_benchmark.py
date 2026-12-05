"""Build labeled, precomputed adversarial benchmark pairs with documented provenance.

Threat model (recorded in the manifest):
  * Target: the deployed CNN checkpoint, with the deployed preprocessing.
  * Perturbation: L-inf, integer budget eps/255 in 8-bit pixel space at the original
    resolution, identical across RGB channels (MRI slices are grayscale), saved as
    lossless PNG so the stored pair is exactly the evaluated pair.
  * Attacker knowledge: FGSM and PGD are white-box (gradients of the CNN through a
    differentiable bilinear resize); Square Attack is black-box (scores only).
    All attacks are non-adaptive: they do not know about the upload gate.

Duplicates are grouped (exact SHA-256 plus 64-bit dHash within a Hamming radius)
before the calibration / held-out split so near-identical slices never straddle it.
Fixtures are built only from held-out groups.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from src.eval.upload_guard import validate_input
from src.inference import CLASSES, DEFAULT_CHECKPOINT, Classifier, decode_upload

ROOT = Path(__file__).resolve().parents[2]
SUFFIXES = {".jpg", ".jpeg", ".png"}
FAMILIES = {"FGSM": "single-step white-box", "PGD": "iterative white-box", "Square": "black-box score-based"}


def rel(path):
    try:
        return Path(path).resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return Path(path).as_posix()


def dhash(image):
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if image.ndim == 3 else image
    small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA).astype(np.int16)
    bits = (small[:, 1:] > small[:, :-1]).ravel()
    return int(np.packbits(bits).view(">u8")[0])


def popcount(values):
    values = values.copy()
    count = np.zeros(values.shape, np.uint8)
    for _ in range(64):
        count += (values & np.uint64(1)).astype(np.uint8)
        values >>= np.uint64(1)
    return count


def labeled_images(root):
    for label in CLASSES:
        for path in sorted((Path(root) / label).glob("*")):
            if path.suffix.lower() in SUFFIXES:
                yield label, path


def fingerprints(items):
    shas, hashes = [], []
    for _, path in items:
        data = path.read_bytes()
        shas.append(hashlib.sha256(data).hexdigest())
        hashes.append(dhash(decode_upload(data)))
    return shas, np.array(hashes, dtype=np.uint64)


def group_duplicates(shas, hashes, radius):
    parent = list(range(len(shas)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(shas)):
        near = np.nonzero(popcount(hashes[i + 1:] ^ hashes[i]) <= radius)[0] + i + 1
        same = [j for j in range(i + 1, len(shas)) if shas[j] == shas[i]]
        for j in {*near.tolist(), *same}:
            parent[find(j)] = find(i)
    groups = {}
    for i in range(len(shas)):
        groups.setdefault(find(i), []).append(i)
    return list(groups.values())


def split_groups(items, groups, calibration_fraction, seed):
    rng = np.random.default_rng(seed)
    out = []
    by_label = {}
    for gid, members in enumerate(groups):
        labels = sorted({items[i][0] for i in members})
        by_label.setdefault(labels[0] if len(labels) == 1 else "mixed", []).append((gid, members, labels))
    for label, entries in sorted(by_label.items()):
        order = rng.permutation(len(entries))
        n_cal = int(round(calibration_fraction * len(entries)))
        for rank, k in enumerate(order):
            gid, members, labels = entries[k]
            out.append({"id": gid, "labels": labels, "split": "calibration" if rank < n_cal else "held_out",
                        "members": [rel(items[i][1]) for i in members]})
    return sorted(out, key=lambda g: g["id"])


class Differentiable:
    """CNN with a differentiable copy of the deployed resize + normalization."""

    def __init__(self, classifier):
        self.model, self.device, self.size = classifier.model, classifier.device, classifier.image_size
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        self.mean = torch.tensor((0.485, 0.456, 0.406), device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor((0.229, 0.224, 0.225), device=self.device).view(1, 3, 1, 1)

    def logits(self, pixels):  # pixels: (B, 3, H, W) float in [0, 255]
        x = F.interpolate(pixels / 255, size=(self.size, self.size), mode="bilinear", align_corners=False)
        return self.model((x - self.mean) / self.std)


def to_tensor(image, device):
    return torch.from_numpy(image).permute(2, 0, 1)[None].float().to(device)


def to_image(pixels):
    return pixels[0].permute(1, 2, 0).round().clamp(0, 255).byte().cpu().numpy()


def fgsm(net, x, y, eps):
    delta = torch.zeros_like(x[:, :1], requires_grad=True)
    loss = F.cross_entropy(net.logits((x + delta).clamp(0, 255)), y)
    grad, = torch.autograd.grad(loss, delta)
    return (x + eps * grad.sign()).clamp(0, 255), {"steps": 1}


def pgd(net, x, y, eps, steps, generator):
    step = max(eps / 4, 0.5)
    delta = (torch.rand(x[:, :1].shape, generator=generator, device="cpu").to(x.device) * 2 - 1) * eps
    for _ in range(steps):
        delta.requires_grad_(True)
        loss = F.cross_entropy(net.logits((x + delta).clamp(0, 255)), y)
        grad, = torch.autograd.grad(loss, delta)
        delta = (delta.detach() + step * grad.sign()).clamp(-eps, eps)
    return (x + delta).clamp(0, 255), {"steps": steps, "step_size": step, "random_start": True}


def square_schedule(i, n_queries, p_init):
    # Piecewise schedule of Andriushchenko et al. (2020), rescaled to the query budget.
    it = int(i / n_queries * 10000)
    for bound, factor in ((10, 1), (50, 2), (200, 4), (500, 8), (1000, 16), (2000, 32), (4000, 64),
                          (6000, 128), (8000, 256)):
        if it <= bound:
            return p_init / factor
    return p_init / 512


@torch.no_grad()
def square(net, x, y, eps, n_queries, rng, p_init=0.05):
    h, w = x.shape[-2:]

    def margin(candidate):
        logits = net.logits(candidate)[0]
        other = logits.clone()
        other[y] = -float("inf")
        return float(logits[y] - other.max())

    delta = torch.from_numpy(rng.choice([-eps, eps], size=(1, 1, 1, w)).astype(np.float32)).to(x.device)
    delta = delta.expand(1, 1, h, w).clone()
    best = margin((x + delta).clamp(0, 255))
    used = 1
    while used < n_queries and best >= 0:
        p = square_schedule(used, n_queries, p_init)
        s = max(1, min(int(round(np.sqrt(p * h * w))), h - 1, w - 1))
        r, c = rng.integers(0, h - s), rng.integers(0, w - s)
        trial = delta.clone()
        trial[..., r:r + s, c:c + s] = float(rng.choice([-eps, eps]))
        score = margin((x + trial).clamp(0, 255))
        used += 1
        if score < best:
            best, delta = score, trial
    return (x + delta).clamp(0, 255), {"queries_used": used, "query_budget": n_queries, "p_init": p_init,
                                       "loss": "margin"}


def parse_attacks(spec):
    attacks = []
    for item in spec:
        name, budgets = item.split(":")
        attacks += [(name, int(b)) for b in budgets.split(",")]
    return attacks


def build(args):
    started = time.time()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    generator = torch.Generator().manual_seed(args.seed)
    items = list(labeled_images(args.source))
    shas, hashes = fingerprints(items)
    groups = group_duplicates(shas, hashes, args.hamming_radius)
    splits = split_groups(items, groups, args.calibration_fraction, args.seed)
    overlap = None
    if args.training and Path(args.training).is_dir():
        train = list(labeled_images(args.training))
        _, train_hashes = fingerprints(train)
        index = {rel(p): i for i, (_, p) in enumerate(items)}
        for group in splits:
            near = [int((popcount(train_hashes ^ hashes[index[m]]) <= args.hamming_radius).sum())
                    for m in group["members"]]
            group["training_near_duplicates"] = int(sum(near))
        overlap = {split: sum(1 for g in splits if g["split"] == split and g["training_near_duplicates"])
                   for split in ("calibration", "held_out")}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    split_doc = {"source": rel(args.source), "seed": args.seed, "hamming_radius": args.hamming_radius,
                 "calibration_fraction": args.calibration_fraction, "images": len(items), "groups": len(splits),
                 "duplicate_groups": sum(1 for g in splits if len(g["members"]) > 1),
                 "groups_with_training_near_duplicates": overlap, "splits": splits}
    (out / "splits.json").write_text(json.dumps(split_doc, indent=1), encoding="utf8")
    print(f"{len(items)} images -> {len(splits)} groups ({split_doc['duplicate_groups']} with duplicates)")

    classifier = Classifier(args.checkpoint)
    net = Differentiable(classifier)
    checkpoint = {"path": rel(args.checkpoint), "sha256": hashlib.sha256(Path(args.checkpoint).read_bytes()).hexdigest()}
    # One input-valid representative per held-out group, stratified by class.
    chosen = {label: [] for label in CLASSES}
    held = [g for g in splits if g["split"] == args.fixture_split and len(g["labels"]) == 1]
    for k in rng.permutation(len(held)):
        group = held[k]
        label = group["labels"][0]
        if len(chosen[label]) >= args.per_class:
            continue
        path = ROOT / group["members"][0]
        image, _ = validate_input(path.read_bytes())
        if image is not None:
            chosen[label].append((path, image))
    fixtures = []

    def save(image, kind, folder, label, path, extra):
        target = out / folder / label / (path.stem + ".png")
        target.parent.mkdir(parents=True, exist_ok=True)
        ok, encoded = cv2.imencode(".png", cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
        target.write_bytes(encoded.tobytes())
        fixtures.append({"path": rel(target), "sha256": hashlib.sha256(encoded.tobytes()).hexdigest(),
                         "kind": kind, "label": label, "source": rel(path),
                         "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(), **extra})

    attacks = parse_attacks(args.attacks)
    for label in CLASSES:
        for n, (path, image) in enumerate(chosen[label]):
            save(image, "clean", "clean", label, path, {"attack": None, "epsilon": 0})
            x = to_tensor(image, classifier.device)
            y = torch.tensor([CLASSES.index(label)], device=classifier.device)
            for name, eps in attacks:
                if name == "Square" and n >= args.square_per_class:
                    continue
                if name == "FGSM":
                    adv, params = fgsm(net, x, y, eps)
                elif name == "PGD":
                    adv, params = pgd(net, x, y, eps, args.pgd_steps, generator)
                elif name == "Square":
                    adv, params = square(net, x, y, eps, args.square_queries, rng)
                else:
                    raise ValueError(f"Unknown attack {name}")
                adv_image = to_image(adv)
                linf = int(np.abs(adv_image.astype(np.int16) - image).max())
                if linf > eps:
                    raise AssertionError(f"Budget exceeded for {path}: {linf} > {eps}")
                save(adv_image, "adversarial", f"{name.lower()}_linf{eps}", label, path, {
                    "attack": name, "family": FAMILIES[name], "norm": "Linf", "epsilon": eps,
                    "epsilon_units": "8-bit intensity levels (eps/255)", "measured_linf": linf,
                    "target_checkpoint": checkpoint["path"], "params": params})
        print(f"{label}: {len(chosen[label])} sources done ({time.time() - started:.0f}s)")
    manifest = {
        "benchmark": "nickparvar_adversarial", "fixture_split": args.fixture_split, "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "generator": "python -m src.eval.adversarial_benchmark", "arguments": {k: str(v) for k, v in vars(args).items()},
        "target_checkpoint": checkpoint, "splits": rel(out / "splits.json"),
        "threat_model": {
            "norm": "Linf", "space": "8-bit pixels at original resolution, same perturbation on all RGB channels",
            "budgets": sorted({eps for _, eps in attacks}), "goal": "untargeted misclassification",
            "knowledge": {"FGSM": "white-box", "PGD": "white-box", "Square": "black-box (scores)"},
            "adaptive_to_gate": False,
            "differentiable_preprocessing": "torch bilinear resize (align_corners=False) + ImageNet normalization"},
        "fixtures": fixtures,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf8")
    print(f"Wrote {len(fixtures)} fixtures to {out} in {time.time() - started:.0f}s")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, default=ROOT / "data/raw/nickparvar/Testing")
    parser.add_argument("--training", type=Path, default=ROOT / "data/raw/nickparvar/Training")
    parser.add_argument("--out", type=Path, default=ROOT / "data/benchmarks/nickparvar_adversarial")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--attacks", nargs="+", default=["FGSM:2,4,8", "PGD:2,4,8", "Square:8"])
    parser.add_argument("--per-class", type=int, default=50)
    parser.add_argument("--square-per-class", type=int, default=25)
    parser.add_argument("--square-queries", type=int, default=1000)
    parser.add_argument("--pgd-steps", type=int, default=10)
    parser.add_argument("--hamming-radius", type=int, default=4)
    parser.add_argument("--calibration-fraction", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fixture-split", choices=["held_out", "calibration"], default="held_out",
                        help="Split the attack sources come from (calibration = detector development set).")
    build(parser.parse_args(argv))


if __name__ == "__main__":
    main()
