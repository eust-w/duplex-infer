"""Keeps the GPUs evenly busy when each holds whole experts: experts in demand get copies, and
all of them move now and then to where they balance the load.

Every GPU has the same number of slots per layer. Which expert is in which slot follows from how many
tokens chose each expert lately, so that all GPUs, seeing the same choices, agree without a word.
"""
from __future__ import annotations

import heapq

import torch
import torch.distributed as dist

from .quant import Fp8, Int4Experts

CLASSES = 12  # tokens take turns, by their place in the batch, among up to 12 copies of an expert


def spread(experts: int, world: int, spare: int) -> list[list[int]]:
    """The first placement: [rank][slot] -> expert, with neighbours' experts in the spare slots."""
    own = [list(range(r, experts, world)) for r in range(world)]
    others = [[e for e in range(experts) if e % world != r] for r in range(world)]
    return [own[r] + [others[r][(r * spare + i) % len(others[r])] for i in range(spare)] for r in range(world)]


def place(load: list[float], before: list[list[int]]) -> list[list[int]]:
    """A better placement for this load per expert. Experts that stay on a GPU keep their slot."""
    world, slots = len(before), len(before[0])
    copies = [1] * len(load)
    busiest = [(-x, e) for e, x in enumerate(load)]
    heapq.heapify(busiest)
    for _ in range(world * slots - len(load)):
        while busiest and copies[busiest[0][1]] == min(world, CLASSES):
            heapq.heappop(busiest)
        if not busiest:
            break
        e = busiest[0][1]
        copies[e] += 1
        heapq.heapreplace(busiest, (-load[e] / copies[e], e))
    held, total = [set() for _ in range(world)], [0.0] * world
    # Single ones come last among equals; a copy that finds no other GPU with room is not made.
    for e in sorted(range(len(load)), key=lambda e: (-load[e] / copies[e], -copies[e])):
        for _ in range(copies[e]):
            free = [r for r in range(world) if len(held[r]) < slots and e not in held[r]]
            if free:
                r = min(free, key=lambda r: (total[r], e not in before[r]))
                held[r].add(e)
                total[r] += load[e] / copies[e]
    after = []
    for r in range(world):
        stay = [e if e in held[r] and e not in before[r][:i] else None for i, e in enumerate(before[r])]
        new = iter(sorted(held[r] - set(stay)))
        after.append([next(new, None) if e is None else e for e in stay])
    # Slots left over keep what they have, unused.
    return after


def table(placement: list[list[int]], rank: int, experts: int) -> torch.Tensor:
    """[token class, expert] -> slot on this GPU, or the number of slots if another one is to do it."""
    slots = len(placement[0])
    out = torch.full((CLASSES, experts), slots)
    where = [[] for _ in range(experts)]
    for r, held in enumerate(placement):
        for slot, e in enumerate(held):
            if e is not None:
                where[e].append((r, slot))
    for e, found in enumerate(where):
        for c in range(CLASSES):
            r, slot = found[(c + e) % len(found)]
            if r == rank:
                out[c, e] = slot
    return out


def imbalance(load: list[float], placement: list[list[int]]) -> float:
    """Work of the busiest GPU over the average."""
    copies = [0] * len(load)
    for held in placement:
        for e in held:
            if e is not None:
                copies[e] += 1
    work = [sum(load[e] / copies[e] for e in held if e is not None) for held in placement]
    return max(work) * len(work) / max(sum(work), 1e-9)


def _tensors(w) -> list[torch.Tensor]:
    if isinstance(w, Fp8):
        return [w.q, w.scale]
    return [w.q, w.scale, w.shift] if isinstance(w, Int4Experts) else [w]


def balance(w: dict, placement: list[list[int]], rank: int, group=None) -> list[list[int]]:
    """Rearranges the experts of one layer, in place. All ranks have to do so between the same steps."""
    load = w["experts_load"]
    dist.broadcast(load, 0, group=group)
    counts = load.tolist()
    if sum(counts) < 32 * len(counts):
        return placement  # too few to tell
    load.mul_(0.5)  # newer choices count for more
    after = place(counts, placement)
    # Moving weights holds everyone up, so there has to be something to gain.
    if imbalance(counts, after) > imbalance(counts, placement) - 0.02:
        return placement
    weights = [t for name in ("experts_gate_up", "experts_down") for t in _tensors(w[name])]
    weights += [t for pair in w.get("experts_lora", ()) for t in pair]
    arrived = []
    for r, held in enumerate(after):
        for slot, e in enumerate(held):
            if e is None or placement[r][slot] == e:
                continue
            source = next(i for i, old in enumerate(placement) if e in old)
            for t in weights:
                if source == r == rank:
                    arrived.append((t, slot, t[placement[r].index(e)].clone()))
                elif rank == source:
                    dist.send(t[placement[source].index(e)].contiguous(), r, group=group)
                elif rank == r:
                    part = torch.empty_like(t[slot])
                    dist.recv(part, source, group=group)
                    arrived.append((t, slot, part))
    for t, slot, part in arrived:  # only now, as others may have needed what was there
        t[slot].copy_(part)
    w["experts_at"].copy_(table(after, rank, len(counts)))
    return after
