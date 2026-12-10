#!/usr/bin/env python3
"""Tie handling in sampled leave-one-out evaluation (Section 4.2 of the paper).

Two rules are applied to the same scores of 100 candidates per user, with the held-out
item at index 0 as in the NCF test files:

  top-k rule   hit if index 0 is among torch.topk(scores, 10); NDCG from its position
               there. This is the pattern of a public PyTorch port of the NCF evaluation.
  mid-rank     rank = number of candidates scoring strictly higher + half the number of
               candidates scoring the same; hit if rank < 10. Used in this study.

Tied scores arise for a collapsed model (constant output), a saturated sigmoid, or NaN.
torch.topk does not specify the order of tied elements, so the top-k rule depends on the
device and library build. Run:  python exp/tie_demo.py
"""
import math
import torch


def topk_rule(scores, k=10):
    hr = nd = 0.0
    for s in scores:                                    # one user per call, as in the port
        idx = torch.topk(s, k).indices.tolist()
        if 0 in idx:
            hr += 1; nd += 1 / math.log2(idx.index(0) + 2)
    return hr / len(scores), nd / len(scores)


def mid_rank_rule(scores, k=10):
    s = scores
    rank = (s[:, 1:] > s[:, :1]).sum(1).double() + 0.5 * (s[:, 1:] == s[:, :1]).sum(1).double()
    hit = rank < k
    return float(hit.double().mean()), float(torch.where(hit, 1 / torch.log2(rank + 2), torch.zeros_like(rank)).mean())


if __name__ == "__main__":
    n = 1000
    g = torch.Generator().manual_seed(0)
    cases = {
        "constant scores": torch.zeros(n, 100),
        "saturated sigmoid": torch.sigmoid(torch.full((n, 100), 40.0)),
        "NaN scores": torch.full((n, 100), float("nan")),
        "untied random scores": torch.rand(n, 100, generator=g),
    }
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    print(f"PyTorch {torch.__version__}" + (f", {torch.cuda.get_device_name(0)}" if torch.cuda.is_available() else ""))
    print(f"{'scores':22s} {'device':6s} {'top-k rule HR / NDCG':>22s} {'mid-rank HR / NDCG':>22s}")
    for name, s in cases.items():
        for dev in devices:
            x = s.to(dev)
            a = topk_rule(x); b = mid_rank_rule(x)
            print(f"{name:22s} {dev:6s} {a[0]:10.3f} / {a[1]:.3f} {b[0]:13.3f} / {b[1]:.3f}")
    print("\nWith NaN scores every comparison is false, so the mid-rank rule alone would rank the item first;\n"
          "run_exp.py therefore stops with an error when a score is not finite.")
