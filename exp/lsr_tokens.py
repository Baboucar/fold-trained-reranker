"""Token-channel variants of the link-set re-ranker (analysis of 19 December 2026, made after the test runs).

The frozen model of exp/lsr.py is trained by its own code, without any change, on the cached lists of
exp/link_lists.py. Only the link tokens that it reads are changed: the numbers of a token that a variant leaves
out are set to zero after standardization, that is, to their mean over the training tokens, in the training lists
and in the lists that are scored. The shortlists, the tokens that are kept for a candidate, the list features,
the user numbers, the weights between the candidates, the size of the network, the loss and the training recipe
are those of the frozen model. The plan of the analysis is in NOTES.md (Part 3, "Token channels").

    python exp/lsr_tokens.py <cache dir> <tag> --tokens full|weights|terms|stats [options of exp/lsr.py]
        full      all six numbers of a token: the frozen model, trained again as the reference of this analysis
        weights   the three numbers that hold an EASE weight: forward weight, reverse weight, relative size
        terms     forward weight and relative size: the terms of the EASE sum alone
        stats     the three numbers that hold no EASE weight: co-occurrence, cosine, popularity of the history item
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import lsr as L

CHANNELS = ("fwd", "rev", "co", "cos", "popj", "rel")          # the six numbers of a token, in the order of lsr.prep
KEEP = dict(full=(0, 1, 2, 3, 4, 5), weights=(0, 1, 5), terms=(0, 5), stats=(2, 3, 4))


def main():
    a = sys.argv; i = a.index("--tokens"); which = a[i + 1]; del a[i:i + 2]
    keep = KEEP[which]; drop = [c for c in range(len(CHANNELS)) if c not in keep]
    prep0 = L.prep

    def prep(Wd, stats=None, Lk=16, Lneg=4):
        P, st = prep0(Wd, stats, Lk, Lneg)
        assert P["T"].shape[-1] == len(CHANNELS)
        if drop:
            P["T"][..., drop] = 0
        size = P["T"][:2000].float().abs().mean((0, 1, 2))
        L.log("  mean size of each token number in the first lists: " + " ".join(f"{c} {v:.3f}" for c, v in zip(CHANNELS, size.tolist())))
        return P, st

    L.prep = prep
    L.log(f"token variant {which}: kept {[CHANNELS[c] for c in keep]}; set to zero {[CHANNELS[c] for c in drop]}")
    L.main()


if __name__ == "__main__":
    main()
