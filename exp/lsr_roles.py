"""Roles of the EASE weights in the link-set re-ranker (analysis of 19 December 2026, made after the test runs).

The frozen model of exp/lsr.py is trained by its own code, without any change, on the cached lists of
exp/link_lists.py. Only arrays that it reads are exchanged when a world is loaded, for the arrays that
exp/link_roles.py wrote for the same shortlists. The shortlists, the list features, the user numbers, the size of
the network, the loss and the training recipe are those of the frozen model. The plan of the analysis is in
NOTES.md (Part 3, "Roles of the EASE weights").

    python exp/lsr_roles.py <cache dir> <tag> --roles <variant> --alt <dir of exp/link_roles.py> [options of exp/lsr.py]
        sel-cos    the links of a candidate are chosen by their cosine (the 16 largest), not by their EASE weights
        sel-rand   the links of a candidate are drawn at random
        bias-cos   the attention bias is the cosine between two candidates (in both channels), not their EASE weights
        noweights  tokens with the three statistics only, links chosen by cosine, bias from the cosine: no single
                   EASE weight is left in the tokens, in the choice of the links or in the bias
        same       nothing is exchanged (a check of this file: it must give the frozen model)
"""
import os, sys, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import lsr as L

CHANNELS = ("fwd", "rev", "co", "cos", "popj", "rel")          # the six numbers of a token, in the order of lsr.prep
#                     tokens     cosine bias   numbers of a token that are kept
ROLES = {"same":      (None,     False,        (0, 1, 2, 3, 4, 5)),
         "sel-cos":   ("Tcos",   False,        (0, 1, 2, 3, 4, 5)),
         "sel-rand":  ("Trand",  False,        (0, 1, 2, 3, 4, 5)),
         "bias-cos":  (None,     True,         (0, 1, 2, 3, 4, 5)),
         "noweights": ("Tcos",   True,         (2, 3, 4))}


def main():
    a = sys.argv; i = a.index("--roles"); which = a[i + 1]; del a[i:i + 2]
    i = a.index("--alt"); alt = a[i + 1]; del a[i:i + 2]
    tok, cosbias, keep = ROLES[which]; drop = [c for c in range(len(CHANNELS)) if c not in keep]
    skip = ({"T", "NT"} if tok else set()) | ({"CC"} if cosbias else set())
    prep0 = L.prep

    def load(cache, tag, part):
        z = np.load(os.path.join(cache, f"{tag}_{part}.npz")); Wd = {k: z[k] for k in z.files if k not in skip}
        if skip:
            S = np.load(os.path.join(alt, f"{tag}_{part}_roles.npz"))
            assert np.array_equal(S["ck"], Wd["cand"][Wd["keep"]]), f"{part}: the new arrays do not belong to these lists"
            if tok:
                Wd["T"] = S[tok]; Wd["NT"] = S["NTa"]
            if cosbias:
                c = S["CCcos"]; Wd["CC"] = np.stack([c, c.transpose(0, 2, 1)], -1)
        L.log(f"  {part}: {len(Wd['T'])} lists, tokens {Wd['T'].shape[2]} wide ({tok or 'cache'}), "
              f"{Wd['NT'].astype(np.float64).mean():.2f} per candidate; bias from {'the cosine' if cosbias else 'the EASE weights'}")
        return Wd

    def prep(Wd, stats=None, Lk=16, Lneg=4):
        P, st = prep0(Wd, stats, Lk, Lneg)
        assert P["T"].shape[-1] == len(CHANNELS)
        if drop:
            P["T"][..., drop] = 0
        size = P["T"][:2000].float().abs().mean((0, 1, 2)); cc = P["CC"][:2000].float()
        L.log("  mean size of each token number in the first lists: " + " ".join(f"{c} {v:.3f}" for c, v in zip(CHANNELS, size.tolist())))
        L.log(f"  bias in the first lists: standard deviation {cc.std():.3f}, pairs with a zero {100 * (cc == 0).float().mean():.1f}%, "
              f"largest difference between its two channels {(cc[..., 0] - cc[..., 1]).abs().max():.3f} (0 = the bias is symmetric)")
        return P, st

    L.load = load; L.prep = prep
    L.log(f"variant {which}: tokens {tok or 'of the cache'}; bias from {'the cosine' if cosbias else 'the EASE weights'}; "
          f"kept {[CHANNELS[c] for c in keep]}; set to zero {[CHANNELS[c] for c in drop]}")
    L.main()


if __name__ == "__main__":
    main()
