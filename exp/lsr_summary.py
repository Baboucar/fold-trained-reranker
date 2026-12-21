"""LST with fixed summaries of the link tokens in place of the set encoder (analysis of 21 December 2026, made
after the test runs).

The frozen model of exp/lsr.py is trained by its own code on the cached lists of exp/link_lists.py. One part of
the network is exchanged. The branch that encodes the link tokens of a candidate and pools them (the layers
link, att and pool of the class LSR: 4,417 parameters with 32 hidden units) is replaced by a perceptron on 25
fixed statistics of the same tokens. The statistics are those of the control "MLP on link statistics" and come
from its function (link_stats of exp/rerank_baselines.py): the mean, the maximum, the minimum and the standard
deviation of each of the six numbers of a token, and the logarithm of the number of tokens. The perceptron has one
hidden layer of 76 units with ReLU and as many outputs as the network has hidden units (4,440 parameters with
32). Its output is added to the vector of the candidate where the frozen model adds the pooled tokens.

Everything else is the frozen model: the shortlists, the tokens that are kept for a candidate and their scaling,
the list features, the user numbers, the attention across the list with its bias from the EASE weights between
the candidates, the loss and the training recipe. The size of the perceptron was set once, so that the branch
has about as many parameters as the one it replaces, and was not tuned. The plan of the analysis and the rule
for reading it are in NOTES.md ("Fixed summaries in place of the set of tokens"), written before the runs.

    python exp/lsr_summary.py <cache dir> <tag> [--branch summary|tokens] [options of exp/lsr.py]
        summary   the variant described above (default); it is stored as variant "summary" in the result file
        tokens    nothing is exchanged (a check of this file: it must give the frozen model)

The layers that both networks have are created first and in the order of the frozen class, so with the same
network seed they start from the same values as in the frozen model; the new layers are created after them.

The order of the imports below matters. exp/lsr.py loads numpy before torch. On the machine of the runs, loading
torch first makes the linear algebra library of the processor choose another threading layer, and the last digits
of the matrix products on the processor change. The networks of LST are trained on the graphics card and are not
touched by this, but Feature-MLP, which exp/lsr.py trains on the processor next to them, then gets other ranks
for a few percent of the users. So exp/lsr.py is imported first, before anything that loads torch.
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import lsr as L                                        # first: exp/lsr.py loads numpy before torch, and this file must load them in the same order
import torch.nn as nn
import rerank_baselines as RB

HID = 76                                               # hidden units of the perceptron on the statistics
count = lambda *mods: sum(p.numel() for m in mods for p in m.parameters())


class SummaryLSR(L.LSR):
    """The class of exp/lsr.py without its set encoder: the vector of the link tokens of a candidate comes from a
    perceptron on fixed statistics of the tokens (4 * fl + 1 inputs, HID hidden units, d outputs)."""
    told = False

    def __init__(s, fc, fl, fu, d=48, nh=4, layers=2, p=0.1, variant="summary"):
        assert variant == "summary", "exp/lsr_summary.py trains the variant 'summary' only"
        super().__init__(fc, fl, fu, d, nh, layers, p, variant)        # every layer of the frozen class, in its order
        whole = count(s); old = count(s.link, s.att, s.pool)
        del s.link, s.att, s.pool                                       # the set encoder and the pooling
        s.summ = nn.Sequential(nn.Linear(4 * fl + 1, HID), nn.ReLU(), nn.Linear(HID, d))
        if not SummaryLSR.told:
            SummaryLSR.told = True
            L.log(f"  network: {4 * fl + 1} statistics of the link tokens -> {HID} units (ReLU) -> {d}; parameters of this branch {count(s.summ)} "
                  f"(the set encoder and pooling that it replaces: {old}); parameters of one network {count(s)} (frozen model: {whole}); "
                  f"blocks {len(s.blocks)}, attention bias from the weights between the candidates: yes")

    def forward(s, xc, T, mask, CC, xu):
        h = s.cand(xc) + s.user(xu)[:, None]
        h = s.drop(h + s.summ(RB.link_stats(T, mask)))
        bias = s.bias(CC).permute(0, 3, 1, 2)
        for b in s.blocks: h = b(h, bias)
        return s.out(h).squeeze(-1) + s.skip(xc).squeeze(-1)


def main():
    a = sys.argv; which = "summary"
    if "--branch" in a:
        i = a.index("--branch"); which = a[i + 1]; del a[i:i + 2]
    assert which in ("summary", "tokens"), which
    assert "--variant" not in a, "exp/lsr_summary.py sets the variant itself"
    if which == "summary":
        a += ["--variant", "summary"]; L.LSR = SummaryLSR
        L.log("branch summary: the set encoder and the pooling of the link tokens are replaced by a perceptron on fixed statistics of the tokens")
    else:
        L.log("branch tokens: nothing is exchanged; this run must give the frozen model")
    L.main()


if __name__ == "__main__":
    main()
