#!/usr/bin/env python3
"""Shorten the absolute paths of the machines in logs and in the text fields of result files, before publishing.

    python exp/clean_paths.py --map "/abs/path/of/the/repository/=" --map "/home/name/=~/" [--apply] DIR [DIR ...]

Each --map is OLD=NEW; the maps are applied in the order given, so the longest prefix comes first. Text files
(.log, .txt, .out, .json) are rewritten in place. In .npz files only text arrays are changed (the stored arguments
of a run); every other array is checked to be identical, value by value and in type, before the file is replaced.
Without --apply nothing is written and the files that would change are listed. No number is touched.
"""
import argparse, os, sys, zipfile
import numpy as np

TEXT = (".log", ".txt", ".out", ".json")


def fix(s, maps):
    for old, new in maps:
        s = s.replace(old, new)
    return s


def do_text(path, maps, apply):
    with open(path, encoding="utf-8", errors="surrogateescape") as f:
        s = f.read()
    t = fix(s, maps)
    if t == s:
        return False
    if apply:
        tmp = path + ".tmp~"
        with open(tmp, "w", encoding="utf-8", errors="surrogateescape") as f:
            f.write(t)
        os.replace(tmp, path)
    return True


def do_npz(path, maps, apply):
    z = np.load(path, allow_pickle=False)
    A = {k: z[k] for k in z.files}; changed = False; B = {}
    for k, a in A.items():
        if a.dtype.kind in "US":
            flat = [fix(str(x), maps) for x in np.atleast_1d(a).ravel().tolist()]
            b = np.array(flat).reshape(a.shape) if a.shape else np.array(flat[0])
            changed |= bool((np.atleast_1d(b) != np.atleast_1d(a).astype(str)).any())
            B[k] = b if a.dtype.kind == "U" else b.astype("S")
        else:
            B[k] = a
    if not changed:
        return False
    if apply:
        packed = any(i.compress_type != zipfile.ZIP_STORED for i in zipfile.ZipFile(path).infolist())
        tmp = path[:-4] + ".tmp~.npz"
        (np.savez_compressed if packed else np.savez)(tmp, **B)
        y = np.load(tmp, allow_pickle=False)
        assert list(y.files) == list(z.files), f"{path}: the arrays changed"
        for k, a in A.items():
            if a.dtype.kind not in "US":
                assert y[k].dtype == a.dtype and y[k].shape == a.shape and np.array_equal(y[k], a, equal_nan=a.dtype.kind == "f"), f"{path}: {k} differs"
        os.replace(tmp, path)
    return True


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+"); ap.add_argument("--map", action="append", required=True); ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()
    maps = [tuple(m.split("=", 1)) for m in a.map]
    n = {"text": 0, "npz": 0}
    for d in a.dirs:
        for root, _, files in os.walk(d):
            for f in sorted(files):
                p = os.path.join(root, f)
                if f.endswith(TEXT) and do_text(p, maps, a.apply):
                    n["text"] += 1; print(("changed " if a.apply else "would change ") + p)
                elif f.endswith(".npz") and do_npz(p, maps, a.apply):
                    n["npz"] += 1; print(("changed " if a.apply else "would change ") + p)
    print(f"{n['text']} text files and {n['npz']} result files " + ("changed" if a.apply else "would change (nothing written; add --apply)"))
