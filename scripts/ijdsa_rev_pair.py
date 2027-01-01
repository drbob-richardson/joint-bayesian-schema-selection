r"""Paired, database-clustered comparison of the SAME arm across two run dumps.

ijdsa_rev_analyse.py answers "does this arm beat its baseline inside one run". This answers the
other question: "does changing the model move this arm", with the two fits compared query by query
on identical data. That is the right test for a parameterisation change, where both dumps contain
the same queries scored by two different models and the interesting quantity is the difference.

    ./.venv/bin/python scripts/ijdsa_rev_pair.py <new> <old> <dataset> [arm ...]

e.g. signed vs the submitted softplus fit, and centered vs uncentered:

    ./.venv/bin/python scripts/ijdsa_rev_pair.py signed xfit bird
    ./.venv/bin/python scripts/ijdsa_rev_pair.py signed_lodo lodo spider
    ./.venv/bin/python scripts/ijdsa_rev_pair.py centered xfit bird

Sign convention: printed diff is NEW minus OLD, then flipped so POSITIVE ALWAYS MEANS NEW IS
BETTER, using the same lower-is-better table as ijdsa_rev_analyse.METRICS. The raw means are
printed unflipped so they can be read against the other tables.

Two guards, because a silent misalignment here would produce a plausible table of nonsense:
  - the two dumps must carry the same query ids in the same order (cv|qi), asserted, not assumed;
  - the two dumps must agree on the database label of every query (cv|db via the arm key).
A paired difference across misaligned dumps is meaningless, so neither is a warning.
"""
from __future__ import annotations
import sys

import numpy as np

from ijdsa_rev_analyse import ARMS, BASE, METRICS, boot, verdict, _load


def main():
    if len(sys.argv) < 4:
        raise SystemExit(__doc__)
    new_mode, old_mode, ds = sys.argv[1], sys.argv[2], sys.argv[3]
    zn, zo = _load(new_mode, ds), _load(old_mode, ds)
    if zn is None or zo is None:
        raise SystemExit("  cannot compare: a dump is missing")

    # PROVENANCE. Three stale-dump comparisons were made by hand in one session before anyone
    # noticed. If both dumps carry a meta stamp, differences in code state or in the flags that
    # change the model are reported BEFORE any number is printed.
    import json as _json
    mn = _json.loads(str(zn["meta"][0])) if "meta" in zn else None
    mo = _json.loads(str(zo["meta"][0])) if "meta" in zo else None
    if mn is None or mo is None:
        which = ", ".join(x for x, m in ((new_mode, mn), (old_mode, mo)) if m is None)
        print(f"  [provenance] {which} predates provenance stamping. Its code state and feature\n"
              f"               set are UNKNOWN; re-run it before trusting this comparison.\n")
    else:
        if mn["git"] != mo["git"]:
            print(f"  [provenance] DIFFERENT CODE: {new_mode} at {mn['git']} vs {old_mode} at "
                  f"{mo['git']}\n")
        fd = {k: (v, mo["flags"].get(k)) for k, v in mn["flags"].items()
              if v != mo["flags"].get(k)}
        ed = {k: (v, mo["env"].get(k)) for k, v in mn["env"].items()
              if (v or None) != (mo["env"].get(k) or None)}
        for lab, d in (("flags", fd), ("env", ed)):
            if d:
                print(f"  [provenance] {lab} differ ({new_mode} vs {old_mode}): "
                      f"{ {k: f'{a} vs {b}' for k, (a, b) in d.items()} }\n")

    qn, qo = zn["cv|qi"], zo["cv|qi"]
    assert qn.shape == qo.shape and np.array_equal(qn, qo), (
        f"{new_mode} and {old_mode} do not hold the same queries in the same order "
        f"({qn.shape} vs {qo.shape}); a paired difference would be meaningless")

    arms = sys.argv[4:] or [a for a in ARMS[new_mode] if a in ARMS[old_mode]]
    print(f"\n=== {new_mode} MINUS {old_mode} | {ds} | {len(qn)} queries, paired by query ===")
    print("  positive = the new fit is better on that metric\n")

    for arm in arms:
        kn, ko = f"{arm}|db", f"{arm}|db"
        if kn not in zn or ko not in zo:
            print(f"  [skip] {arm} absent from one dump")
            continue
        db = zn[kn]
        assert np.array_equal(db, zo[ko]), f"{arm}: database labels differ between dumps"
        print(f"  {arm}")
        print(f"  {'metric':<20}{old_mode:>10}{new_mode:>10}{'diff':>10}"
              f"   {'clustered 95%':<22}verdict")
        for lab, key, lower_better in METRICS:
            a, b = zn[f"{arm}|{key}"], zo[f"{arm}|{key}"]
            s = -1.0 if lower_better else 1.0
            d = s * (a - b)
            lo, hi, fv = boot(db, lambda j: d[j].mean())
            print(f"  {lab:<20}{b.mean():>10.4f}{a.mean():>10.4f}{d.mean():>+10.4f}"
                  f"   [{lo:+.4f}, {hi:+.4f}]    {verdict(lo, hi, fv)}")
        print()

    print(f"  baselines: {new_mode} -> {BASE.get(new_mode)}, {old_mode} -> {BASE.get(old_mode)}")
    print("  If those differ the arms are not comparable and this table should not be used.")


if __name__ == "__main__":
    main()
