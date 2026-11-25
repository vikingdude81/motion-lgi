"""Dose-response + self-xplant + shuffle arms on the 12 cohort checkpoints.

Answers (exploratory follow-ups to L5-DEV, cheap because checkpoints exist):
  D1 dose-response: NLL shift vs fraction of record rows erased — continuous or thresholded?
  D2 self-xplant: own table rewritten through set_table path == present exactly? (procedure control)
  D3 shuffle: bearer's own table rows permuted (same content, broken alignment to
     query/key statistics) — separates 'content' from 'this bearer's ordering/history'
     as the indexical carrier.
"""
import json, sys, time
from pathlib import Path
import torch
import devcohort_battery as B

HERE = Path(__file__).resolve().parent
RES = HERE / "devcohort_results"
SEEDS = [2234, 3234, 1234, 505, 606, 707, 808, 909, 1010, 1111, 1212, 1313]
FRACS = [0.125, 0.25, 0.5, 0.75]
POST = HERE / "post_discord.py"
import subprocess


def paired(base, arm):
    d = [a - b for a, b in zip(arm, base)]
    n = len(d)
    m = sum(d) / n
    var = sum((x - m) ** 2 for x in d) / (n - 1)
    return {"mean": m, "se": (var / n) ** 0.5}


def main():
    from language_dataset import LanguageConfig, TinyStoriesDataset
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = LanguageConfig(max_stories=10000, poison_fraction=0.0, block_size=256)
    _, val_dl = TinyStoriesDataset.create_dataloaders(cfg, batch_size=32)
    ds = val_dl.dataset

    out = {}
    t0 = time.time()
    for seed in SEEDS:
        rd = RES / f"seed_{seed}"
        ck3 = rd / "M3_grown_in" / "best_model.pt"
        if not ck3.exists():
            continue
        m3 = B.build_model(torch.load(ck3, weights_only=False, map_location=dev), dev)
        orig = B.table_of(m3)
        base = B.per_sample_nll(m3, ds, dev, 1000)
        res = {"present_mean_nll": sum(base) / len(base)}

        # D2 self-xplant procedure control
        B.set_table(m3, orig["keys"].clone(), orig["vals"].clone())
        res["self_xplant"] = paired(base, B.per_sample_nll(m3, ds, dev, 1000))

        # D3 shuffle rows of own table
        g = torch.Generator(device=dev if dev == "cpu" else "cpu").manual_seed(4242)
        perm = torch.randperm(orig["keys"].shape[0], generator=g)
        B.set_table(m3, orig["keys"][perm].to(dev), orig["vals"][perm].to(dev))
        res["shuffle"] = paired(base, B.per_sample_nll(m3, ds, dev, 1000))

        # D1 dose-response: zero out first f*slots rows
        n_slots = orig["keys"].shape[0]
        doses = {}
        for frac in FRACS:
            k = int(frac * n_slots)
            kk = orig["keys"].clone(); vv = orig["vals"].clone()
            kk[:k] = 0; vv[:k] = 0
            B.set_table(m3, kk, vv)
            doses[frac] = paired(base, B.per_sample_nll(m3, ds, dev, 1000))
        # full erase (match battery convention)
        B.set_table(m3, torch.zeros_like(orig["keys"]), torch.zeros_like(orig["vals"]))
        doses[1.0] = paired(base, B.per_sample_nll(m3, ds, dev, 1000))
        res["dose"] = doses
        out[seed] = res

        line = (f"[LGI-dose] seed {seed}: self_xplant {res['self_xplant']['mean']:+.4f} "
                f"shuffle {res['shuffle']['mean']:+.4f} doses "
                + " ".join(f"{f}:{doses[f]['mean']:+.3f}" for f in [0.125, 0.25, 0.5, 0.75, 1.0]))
        print(line, flush=True)
        try:
            subprocess.run([sys.executable, str(POST), line], timeout=30)
        except Exception:
            pass

    (HERE / "dose_xplant_report.json").write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    # aggregate
    seeds = list(out)
    agg = {"n": len(seeds),
           "self_xplant_mean": sum(out[s]["self_xplant"]["mean"] for s in seeds) / len(seeds),
           "shuffle_mean": sum(out[s]["shuffle"]["mean"] for s in seeds) / len(seeds)}
    for f in [0.125, 0.25, 0.5, 0.75, 1.0]:
        agg[f"dose_{f}"] = sum(out[s]["dose"][f]["mean"] for s in seeds) / len(seeds)
    print(json.dumps(agg, indent=2))
    try:
        subprocess.run([sys.executable, str(POST),
                        "LGI dose aggregate: " + json.dumps(agg)], timeout=30)
    except Exception:
        pass
    print(f"done in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
