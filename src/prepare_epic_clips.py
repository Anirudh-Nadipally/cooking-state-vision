"""Select a small, participant-disjoint subset of EPIC-KITCHENS-100 action clips
(lightly-ai/epic-kitchens-100-clips mirror, CC BY-NC 4.0) for a 5-way cooking-action
probe, and download only those clips.

Classes (EPIC verb_class ids): cut/slice/chop (7), stir/mix (10), pour (9),
rinse/wash (2), scoop/spoon (16). Clips of 1.5-8 s only.
Split: whole participants are held out for test, so no kitchen appears in both splits.
"""
import csv, random, collections, os, subprocess, argparse

CLASSES = {"7": "cut", "10": "stir_mix", "9": "pour", "2": "wash", "16": "scoop"}
BASE = "https://huggingface.co/datasets/lightly-ai/epic-kitchens-100-clips/resolve/main/"

def sec(t):
    h, m, s = t.split(":"); return int(h) * 3600 + int(m) * 60 + float(s)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per_class", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dir", default="data/epic")
    a = ap.parse_args()
    have = set(l.split("/")[-1][:-4] for l in open(f"{a.dir}/clip_list.txt").read().split())
    rows = [r for f in ["EPIC_100_train.csv", "EPIC_100_validation.csv"]
            for r in csv.DictReader(open(f"{a.dir}/{f}")) if r["narration_id"] in have]
    rows = [r for r in rows if r["verb_class"] in CLASSES
            and 1.5 <= sec(r["stop_timestamp"]) - sec(r["start_timestamp"]) <= 8]
    rng = random.Random(a.seed)
    parts = sorted(set(r["participant_id"] for r in rows))
    # search participant splits until every class has >= 25% of its sampled clips in test
    for attempt in range(1000):
        test_p = set(rng.sample(parts, k=max(1, round(0.3 * len(parts)))))
        sel, ok = [], True
        for vc, name in CLASSES.items():
            rs = [r for r in rows if r["verb_class"] == vc]; rng.shuffle(rs)
            tr = [r for r in rs if r["participant_id"] not in test_p][: int(a.per_class * 0.7)]
            te = [r for r in rs if r["participant_id"] in test_p][: a.per_class - len(tr)]
            if len(te) < 0.25 * a.per_class or len(tr) < 0.5 * a.per_class: ok = False; break
            sel += [(r, name, "train") for r in tr] + [(r, name, "test") for r in te]
        if ok: break
    else:
        raise SystemExit("no valid participant split found")
    os.makedirs(f"{a.dir}/clips", exist_ok=True)
    out = []
    for r, name, split in sel:
        p = f"clips/{r['participant_id']}/{r['narration_id']}.mp4"
        dst = f"{a.dir}/{p}"
        if not os.path.exists(dst):
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            subprocess.run(["curl", "-sfL", BASE + p, "-o", dst], check=True)
        out.append((p, name, split, r["participant_id"], r["narration"]))
    with open(f"{a.dir}/clips.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["path", "label", "split", "participant", "narration"]); w.writerows(out)
    c = collections.Counter((o[1], o[2]) for o in out)
    print("test participants:", sorted(test_p))
    for name in CLASSES.values(): print(f"{name:9s} train={c[(name,'train')]} test={c[(name,'test')]}")

if __name__ == "__main__":
    main()
