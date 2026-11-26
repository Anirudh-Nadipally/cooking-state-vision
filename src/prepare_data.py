"""Build a cooking-state subset of MIT-States (Isola, Lim, Adelson, CVPR 2015).

Keeps only food nouns and cooking-relevant state adjectives, then makes a
stratified 70/15/15 train/val/test split (seed 0). Writes data/images/<state>/...
and data/splits.csv.
"""
import argparse, csv, random, zipfile, collections, os, hashlib

FOOD = set("apple banana bean beef berry bread butter cake candy cheese chicken chocolate "
           "coffee cookie eggs fig fish fruit garlic lemon meat milk nut orange pasta paste pear "
           "persimmon pie pizza potato salad salmon sandwich sauce seafood soup sugar tea tomato "
           "vegetable".split())
# state adjective -> class label (pureed + mashed merged: visually the same end state)
STATES = {"sliced": "sliced", "diced": "diced", "peeled": "peeled", "crushed": "crushed",
          "pureed": "pureed_mashed", "mashed": "pureed_mashed", "raw": "raw", "cooked": "cooked",
          "browned": "browned", "caramelized": "caramelized", "burnt": "burnt",
          "melted": "melted", "whipped": "whipped"}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", required=True)
    ap.add_argument("--out", default="data")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    z = zipfile.ZipFile(a.zip)
    rows = []
    for name in z.namelist():
        p = name.split("/")
        if len(p) != 5 or p[1] != "mitstates" or p[2] != "images" or not p[4]:
            continue
        adj, noun = p[3].split("_", 1) if "_" in p[3] else (None, None)
        if noun in FOOD and adj in STATES:
            rows.append((name, STATES[adj], noun))
    # drop exact-duplicate files (MIT-States reuses a few images across folders)
    seen, dedup = set(), []
    for r in sorted(rows):
        h = hashlib.md5(z.read(r[0])).hexdigest()
        if h in seen:
            continue
        seen.add(h); dedup.append(r)
    print(f"kept {len(dedup)} of {len(rows)} after exact-duplicate removal")
    by = collections.defaultdict(list)
    for r in dedup: by[r[1]].append(r)
    rng = random.Random(a.seed)
    out = []
    for lab, rs in sorted(by.items()):
        rs.sort(); rng.shuffle(rs)
        n = len(rs); ntr = int(.70 * n); nva = int(.15 * n)
        for i, (name, lab_, noun) in enumerate(rs):
            split = "train" if i < ntr else "val" if i < ntr + nva else "test"
            rel = os.path.join("images", lab, f"{noun}__{os.path.basename(name)}")
            dst = os.path.join(a.out, rel)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            with open(dst, "wb") as f: f.write(z.read(name))
            out.append((rel, lab, noun, split))
    with open(os.path.join(a.out, "splits.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["path", "label", "noun", "split"]); w.writerows(out)
    c = collections.Counter((r[1], r[3]) for r in out)
    for lab in sorted(by):
        print(f"{lab:15s} train={c[(lab,'train')]:4d} val={c[(lab,'val')]:4d} test={c[(lab,'test')]:4d}")
    print("total", len(out))

if __name__ == "__main__":
    main()
