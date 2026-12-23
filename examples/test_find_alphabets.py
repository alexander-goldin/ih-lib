"""Small executable example of the new API. No ih-prep dependency for this example."""
import numpy as np
from ih import find_best_alphabets

# Already prepared int32 names. Xq has five ordered bins; Xc has four categories.
data = np.array([
    [0,10,0], [0,10,0], [0,10,1],
    [1,20,1], [1,20,1], [2,20,0],
    [2,30,0], [2,30,0], [3,30,0],
    [3,40,1], [4,40,1], [4,40,1],
], dtype=np.int32)

results = find_best_alphabets(
    prepared_data=data,
    feature_mask=[1, 2, 0],
    y_index=2,
    feature_names=["Xq", "Xc", "Y"],
)

for f in results:
    print(f"\n{f['feature_name']} | source codes={f['source_codes']}")
    for p in f["profile"]:
        print(f"k={p['k']} | generated={p['generated']} | valid={p['accepted']}")
        for key in ["best_by_y", "best_by_x"]:
            r = p[key]
            if r is None:
                print(f"  {key}: no nonempty partition")
                continue
            print(f"  {key}: alphabet={r['alphabet']} | "
                  f"I/H(Y)={r['R_y_given_x']:.6f} | I/H(X)={r['R_x_given_y']:.6f}")
            for a in r["areas"]:
                condition = a["intervals"] if f["feature_type"] == 1 else a["source_codes"]
                print(f"    area={a['area_id']} | condition={condition} | "
                      f"n0={a['n0']} n1={a['n1']} | mu+={a['mu_plus']:.6f}")
