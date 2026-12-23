"""Regression and exact enumeration tests for the Python API (unittest)."""
import itertools
import unittest
import numpy as np

from ih import calculate_entropy, find_best_alphabets, find_best_rules
from fixture_50 import prepared_50

def entropy(data, mask):
    return calculate_entropy(np.ascontiguousarray(data, dtype=np.int32),
                             np.asarray(mask, dtype=np.int32))

def evaluate(data, source_codes, a):
    """Independent reference: recode every observation, call legacy entropy."""
    mapping = dict(zip(source_codes, a))
    z = np.array([mapping[x] for x in data[:, 0]], dtype=np.int32)
    counts = np.bincount(z, minlength=max(a)+1)
    if np.any(counts == 0):
        return None
    d = np.column_stack([z, data[:, 1]])
    hx, hy, hxy = entropy(d, [1, 0]), entropy(d, [0, 1]), entropy(d, [1, 1])
    i = max(0.0, hx+hy-hxy)
    return i/hy, i/hx

def canonical(a):
    d = {}
    return tuple(d.setdefault(v, len(d)) for v in a)

def exact_quant(m, k):
    if k == 2:
        return set(canonical(tuple(int(l <= i <= r) for i in range(m)))
                   for l in range(m) for r in range(l, m)
                   if r-l+1 < m)
    return set(tuple(sum(i > b for b in cuts) for i in range(m))
               for cuts in itertools.combinations(range(m-1), k-1))

def exact_cat(m, k):
    return {canonical(a) for a in itertools.product(range(k), repeat=m)
            if len(set(a)) == k}

class TestAlphabets(unittest.TestCase):
    def one(self, data, kind=1, **kwargs):
        return find_best_alphabets(data, [kind, 0], 1, ["X", "Y"], **kwargs)[0]

    def compare_exact(self, data, result, generator):
        codes = result["source_codes"]
        for entry in result["profile"]:
            partitions = generator(len(codes), entry["k"])
            scores = [evaluate(data, codes, a) for a in partitions]
            scores = [s for s in scores if s is not None]
            self.assertEqual(entry["generated"], len(partitions))
            self.assertEqual(entry["accepted"], len(scores))
            if not scores:
                self.assertIsNone(entry["best_by_y"])
                self.assertIsNone(entry["best_by_x"])
                continue
            for key, index, criterion in [("best_by_y", 0, "R_y_given_x"),
                                           ("best_by_x", 1, "R_x_given_y")]:
                r = entry[key]
                self.assertAlmostEqual(r[criterion], max(s[index] for s in scores), places=11)
                self.assertIn(canonical(r["alphabet"]), partitions)
                v = evaluate(data, codes, r["alphabet"])
                self.assertAlmostEqual(r["R_y_given_x"], v[0], places=11)
                self.assertAlmostEqual(r["R_x_given_y"], v[1], places=11)
                self.assertAlmostEqual(r["Ixy"], r["Hx"]+r["Hy"]-r["Hxy"], places=11)
                self.assertEqual(len(r["areas"]), entry["k"])
                for area in r["areas"]:
                    expected = [c for c,g in zip(codes,r["alphabet"]) if g == area["area_id"]]
                    self.assertEqual(area["source_codes"], expected)
                    sel = np.isin(data[:,0], expected)
                    self.assertEqual(area["n"], int(sel.sum()))
                    self.assertEqual(area["n0"], int((data[sel,1] == 0).sum()))
                    self.assertEqual(area["n1"], int((data[sel,1] == 1).sum()))
                    self.assertAlmostEqual(area["mu_plus"], data[sel,1].mean())
                    self.assertAlmostEqual(area["mu_plus"]+area["mu_minus"], 1.)
                    if result["feature_type"] == 1:
                        flattened = [v for l,r in area["intervals"] for v in range(l,r+1)]
                        self.assertEqual(flattened, expected)
                        if entry["k"] >= 3:
                            self.assertEqual(len(area["intervals"]), 1)
                    else:
                        self.assertEqual(area["intervals"], [])

    def test_exact_quantitative_with_empty_bin(self):
        data = np.array([[0,0],[0,1],[1,1],[1,1],[3,0],[3,0],[4,1],[4,0]], dtype=np.int32)
        r = self.one(data)
        self.compare_exact(data, r, exact_quant)
        self.assertEqual(r["unobserved_codes"], [2])
        self.assertEqual(r["profile"][0]["generated"], 10)

    def test_exact_four_categories(self):
        data = np.column_stack([np.repeat([10,20,30,40],3),
                                [0,0,1,1,1,0,0,0,0,1,1,1]]).astype(np.int32)
        r = self.one(data, 2)
        self.compare_exact(data, r, exact_cat)
        self.assertEqual([p["generated"] for p in r["profile"]], [7,6,1])
        ybest, xbest = r["profile"][0]["best_by_y"], r["profile"][0]["best_by_x"]
        self.assertNotEqual(canonical(ybest["alphabet"]), canonical(xbest["alphabet"]))
        self.assertAlmostEqual(ybest["R_y_given_x"], 0.3499775783516459)
        self.assertAlmostEqual(xbest["R_x_given_y"], 0.3836885465963443)

    def test_binary_legacy_50_rows(self):
        names = ["X1","X2","X3","X4","X5","Y","X6","X7"]
        mask = [1,1,1,1,1,0,0,0]
        for sharp in [0.25, 0.1]:
            data = prepared_50(sharp)
            ref = find_best_rules(data, mask, 5, names)
            new = find_best_alphabets(data, mask, 5, names, max_groups=2)
            self.assertEqual(len(ref), len(new))
            for a,b in zip(ref,new):
                self.assertEqual(a["feature_name"], b["feature_name"])
                self.assertAlmostEqual(a["Rxy"], b["profile"][0]["best_by_y"]["R_y_given_x"], places=11)
                x = data[:,[b["feature_index"],5]]
                self.compare_exact(x, b, exact_quant)
            # Known historical benchmark for X1, I/H(X).
            self.assertAlmostEqual(new[0]["profile"][0]["best_by_x"]["R_x_given_y"],
                                   0.315943 if sharp == 0.25 else 0.345696, places=6)

    def test_full_previous_sandbox(self):
        data = prepared_50(.1)
        result = find_best_alphabets(data, [1,0,0,0,0,0,2,2], 5,
                    ["X1","X2","X3","X4","X5","Y","X6","X7"])
        x1 = result[0]
        self.assertEqual(sum(p["generated"] for p in x1["profile"]), 524458)
        self.assertEqual(sum(p["accepted"] for p in x1["profile"]), 393385)
        self.assertEqual(x1["best_k_by_y"], 11)
        self.assertEqual(x1["best_k_by_x"], 2)
        self.assertAlmostEqual(x1["profile"][9]["best_by_y"]["R_y_given_x"], 0.445377, places=6)
        self.assertEqual(x1["profile"][0]["best_by_x"]["areas"][0]["intervals"], [[0,6],[11,19]])
        for f in result[1:]:
            self.compare_exact(data[:,[f["feature_index"],5]], f, exact_cat)
        self.assertEqual(result[2]["source_codes"], [1,2,3])

    def test_declared_alphabets(self):
        data = np.array([[0,10,0],[0,20,1],[2,10,0],[2,20,1]], dtype=np.int32)
        r = find_best_alphabets(data, [1,2,0], 2, ["X","Z","Y"],
                              source_alphabets=[[0,1,2,3,4],[10,20,90],[]])
        self.assertEqual(r[0]["source_codes"], [0,1,2,3,4])
        self.assertEqual(r[0]["unobserved_codes"], [1,3,4])
        self.assertEqual(r[1]["source_codes"], [10,20])
        self.assertEqual(r[1]["unobserved_codes"], [90])
        self.assertEqual(r[0]["profile"][-1]["accepted"], 0)
        self.assertIsNone(r[0]["profile"][-1]["best_by_y"])

    def test_strided_and_fortran_input(self):
        a = np.array([[0,0],[0,1],[1,1],[2,0],[2,1]], dtype=np.int32)
        b = np.zeros((len(a),4), dtype=np.int32)
        b[:,::2] = a
        expected = self.one(a)
        self.assertEqual(self.one(b[:,::2]), expected)
        self.assertEqual(self.one(np.asfortranarray(a)), expected)
        self.assertEqual(self.one(a[::-1]), expected)
        unaligned = np.ndarray(a.shape, dtype=np.int32, buffer=bytearray(a.nbytes+1), offset=1)
        unaligned[:] = a
        self.assertFalse(unaligned.flags.aligned)
        self.assertEqual(self.one(unaligned), expected)

    def test_explicit_limits_and_constant(self):
        data = np.array([[0,0],[1,1],[2,1],[3,0],[4,1]], dtype=np.int32)
        r = self.one(data, max_groups=3)
        self.assertEqual([p["k"] for p in r["profile"]], [2,3])
        with self.assertRaisesRegex(ValueError, "exceeds max_candidates"):
            self.one(data, max_candidates=1)
        # 40 source bins can still be searched exactly for small k.
        x = np.column_stack([np.arange(40), np.arange(40)%2]).astype(np.int32)
        r = self.one(x, max_groups=3)
        self.assertEqual([p["generated"] for p in r["profile"]], [780,741])
        with self.assertRaisesRegex(ValueError, "exceeds max_candidates"):
            self.one(x)
        const = np.array([[0,0],[0,1]], dtype=np.int32)
        r = self.one(const)
        self.assertEqual(r["status"], "constant")
        self.assertEqual(r["profile"], [])
        self.assertIsNone(r["best_k_by_x"])

    def test_invalid_inputs(self):
        a = np.array([[0,0],[1,1]], dtype=np.int32)
        with self.assertRaisesRegex(ValueError, "int32"):
            self.one(a.astype(float))
        with self.assertRaisesRegex(ValueError, "int32"):
            self.one(a.astype(np.int64))
        with self.assertRaisesRegex(ValueError, "y_index"):
            find_best_alphabets(a, [1,0], 5, ["X","Y"])
        with self.assertRaisesRegex(ValueError, "binary"):
            self.one(np.array([[0,2],[1,0]], dtype=np.int32))
        with self.assertRaisesRegex(ValueError, "Both target"):
            self.one(np.array([[0,1],[1,1]], dtype=np.int32))
        with self.assertRaisesRegex(ValueError, "nonnegative"):
            self.one(np.array([[-1,0],[1,1]], dtype=np.int32))
        with self.assertRaisesRegex(ValueError, "source_alphabets"):
            self.one(a, source_alphabets=[[0],[]])
        with self.assertRaisesRegex(ValueError, "max_groups"):
            self.one(a, max_groups=1)

if __name__ == "__main__":
    unittest.main()
