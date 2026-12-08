"""0/1 Knapsack Blitz: exact solver, fastest method per case.

Reads the batch from /input/<id>.in (the only file in /input) and writes
one answer line per case to /output/<id>.out. Standard input is closed
and standard output is not read.

Per case, after dropping unusable (weight > W) and zero-value items, the
solver picks the cheapest exact method the case admits:

* every usable item fits             -> sum of values
* DP over capacity                   -> about n * (W + 1) cell updates
* DP over value (min weight per sum) -> about n * (total value + 1)
* meet in the middle                 -> n small (<= 36)

Items sharing a weight are trimmed to the best floor(W / weight) values:
for one weight, taking a lower-value item while a higher-value item of
the same weight is left out can never beat swapping it in, and at most
floor(W / weight) of them fit, so the optimum is unchanged.
"""

import os
from bisect import bisect_right

INF = float("inf")


def dp_capacity(items, W):
    """Max value with capacity W. dp[c] = best value at capacity <= c."""
    dp = [0] * (W + 1)
    for wt, val in items:
        lim = W + 1 - wt
        dp[wt:] = [a if a >= b + val else b + val
                   for a, b in zip(dp[wt:], dp[:lim])]
    return dp[W]


def dp_value(items, total_value, W):
    """Min weight per exact value sum; answer is the largest sum that fits."""
    BIG = 1 << 62
    dp = [BIG] * (total_value + 1)
    dp[0] = 0
    for wt, val in items:
        lim = total_value + 1 - val
        dp[val:] = [a if a <= b + wt else b + wt
                    for a, b in zip(dp[val:], dp[:lim])]
    for v in range(total_value, -1, -1):
        if dp[v] <= W:
            return v
    return 0


def meet_in_middle(items, W):
    """Exact solver for small n: split, enumerate, sort + prune, bisect."""
    n = len(items)
    half = n // 2
    right = [(0, 0)]
    for wt, val in items[half:]:
        right += [(w + wt, v + val) for w, v in right]
    right = sorted((w, v) for w, v in right if w <= W)
    rw = []
    rv = []
    best = -1
    for w, v in right:
        if v > best:
            rw.append(w)
            rv.append(v)
            best = v
    left = [(0, 0)]
    for wt, val in items[:half]:
        left += [(w + wt, v + val) for w, v in left]
    ans = 0
    for w, v in left:
        if w <= W:
            i = bisect_right(rw, W - w) - 1
            if i >= 0:
                tot = v + rv[i]
                if tot > ans:
                    ans = tot
    return ans


def solve_case(raw_items, W):
    items = []
    total_w = 0
    total_v = 0
    for w, v in raw_items:
        if w <= W and v > 0:
            items.append((w, v))
            total_w += w
            total_v += v
    n = len(items)
    if n == 0:
        return 0
    if total_w <= W:
        return total_v
    if n > 40:
        # Trimming only pays when many items share a weight; below this
        # the dictionary pass costs more than it can ever save.
        groups = {}
        for w, v in items:
            g = groups.get(w)
            if g is None:
                groups[w] = [v]
            else:
                g.append(v)
        if len(groups) < n:
            trimmed = []
            for w, vals in groups.items():
                k = W // w
                if len(vals) > k:
                    vals.sort(reverse=True)
                    vals = vals[:k]
                trimmed.extend((w, v) for v in vals)
            items = trimmed
            n = len(items)
            total_v = 0
            for _, v in items:
                total_v += v
    c_cap = n * (W + 1) if n * (W + 1) <= 4_000_000 else INF
    c_val = n * (total_v + 1) if n * (total_v + 1) <= 4_000_000 else INF
    c_mitm = (1 << (n // 2 + 3)) if n <= 36 else INF
    if c_cap <= c_val and c_cap <= c_mitm:
        return dp_capacity(items, W)
    if c_val <= c_mitm:
        return dp_value(items, total_v, W)
    return meet_in_middle(items, W)


def main():
    names = sorted(f for f in os.listdir("/input") if f.endswith(".in"))
    in_name = names[0]
    with open(os.path.join("/input", in_name), "rb") as fh:
        data = fh.read()
    nums = list(map(int, data.split()))
    pos = 0
    T = nums[pos]
    pos += 1
    out = []
    for _ in range(T):
        N = nums[pos]
        W = nums[pos + 1]
        pos += 2
        raw = []
        for _ in range(N):
            raw.append((nums[pos], nums[pos + 1]))
            pos += 2
        out.append(str(solve_case(raw, W)))
    with open(os.path.join("/output", in_name[:-3] + ".out"), "w") as fh:
        fh.write("\n".join(out))
        fh.write("\n")


if __name__ == "__main__":
    main()
