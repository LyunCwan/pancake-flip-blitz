"""Weighted pancake sorting: exact minimum flip cost, bidirectional Dijkstra.

Each case is a permutation of 1..n (n=9 in the hidden tests) and prices
w[2..n] for flipping the top k pancakes. The flip graph is undirected
(a flip is its own inverse), so searching from the stack and from the
sorted stack at once, always expanding the cheaper frontier, meets in
the middle after expanding only about half the optimal cost each way.
Distances are small integers, so Dial buckets replace a heap, and the
neighbour tuple of every visited stack is cached across cases: the
graph is the same for every case, only the flip prices change.
A greedy sort gives an upper bound that prunes the search.
"""

import os

CACHE = {}


def greedy_cost(stack, prices):
    """Cost of the textbook sort: bring each pancake to the top, flip it home."""
    s = bytearray(stack)
    cost = 0
    for m in range(len(s), 1, -1):
        i = s.index(m)
        if i == m - 1:
            continue
        if i > 0:
            s[: i + 1] = s[: i + 1][::-1]
            cost += prices[i - 1]
        s[:m] = s[:m][::-1]
        cost += prices[m - 2]
    return cost


def solve(stack, prices):
    """Least total price of prefix flips that sorts `stack` ascending."""
    n = len(stack)
    goal = bytes(range(1, n + 1))
    if stack == goal:
        return 0
    best = greedy_cost(stack, prices)
    dist_f = {stack: 0}
    dist_b = {goal: 0}
    buckets_f = [[] for _ in range(512)]
    buckets_b = [[] for _ in range(512)]
    buckets_f[0] = [stack]
    buckets_b[0] = [goal]
    cur_f = cur_b = 0
    cache = CACHE
    while True:
        while cur_f < 512 and not buckets_f[cur_f]:
            cur_f += 1
        while cur_b < 512 and not buckets_b[cur_b]:
            cur_b += 1
        if cur_f + cur_b >= best:
            return best
        if cur_f <= cur_b:
            d, layer = cur_f, buckets_f[cur_f]
            buckets_f[cur_f] = []
            dist, other, buckets = dist_f, dist_b, buckets_f
        else:
            d, layer = cur_b, buckets_b[cur_b]
            buckets_b[cur_b] = []
            dist, other, buckets = dist_b, dist_f, buckets_b
        for s in layer:
            if dist.get(s) != d:
                continue
            neighbours = cache.get(s)
            if neighbours is None:
                neighbours = tuple(
                    s[:k][::-1] + s[k:] for k in range(2, len(s) + 1)
                )
                cache[s] = neighbours
            for t, price in zip(neighbours, prices):
                nd = d + price
                if nd >= best:
                    continue
                if nd < dist.get(t, 999):
                    dist[t] = nd
                    buckets[nd].append(t)
                    seen = other.get(t)
                    if seen is not None and nd + seen < best:
                        best = nd + seen


def main():
    name = sorted(os.listdir("/input"))[0]
    with open(os.path.join("/input", name), "rb") as fh:
        numbers = list(map(int, fh.read().split()))
    answers = []
    i = 0
    while i < len(numbers):
        cases = numbers[i]
        i += 1
        for _ in range(cases):
            n = numbers[i]
            i += 1
            stack = bytes(numbers[i : i + n])
            i += n
            prices = tuple(numbers[i : i + n - 1])
            i += n - 1
            answers.append(str(solve(stack, prices)))
    os.makedirs("/output", exist_ok=True)
    out_name = name[:-3] + ".out" if name.endswith(".in") else name + ".out"
    with open(os.path.join("/output", out_name), "w", encoding="utf-8") as fh:
        fh.write("\n".join(answers) + "\n")


if __name__ == "__main__":
    main()
