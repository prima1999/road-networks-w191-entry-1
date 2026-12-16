# Fastest multi-source shortest paths over up to 32 directed road maps.
# Edges and heap entries are packed into single ints to keep the hot
# loops in C-speed territory: an edge is (v << 20) | w because node ids
# fit in 13 bits (N <= 5000) and weights fit in 20 bits (w <= 10^6).
# A heap entry is (distance << 13) | node, so plain int comparison
# orders the heap and no tuples are allocated while relaxing.
# Dense maps with more roads than node pairs keep only the shortest
# road between each pair, which collapses parallel roads first.
# Self-loops can never improve a distance and are dropped on input.
# Reachable count and distance sum are accumulated as nodes settle,
# so no final scan over the distance array is needed. Maps whose
# longest road is at most 5 use Dial buckets instead of the heap.
import os
import sys
from _heapq import heappop, heappush, heapify


def solve(data):
    a = list(map(int, data.split()))
    if not a:
        return ""
    i = 1
    out = []
    push = heappush
    pop = heappop
    for _ in range(a[0]):
        n = a[i]
        m = a[i + 1]
        s = a[i + 2]
        i += 3
        hubs = a[i:i + s]
        i += s
        adj = [[] for _ in range(n)]
        us = a[i:i + 3 * m:3]
        vs = a[i + 1:i + 3 * m:3]
        ws = a[i + 2:i + 3 * m:3]
        maxw = max(ws) if ws else 0
        if m > n * n:
            best = {}
            for u, v, w in zip(us, vs, ws):
                if u == v:
                    continue
                k = (u << 13) | v
                old = best.get(k)
                if old is None or w < old:
                    best[k] = w
            for k, w in best.items():
                adj[k >> 13].append(((k & 8191) << 20) | w)
        else:
            for u, v, w in zip(us, vs, ws):
                if u != v:
                    adj[u].append((v << 20) | w)
        i += 3 * m
        dist = [1 << 62] * n
        cnt = 0
        tot = 0
        if maxw <= 5:
            # Dial buckets: every tentative distance lies within
            # [d, d + maxw], so maxw + 1 circular buckets suffice
            # and no heap ordering is paid for tiny weights.
            width = maxw + 1
            buckets = [[] for _ in range(width)]
            for h in hubs:
                dist[h] = 0
                buckets[0].append(h)
            pending = len(hubs)
            d = 0
            while pending:
                bucket = buckets[d % width]
                while bucket:
                    u = bucket.pop()
                    pending -= 1
                    if dist[u] != d:
                        continue
                    cnt += 1
                    tot += d
                    for e in adj[u]:
                        v = e >> 20
                        nd = d + (e & 1048575)
                        if nd < dist[v]:
                            dist[v] = nd
                            buckets[nd % width].append(v)
                            pending += 1
                d += 1
        else:
            heap = []
            for h in hubs:
                dist[h] = 0
                heap.append(h)
            heapify(heap)
            while heap:
                x = pop(heap)
                d = x >> 13
                u = x & 8191
                if d != dist[u]:
                    continue
                cnt += 1
                tot += d
                for e in adj[u]:
                    v = e >> 20
                    nd = d + (e & 1048575)
                    if nd < dist[v]:
                        dist[v] = nd
                        push(heap, (nd << 13) | v)
        out.append(str(cnt) + " " + str(tot))
    return "\n".join(out) + "\n" if out else ""


def main():
    try:
        names = os.listdir("/input")
    except OSError:
        names = []
    if names:
        name = names[0]
        with open("/input/" + name, "rb") as f:
            data = f.read()
        result = solve(data)
        os.makedirs("/output", exist_ok=True)
        with open("/output/" + name[:-3] + ".out", "w") as f:
            f.write(result)
    else:
        sys.stdout.write(solve(sys.stdin.buffer.read()))


main()
