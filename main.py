import os
import gc
gc.disable()
from _heapq import heappush, heappop, heapify


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    name = os.listdir(in_dir)[0]
    with open(in_dir + "/" + name, "rb") as f:
        data = f.read()
    a = list(map(int, data.split()))
    del data
    i = 1
    out = []
    for _ in range(a[0]):
        n = a[i]
        m = a[i + 1]
        s = a[i + 2]
        i += 3
        hubs = a[i:i + s]
        i += s
        end = i + 3 * m
        if s == n:
            out.append(f"{n} 0")
            i = end
            continue
        if m == 0:
            out.append(f"{s} 0")
            continue
        # Per-map Dial gate: a strided weight sample rejects big-weight
        # maps for ~1us; only a passing sample pays the exact max, and
        # Dial runs only when that exact max is <= 128 (past that the
        # bucket scan loses to the heap on grids/small maps).
        if m <= 256:
            mw = max(a[i + 2:end:3])
        elif max(a[i + 2:end:3 * (m // 64)]) <= 128:
            mw = max(a[i + 2:end:3])
        else:
            mw = 129
        # Flat adjacency [v, w, v, w, ...]: building it needs no packing
        # arithmetic and relaxing it via zip beats decoding packed ints
        # on dense maps while costing no more on sparse ones.
        adj = [[] for _ in range(n)]
        it = iter(a[i:end])
        if m > 4 * n * n:
            best = [1 << 30] * (n * n)
            for u, v, w in zip(it, it, it):
                k = u * n + v
                if w < best[k]:
                    best[k] = w
            for u in range(n):
                base = u * n
                lst = adj[u]
                for v in range(n):
                    w = best[base + v]
                    if w != 1 << 30 and v != u:
                        lst.append(v)
                        lst.append(w)
        else:
            for u, v, w in zip(it, it, it):
                lst = adj[u]
                lst.append(v)
                lst.append(w)
        i = end
        dist = [1 << 62] * n
        cnt = 0
        total = 0
        if mw <= 128:
            # Dial: queued distances span at most mw, nb > mw buckets.
            # Settled nodes get dist -1, which both rejects stale bucket
            # entries (dist != dcur) and blocks re-relaxation, so no
            # separate seen array or queued counter is needed.
            nb = 1 << mw.bit_length()
            mask = nb - 1
            buckets = [[] for _ in range(nb)]
            flags = bytearray(nb)
            for h in hubs:
                dist[h] = 0
            buckets[0] = hubs
            flags[0] = 1
            dcur = 0
            bi = 0
            while True:
                bucket = buckets[bi]
                while bucket:
                    u = bucket.pop()
                    if dist[u] != dcur:
                        continue
                    dist[u] = -1
                    cnt += 1
                    total += dcur
                    if cnt == n:
                        break
                    it = iter(adj[u])
                    for v, w in zip(it, it):
                        nd = dcur + w
                        if nd < dist[v]:
                            dist[v] = nd
                            idx = nd & mask
                            flags[idx] = 1
                            buckets[idx].append(v)
                if cnt == n:
                    break
                flags[bi] = 0
                nxt = flags.find(1, bi + 1)
                if nxt < 0:
                    nxt = flags.find(1, 0, bi + 1)
                    if nxt < 0:
                        break
                dcur += (nxt - bi) & mask
                bi = nxt
        else:
            # Same dist -1 sentinel as Dial: stale heap entries fail
            # d != dist[u], settled nodes cannot be re-relaxed.
            for h in hubs:
                dist[h] = 0
            heap = hubs
            heapify(heap)
            push = heappush
            pop = heappop
            while heap:
                e = pop(heap)
                u = e & 8191
                d = e >> 13
                if d != dist[u]:
                    continue
                dist[u] = -1
                cnt += 1
                total += d
                if cnt == n:
                    break
                it = iter(adj[u])
                for v, w in zip(it, it):
                    nd = d + w
                    if nd < dist[v]:
                        dist[v] = nd
                        push(heap, (nd << 13) | v)
        out.append(f"{cnt} {total}")
    out_name = name[:-3] + ".out" if name.endswith(".in") else name + ".out"
    with open(out_dir + "/" + out_name, "w") as f:
        f.write("\n".join(out) + "\n")


main()
