import os
import gc
gc.disable()
from _heapq import heappush, heappop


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
                        lst.append((v << 20) | w)
        else:
            for u, v, w in zip(it, it, it):
                adj[u].append((v << 20) | w)
        i = end
        dist = [1 << 62] * n
        seen = bytearray(n)
        cnt = 0
        total = 0
        if mw <= 128:
            # Dial: queued distances span at most mw, nb > mw buckets.
            nb = 1 << mw.bit_length()
            mask = nb - 1
            buckets = [[] for _ in range(nb)]
            flags = bytearray(nb)
            for h in hubs:
                dist[h] = 0
                buckets[0].append(h)
            flags[0] = 1
            queued = s
            dcur = 0
            bi = 0
            while queued:
                bucket = buckets[bi]
                while bucket:
                    u = bucket.pop()
                    queued -= 1
                    if seen[u]:
                        continue
                    seen[u] = 1
                    cnt += 1
                    total += dcur
                    if cnt == n:
                        queued = 0
                        break
                    for ed in adj[u]:
                        v = ed >> 20
                        nd = dcur + (ed & 1048575)
                        if nd < dist[v]:
                            dist[v] = nd
                            idx = nd & mask
                            b = buckets[idx]
                            if not b:
                                flags[idx] = 1
                            b.append(v)
                            queued += 1
                flags[bi] = 0
                if not queued:
                    break
                nxt = flags.find(1, bi + 1)
                if nxt < 0:
                    nxt = flags.find(1, 0, bi + 1)
                dcur += (nxt - bi) & mask
                bi = nxt
        else:
            heap = []
            for h in hubs:
                dist[h] = 0
                heappush(heap, h)
            push = heappush
            pop = heappop
            while heap:
                e = pop(heap)
                u = e & 8191
                if seen[u]:
                    continue
                seen[u] = 1
                d = e >> 13
                cnt += 1
                total += d
                if cnt == n:
                    break
                for ed in adj[u]:
                    v = ed >> 20
                    nd = d + (ed & 1048575)
                    if nd < dist[v]:
                        dist[v] = nd
                        push(heap, (nd << 13) | v)
        out.append(f"{cnt} {total}")
    out_name = name[:-3] + ".out" if name.endswith(".in") else name + ".out"
    with open(out_dir + "/" + out_name, "w") as f:
        f.write("\n".join(out) + "\n")


main()
