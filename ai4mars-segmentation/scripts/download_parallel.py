"""Resumable multi-connection download of a single file via HTTP range requests.

Usage: python download_parallel.py URL OUT_PATH [CONNECTIONS]
Each chunk is stored in OUT_PATH.parts/ so an interrupted run resumes.
"""
import os
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor

CHUNK = 64 * 1024 * 1024


def total_size(url):
    req = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(req) as r:
        return int(r.headers["Content-Length"])


def fetch(url, start, end, path):
    want = end - start + 1
    have = os.path.getsize(path) if os.path.exists(path) else 0
    if have == want:
        return
    for attempt in range(8):
        have = os.path.getsize(path) if os.path.exists(path) else 0
        if have == want:
            return
        req = urllib.request.Request(url, headers={"Range": f"bytes={start + have}-{end}"})
        try:
            with urllib.request.urlopen(req, timeout=60) as r, open(path, "ab") as f:
                while True:
                    b = r.read(1 << 20)
                    if not b:
                        break
                    f.write(b)
        except Exception as e:  # retry from the bytes already on disk
            print(f"retry {start}: {e}", flush=True)
    if os.path.getsize(path) != want:
        raise RuntimeError(f"chunk {start} incomplete")


def main():
    url, out = sys.argv[1], sys.argv[2]
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    size = total_size(url)
    parts = out + ".parts"
    os.makedirs(parts, exist_ok=True)
    jobs = []
    for i, s in enumerate(range(0, size, CHUNK)):
        e = min(s + CHUNK, size) - 1
        jobs.append((url, s, e, os.path.join(parts, f"{i:05d}")))
    with ThreadPoolExecutor(n) as ex:
        list(ex.map(lambda j: fetch(*j), jobs))
    with open(out, "wb") as o:
        for j in jobs:
            with open(j[3], "rb") as p:
                while True:
                    b = p.read(1 << 24)
                    if not b:
                        break
                    o.write(b)
    assert os.path.getsize(out) == size
    for j in jobs:
        os.remove(j[3])
    os.rmdir(parts)
    print("DONE", out, size, flush=True)


if __name__ == "__main__":
    main()
