"""Flash-side statistics from an HBF-Sim per-request log (run/hbf.csv).

Reports, for an optional cycle window:
  - real flash senses (page-buffer misses) vs buffer hits, and senses per
    distinct page (1.0 = every page read once and fully used);
  - mean number of senses in flight (= senses x t_R / elapsed), i.e. how
    many of the subarrays (planes) are busy on average;
  - 32-byte requests in flight (mean and max), from INGRESS/COMPLETED events;
  - bytes sensed and returned, and the returned rate.

A sense is counted when the page is not one of the last `buffers` pages
sensed on that (channel, subarray), mirroring HBF-Sim's round-robin page
buffer (hbf_subarray.cc, -gpgpu_hbf_page_buffers). sim_cycle is taken as
core cycles at --clock-ghz (1.41 in qwen3.config).

Usage: python3 hbfsim_flash_stats.py RUN/hbf.csv [--from C] [--to C]
         [--t-r-us 15] [--page 4096] [--buffers 2] [--clock-ghz 1.41]
"""
import argparse
import csv
from collections import defaultdict, deque

ap = argparse.ArgumentParser()
ap.add_argument("csv")
ap.add_argument("--from", dest="c0", type=int, default=0)
ap.add_argument("--to", dest="c1", type=int, default=None)
ap.add_argument("--t-r-us", type=float, default=15.0)
ap.add_argument("--page", type=int, default=4096)
ap.add_argument("--buffers", type=int, default=2)
ap.add_argument("--clock-ghz", type=float, default=1.41)
a = ap.parse_args()

bufs = defaultdict(lambda: deque(maxlen=a.buffers))
pages = set()
senses = hits = returned = 0
inflight = max_inflight = 0
area = 0.0
t_prev = t_first = t_last = None

with open(a.csv, newline="") as f:
    for row in csv.DictReader(f):
        try:
            t = int(row["sim_cycle"])
        except (ValueError, TypeError):
            continue
        if t < a.c0 or (a.c1 is not None and t > a.c1):
            continue
        state = row["state"]
        if state == "READ":
            key = (row["channel"], row["subarray"])
            page = row["page"]
            if page in bufs[key]:
                hits += 1
            else:
                senses += 1
                pages.add(page)
                bufs[key].append(page)
        elif state in ("INGRESS", "COMPLETED"):
            if t_prev is not None and t > t_prev:
                area += inflight * (t - t_prev)
            t_prev = t if t_prev is None or t > t_prev else t_prev
            inflight += 1 if state == "INGRESS" else -1
            max_inflight = max(max_inflight, inflight)
            if state == "COMPLETED":
                returned += int(row["bytes"] or 0)
        t_first = t if t_first is None else t_first
        t_last = t

span = (t_last - t_first) if t_first is not None else 0
secs = span / (a.clock_ghz * 1e9) if span else float("nan")
print(f"window             : cycles {t_first}..{t_last} = {secs*1e6:.1f} us")
print(f"senses (misses)    : {senses:,}   buffer hits: {hits:,}")
print(f"distinct pages     : {len(pages):,}   senses per page: {senses/max(len(pages),1):.2f}")
print(f"senses in flight   : {senses*a.t_r_us*1e-6/secs:.1f} (mean busy subarrays)")
print(f"requests in flight : mean {area/span if span else 0:.0f}, max {max_inflight} (32-B)"
      "  [a window not starting at 0 misses earlier requests]")
print(f"bytes sensed       : {senses*a.page/1e6:.1f} MB   returned: {returned/1e6:.1f} MB")
print(f"returned rate      : {returned/secs/1e9:.2f} GB/s")
