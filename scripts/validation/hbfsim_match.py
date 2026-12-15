"""HBFSim hardware matched to an LLMSimulator configuration.

Shared by trace_to_hbfsim.py (replays LLMSimulator's memory trace) and
real_trace_to_hbfsim.py (replays a real GPU kernel trace), so both replays
run on exactly the same simulated hardware.
"""
import sys
from pathlib import Path

CHANNELS = 16
PLANES_PER_HBFSIM_DIE = 16   # OCP HBF v0.7 maximum banks per die


def add_hardware_args(ap):
    ap.add_argument("--hbfsim", type=Path, default=Path.home() / "tools/HBFSim")
    ap.add_argument("--system", default="eight-stack-baseline")
    ap.add_argument("--stacks", type=int, default=8)
    ap.add_argument("--planes-per-stack", type=int, default=256)
    ap.add_argument("--t-r-us", type=float, default=20.0)
    ap.add_argument("--hbf-stack-gbs", type=float, default=500.0)
    ap.add_argument("--hbm-tbs", type=float, default=8.0)
    ap.add_argument("--page", type=int, default=4096)
    ap.add_argument("--hbm-chunk", type=int, default=4096)


def import_hbfsim(a):
    sys.path.insert(0, str(a.hbfsim))
    import hbfsim  # noqa: E402
    from hbfsim_client import Transaction  # noqa: E402
    return hbfsim, Transaction


def matched_options(a):
    """HBFSim options for the matched hardware.

    Flash geometry: 16 channels x dies-per-channel x 16 planes per die; the
    plane count per stack is matched through the dies per channel (the
    default 256 planes is HBFSim's baseline, 1 die per channel).
    """
    dies_per_channel, rem = divmod(a.planes_per_stack, CHANNELS * PLANES_PER_HBFSIM_DIE)
    assert rem == 0 and dies_per_channel >= 1, \
        f"--planes-per-stack must be a multiple of {CHANNELS * PLANES_PER_HBFSIM_DIE}"
    # OCP HBF v0.7 (speed grade 2): at most 16 dies per stack, so at most
    # 16 x 16 = 256 planes (banks) per stack. Larger stacks cannot be replayed.
    assert dies_per_channel * CHANNELS <= 16, \
        f"{a.planes_per_stack} planes per stack exceeds the OCP HBF v0.7 maximum of 256"
    return {
        "hbf-dies-per-channel": dies_per_channel,
        "hbf-read-ns": int(round(a.t_r_us * 1000)),
        "hbf-channel-bw": a.hbf_stack_gbs / CHANNELS,          # GB/s per channel
        "hbm-pin-rate-gbps": a.hbm_tbs * 1e12 / a.stacks / 2048 * 8 / 1e9,
        "hbm-bandwidth-efficiency": 1.0,
        "hbf-thermal-enable": "false",
        "hbm-thermal-enable": "false",
    }


def print_matched(a, options):
    print("Matched hardware (LLMSimulator -> HBFSim):")
    print(f"  flash planes      {a.stacks * a.planes_per_stack} ({a.stacks} stacks x {CHANNELS} "
          f"channels x {options['hbf-dies-per-channel']} dies x {PLANES_PER_HBFSIM_DIE} planes)")
    print(f"  t_R               {a.t_r_us} us")
    print(f"  flash link/stack  {a.hbf_stack_gbs} GB/s  (hbf-channel-bw "
          f"{options['hbf-channel-bw']} x {CHANNELS})")
    print(f"  HBM               {a.hbm_tbs} TB/s (pin rate {options['hbm-pin-rate-gbps']:.5f} Gb/s, "
          f"efficiency 1.0)")
