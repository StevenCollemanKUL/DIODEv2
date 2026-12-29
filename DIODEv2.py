"""
================================================================================
DIODEv2: Unrestricted Depth-first Integrated Optimal Disparity-sweep Engine
         with Explicit Shared-Weight Exploitation
================================================================================
Extension of DIODE (Colleman et al., KU Leuven - EAVISE-PSI-ESAT)
Based on:
  1. "Analytical Framework Modelling Stereo Depth Estimation Disparity-Sweep 
      Schedulings using Depth-first" (IJCCI 2026)
  2. "DIODE for Stereo-Based Depth Estimation" (ICAART)

Key Architectural Upgrades in DIODEv2:
--------------------------------------
1. Arbitrary Pre-Merge & Post-Merge Splitting:
   - Splits (DRAM write-back/read) are allowed at any feature layer before
     the merge (left_cuts, right_cuts) and after the merge (post_cuts).
   - Default max_pre_cuts=2 and max_post_cuts=2 allow multi-stage partitioning
     of both pre-merge branches and deep post-merge networks.

2. Heterogeneous Per-Stage Tile Sizes (T_k in [1, Dmax]):
   - Each execution stage independently selects its own tile size T_k,
     eliminating the rigid full-batch precomputation constraint of DIODEv1.

3. Explicit Shared-Weight Exploitation (Left & Right Branches):
   - Because layers 0 .. P-1 share identical weights between left and right:
     a) On-chip SRAM stores shared pre-merge weights only ONCE when both paths
        execute within the same stage.
     b) When left and right share cut boundaries (weight_stationary=True),
        each shared subnetwork loads its weights ONCE from DRAM and executes
        both left and right branches back-to-back (layer-interleaved / weight-
        stationary schedule), avoiding redundant weight reloads and enabling
        SRAM reuse across branches.
     c) Optional `include_weight_io` flag explicitly models DRAM weight read
        energy (r * W) alongside feature-map I/O (set False by default to match
        Assumption 5 of the paper, or True to study weight-sharing I/O gains).
================================================================================
"""

import math
import itertools
import random
from dataclasses import dataclass
from typing import List, Tuple, Optional, Dict
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.lines as mlines

# ==============================================================================
# 1. VISUALIZATION CONFIGURATION (Matches DIODEv1 publication styling)
# ==============================================================================
plt.rcParams.update({
    'font.size': 16,
    'axes.labelsize': 22,
    'axes.titlesize': 20,
    'xtick.labelsize': 11,
    'ytick.labelsize': 11,
    'legend.fontsize': 16
})


# ==============================================================================
# 2. DATA STRUCTURES FOR NETWORKS AND UNRESTRICTED SCHEDULES
# ==============================================================================
@dataclass
class StereoNetwork:
    """
    Describes the architecture and hardware parameters of a stereo-matching CNN.

    Indexing convention (aligned with Table 1 & Fig. 3 of the analytical paper):
      - Feature layers are 0-indexed in Python: indices 0 .. Q-1.
      - Pre-merge feature layers: indices 0 .. P-1 (total P-1 conv layers).
        Layer P-1 has C_P channels (immediately before elementwise merge).
      - Post-merge feature layers: indices P .. Q-1 (total Q-P-1 conv layers).
        Layer Q-1 has C_Q output channels.
      - listF[i] is the spatial kernel size F_{i+1} between feature layer i and i+1.
        (Entries at indices P-1 and Q-1 are 0 because no convolution follows them).
    """
    listC: List[int]
    listF: List[int]
    P: int                    # Number of feature layers before merge (merge after P-1)
    Q: int                    # Total number of feature layers (output at Q-1)
    OX: int                   # Output width (pixels)
    OY: int                   # Output height (rows)
    r: float                  # Energy/cost to read one word from DRAM to SRAM
    w: float                  # Energy/cost to write one word from SRAM to DRAM
    N: int                    # Side length of the N x N MAC array (channel-parallel)
    Dmax: int                 # Maximum disparity search range (0 .. Dmax-1)
    include_weight_io: bool = False  # If True, includes DRAM weight-read energy (r * W)

    def __post_init__(self):
        assert len(self.listC) == self.Q, f"listC length ({len(self.listC)}) != Q ({self.Q})"
        assert len(self.listF) == self.Q, f"listF length ({len(self.listF)}) != Q ({self.Q})"
        assert 1 <= self.P < self.Q, "P must satisfy 1 <= P < Q"
        self._range_cache: Dict[Tuple[str, int, int], int] = {}

    def _cached_range(self, kind: str, start_idx: int, end_idx: int, compute_fn) -> int:
        key = (kind, start_idx, end_idx)
        val = self._range_cache.get(key)
        if val is None:
            val = compute_fn()
            self._range_cache[key] = val
        return val

    # --- Aggregated layer metrics (Table 2) ---
    def weights_range(self, start_idx: int, end_idx: int) -> int:
        """Total weight count W for convolutions spanning feature layers start_idx to end_idx."""
        return self._cached_range(
            "W", start_idx, end_idx,
            lambda: sum(
                self.listC[i] * self.listC[i + 1] * (self.listF[i] ** 2)
                for i in range(start_idx, end_idx)
            )
        )

    def fmap_per_pixel(self, start_idx: int, end_idx: int) -> int:
        """
        Depth-first line-buffer memory per pixel F = sum(F_i * C_i)
        for convolutions spanning feature layers start_idx to end_idx.
        """
        return self._cached_range(
            "F", start_idx, end_idx,
            lambda: sum(
                self.listC[i] * self.listF[i]
                for i in range(start_idx, end_idx)
            )
        )

    def latency_per_col(self, start_idx: int, end_idx: int) -> int:
        """
        Compute latency per pixel column L = sum(OY * F_i^2 * ceil(C_i/N) * ceil(C_{i+1}/N))
        for convolutions spanning feature layers start_idx to end_idx.
        """
        return self._cached_range(
            "L", start_idx, end_idx,
            lambda: sum(
                self.OY
                * math.ceil(self.listC[i] / self.N)
                * math.ceil(self.listC[i + 1] / self.N)
                * (self.listF[i] ** 2)
                for i in range(start_idx, end_idx)
            )
        )


@dataclass
class UnrestrictedSchedule:
    """
    Represents a completely unrestricted partitioned schedule in DIODEv2.

    Partitioning & scheduling degrees of freedom:
      1. left_cuts:        Sorted cut indices in (0, P-1) for left-path precomputation.
                           - None: left path is NOT precomputed (fused into merge stage).
                           - []:   left path precomputed end-to-end (0 -> P-1).
                           - [c1, c2, ...]: left path split into multiple sub-stages.
      2. right_cuts:       Sorted cut indices in (0, P-1) for right-path precomputation.
                           - None: right path is NOT precomputed (fused into merge stage).
                           - []:   right path precomputed end-to-end (0 -> P-1).
                           - [c1, c2, ...]: right path split into multiple sub-stages.
      3. right_tiles:      Tile size T_k in [1, Dmax] for each right precompute stage.
      4. post_cuts:        Sorted cut indices in (P, Q-1) splitting post-merge layers.
      5. post_tiles:       Tile size T_m in [1, Dmax] for each post-merge stage.
      6. weight_stationary: When both left and right are precomputed and share
                           cut-points (left_cuts == right_cuts), True indicates
                           layer-interleaved execution: each shared sub-stage loads
                           its weights ONCE into SRAM and processes both left and
                           right branches before evicting those weights.
    """
    left_cuts: Optional[List[int]]
    right_cuts: Optional[List[int]]
    right_tiles: List[int]
    post_cuts: List[int]
    post_tiles: List[int]
    weight_stationary: bool = True

    # Computed hardware metrics
    io_cost: float = 0.0
    sram_memory: float = 0.0
    latency: float = 0.0
    category: str = ""
    batch_regime: str = ""

    def signature(self) -> tuple:
        """Immutable key for deduplicating and caching schedule evaluations."""
        l_key = None if self.left_cuts is None else tuple(self.left_cuts)
        r_key = None if self.right_cuts is None else tuple(self.right_cuts)
        return (
            l_key,
            r_key,
            tuple(self.right_tiles),
            tuple(self.post_cuts),
            tuple(self.post_tiles),
            self.weight_stationary,
        )

    def describe(self) -> str:
        """Returns a human-readable summary for hardware architects."""
        l_str = "Fused" if self.left_cuts is None else f"Precomp(cuts={self.left_cuts}, T=1)"
        r_str = "Fused" if self.right_cuts is None else f"Precomp(cuts={self.right_cuts}, T={self.right_tiles})"
        p_str = f"Post(cuts={self.post_cuts}, T={self.post_tiles})"
        ws_str = "WS-Shared" if (self.weight_stationary and self.left_cuts is not None and self.left_cuts == self.right_cuts) else "Independent"
        return (
            f"[{self.category} | {self.batch_regime} | {ws_str}] "
            f"Left: {l_str} | Right: {r_str} | {p_str} "
            f"=> IO={self.io_cost:.3e}, SRAM={self.sram_memory:.3e}, Lat={self.latency:.3e}"
        )


# ==============================================================================
# 3. ANALYTICAL COST MODELING WITH SHARED-WEIGHT EXPLOITATION (DIODEv2 ENGINE)
# ==============================================================================
def get_pareto_dominant_tiles(Dmax: int, max_samples: Optional[int] = None) -> List[int]:
    """
    Exact dominance pruning over tile sizes T in [1, Dmax]:
    Because the number of tile groups G = ceil(Dmax / T) is a step function,
    multiple values of T yield identical G (identical I/O and latency).
    For any given G, the smallest T = ceil(Dmax / G) strictly dominates all
    larger T values sharing that G because it uses strictly less on-chip SRAM.
    """
    dominant_T = {1, Dmax}
    for T in range(1, Dmax + 1):
        G = math.ceil(Dmax / T)
        t_min_for_G = math.ceil(Dmax / G)
        dominant_T.add(t_min_for_G)

    sorted_T = sorted(dominant_T)
    if max_samples is not None and len(sorted_T) > max_samples:
        indices = np.unique(np.linspace(0, len(sorted_T) - 1, max_samples, dtype=int))
        sorted_T = [sorted_T[i] for i in indices]
    return sorted_T


def evaluate_schedule(
    net: StereoNetwork,
    sched: UnrestrictedSchedule,
    cache: Optional[Dict[tuple, Tuple[float, float, float, str, str]]] = None
) -> UnrestrictedSchedule:
    """
    Computes total external DRAM I/O cost, peak on-chip SRAM capacity, and
    total compute latency for an unrestricted schedule in DIODEv2, explicitly
    exploiting shared weights between the left and right pre-merge paths.
    """
    sig = sched.signature()
    if cache is not None and sig in cache:
        sched.io_cost, sched.sram_memory, sched.latency, sched.category, sched.batch_regime = cache[sig]
        return sched

    OX, OY, Dmax = net.OX, net.OY, net.Dmax
    P, Q = net.P, net.Q
    r, w = net.r, net.w

    total_io = 0.0
    total_latency = 0.0
    peak_sram = 0.0

    # Check if left and right precomputation can execute in synchronized
    # weight-stationary mode (shared cut boundaries -> weights loaded ONCE per stage)
    can_share_weights_interleaved = (
        sched.weight_stationary
        and (sched.left_cuts is not None)
        and (sched.right_cuts is not None)
        and (sched.left_cuts == sched.right_cuts)
    )

    if can_share_weights_interleaved:
        # ----------------------------------------------------------------------
        # STAGE GROUP A+B (JOINT WEIGHT-STATIONARY PRECOMPUTATION)
        # ----------------------------------------------------------------------
        boundaries = [0] + sched.left_cuts + [P - 1]
        assert len(sched.right_tiles) == len(boundaries) - 1

        for s_idx in range(len(boundaries) - 1):
            st_start = boundaries[s_idx]
            st_end = boundaries[s_idx + 1]
            c_in = net.listC[st_start]
            c_out = net.listC[st_end]

            W_sub = net.weights_range(st_start, st_end)
            F_sub = net.fmap_per_pixel(st_start, st_end)
            L_sub = net.latency_per_col(st_start, st_end)

            io_left = OY * OX * (r * c_in + w * c_out)
            lat_left = OX * L_sub
            sram_left = W_sub + F_sub * OX

            T_r = sched.right_tiles[s_idx]
            G_r = math.ceil(Dmax / T_r)
            width_r = OX + T_r - 1
            write_w_r = OX if T_r == 1 else width_r
            io_right = OY * G_r * (r * c_in * width_r + w * c_out * write_w_r)
            lat_right = G_r * width_r * L_sub
            sram_right = W_sub + F_sub * width_r

            weight_io = (r * W_sub) if net.include_weight_io else 0.0

            total_io += io_left + io_right + weight_io
            total_latency += lat_left + lat_right
            peak_sram = max(peak_sram, sram_left, sram_right)

    else:
        # ----------------------------------------------------------------------
        # STAGE GROUP A: Independent Left-Path Precomputation
        # ----------------------------------------------------------------------
        if sched.left_cuts is not None:
            boundaries = [0] + sched.left_cuts + [P - 1]
            for s_idx in range(len(boundaries) - 1):
                l_start = boundaries[s_idx]
                l_end = boundaries[s_idx + 1]
                c_in = net.listC[l_start]
                c_out = net.listC[l_end]

                W_sub = net.weights_range(l_start, l_end)
                F_sub = net.fmap_per_pixel(l_start, l_end)
                weight_io = (r * W_sub) if net.include_weight_io else 0.0

                total_io += OY * OX * (r * c_in + w * c_out) + weight_io
                total_latency += OX * net.latency_per_col(l_start, l_end)
                peak_sram = max(peak_sram, W_sub + F_sub * OX)

        # ----------------------------------------------------------------------
        # STAGE GROUP B: Independent Right-Path Precomputation
        # ----------------------------------------------------------------------
        if sched.right_cuts is not None:
            boundaries = [0] + sched.right_cuts + [P - 1]
            assert len(sched.right_tiles) == len(boundaries) - 1
            for s_idx in range(len(boundaries) - 1):
                r_start = boundaries[s_idx]
                r_end = boundaries[s_idx + 1]
                T_r = sched.right_tiles[s_idx]
                G_r = math.ceil(Dmax / T_r)
                width_r = OX + T_r - 1

                c_in = net.listC[r_start]
                c_out = net.listC[r_end]

                W_sub = net.weights_range(r_start, r_end)
                F_sub = net.fmap_per_pixel(r_start, r_end)
                weight_io = (r * W_sub) if net.include_weight_io else 0.0

                write_width = OX if T_r == 1 else width_r
                total_io += OY * G_r * (r * c_in * width_r + w * c_out * write_width) + weight_io
                total_latency += G_r * width_r * net.latency_per_col(r_start, r_end)
                peak_sram = max(peak_sram, W_sub + F_sub * width_r)

    # --------------------------------------------------------------------------
    # STAGE GROUP C: Merge Stage (Combines Left + Right + First Post-Merge Block)
    # --------------------------------------------------------------------------
    post_boundaries = [P] + sched.post_cuts + [Q - 1]
    assert len(sched.post_tiles) == len(post_boundaries) - 1

    T_m = sched.post_tiles[0]
    G_m = math.ceil(Dmax / T_m)
    post_first_end = post_boundaries[1]

    W_post0 = net.weights_range(P, post_first_end)
    F_post0 = net.fmap_per_pixel(P, post_first_end)
    L_post0 = net.latency_per_col(P, post_first_end)
    C_P = net.listC[P - 1]
    C_post0_out = net.listC[post_first_end]

    if sched.left_cuts is None:
        W_b = net.weights_range(0, P - 1)
        F_b = net.fmap_per_pixel(0, P - 1)
        L_b = net.latency_per_col(0, P - 1)

        io_left_merge = OY * G_m * OX * r * net.listC[0]
        lat_left_merge = G_m * OX * L_b
        sram_left_merge = OX * (F_b + C_P)
        w_left_needed = W_b
    else:
        io_left_merge = OY * G_m * OX * r * C_P
        lat_left_merge = 0.0
        sram_left_merge = OX * C_P
        w_left_needed = 0

    width_m = OX + T_m - 1
    if sched.right_cuts is None:
        W_b = net.weights_range(0, P - 1)
        F_b = net.fmap_per_pixel(0, P - 1)
        L_b = net.latency_per_col(0, P - 1)

        io_right_merge = OY * G_m * width_m * r * net.listC[0]
        lat_right_merge = G_m * width_m * L_b
        sram_right_merge = width_m * (F_b + C_P)
        w_right_needed = W_b
    else:
        read_w_right = OX if T_m == 1 else width_m
        io_right_merge = OY * G_m * read_w_right * r * C_P
        lat_right_merge = 0.0
        sram_right_merge = read_w_right * C_P
        w_right_needed = 0

    io_post0_out = OY * Dmax * OX * w * C_post0_out
    lat_post0 = Dmax * OX * L_post0
    sram_post0 = T_m * F_post0 * OX

    W_shared_pre_merge = max(w_left_needed, w_right_needed)
    W_merge_stage = W_shared_pre_merge + W_post0
    weight_io_merge = (r * W_merge_stage) if net.include_weight_io else 0.0

    total_io += io_left_merge + io_right_merge + io_post0_out + weight_io_merge
    total_latency += lat_left_merge + lat_right_merge + lat_post0

    sram_merge_stage = W_merge_stage + sram_left_merge + sram_right_merge + sram_post0
    peak_sram = max(peak_sram, sram_merge_stage)

    # --------------------------------------------------------------------------
    # STAGE GROUP D: Additional Post-Merge Subnetworks
    # --------------------------------------------------------------------------
    for k in range(1, len(post_boundaries) - 1):
        p_start = post_boundaries[k]
        p_end = post_boundaries[k + 1]
        T_s = sched.post_tiles[k]

        c_in = net.listC[p_start]
        c_out = net.listC[p_end]

        W_sub = net.weights_range(p_start, p_end)
        F_sub = net.fmap_per_pixel(p_start, p_end)
        weight_io = (r * W_sub) if net.include_weight_io else 0.0

        total_io += OY * Dmax * OX * (r * c_in + w * c_out) + weight_io
        total_latency += Dmax * OX * net.latency_per_col(p_start, p_end)
        peak_sram = max(peak_sram, W_sub + T_s * F_sub * OX)

    sched.io_cost = total_io
    sched.sram_memory = peak_sram
    sched.latency = total_latency

    has_left = sched.left_cuts is not None
    has_right = sched.right_cuts is not None
    if not has_left and not has_right:
        sched.category = "No precomputation"
    elif has_left and not has_right:
        sched.category = "Left precomputation"
    elif not has_left and has_right:
        sched.category = "Right precomputation"
    else:
        sched.category = "Both precomputation"

    all_T = sched.right_tiles + sched.post_tiles
    if all(t == 1 for t in all_T):
        sched.batch_regime = "Per-disparity"
    elif all(t == Dmax for t in all_T):
        sched.batch_regime = "Full-batch"
    else:
        sched.batch_regime = "Tiled / Hybrid"

    if cache is not None:
        cache[sig] = (sched.io_cost, sched.sram_memory, sched.latency, sched.category, sched.batch_regime)

    return sched


# ==============================================================================
# 4. PARETO EXTRACTION (FENWICK TREE) & UNRESTRICTED DSE
# ==============================================================================
class _FenwickMin:
    """1D Fenwick tree (BIT) storing prefix minimum values for dominance checks."""

    def __init__(self, size: int):
        self.size = size
        self.tree = np.full(size + 1, np.inf, dtype=np.float64)

    def update(self, idx: int, val: float) -> None:
        i = idx + 1
        tree = self.tree
        size = self.size
        while i <= size:
            if val < tree[i]:
                tree[i] = val
            i += i & -i

    def query_min(self, idx: int) -> float:
        i = idx + 1
        tree = self.tree
        best = np.inf
        while i > 0:
            v = tree[i]
            if v < best:
                best = v
            i -= i & -i
        return best


def _pareto_3d_fenwick(
    schedules: List[UnrestrictedSchedule],
    pts: np.ndarray
) -> List[UnrestrictedSchedule]:
    """
    Exact 3D Pareto frontier extraction using sorting + coordinate compression +
    Fenwick tree prefix-minimum dominance checks (O(n log n) after sorting).
    """
    n = pts.shape[0]
    if n == 0:
        return []

    order = np.lexsort((pts[:, 2], pts[:, 1], pts[:, 0]))
    sorted_pts = pts[order]

    _, y_rank = np.unique(sorted_pts[:, 1], return_inverse=True)
    bit = _FenwickMin(int(y_rank.max()) + 1)

    pareto_indices: List[int] = []
    seen_coords = set()

    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_pts[j, 0] == sorted_pts[i, 0]:
            j += 1

        group_candidates = []
        for k in range(i, j):
            yk = int(y_rank[k])
            zk = sorted_pts[k, 2]
            min_z_prefix = bit.query_min(yk)
            if min_z_prefix <= zk:
                continue
            group_candidates.append((k, yk, zk))

        for idx_in_grp, (k, yk, zk) in enumerate(group_candidates):
            dominated_in_group = False
            for idx_other, (k2, y2, z2) in enumerate(group_candidates):
                if idx_in_grp == idx_other:
                    continue
                if y2 <= yk and z2 <= zk and (y2 < yk or z2 < zk):
                    dominated_in_group = True
                    break
            if dominated_in_group:
                continue

            orig_idx = int(order[k])
            coord = tuple(np.round(pts[orig_idx], decimals=4))
            if coord not in seen_coords:
                seen_coords.add(coord)
                pareto_indices.append(orig_idx)

        for k, yk, zk in group_candidates:
            bit.update(yk, zk)

        i = j

    return [schedules[idx] for idx in pareto_indices]


def extract_pareto_front(
    schedules: List[UnrestrictedSchedule],
    objectives: Tuple[str, ...] = ("io_cost", "sram_memory", "latency")
) -> List[UnrestrictedSchedule]:
    """
    Extracts the exact Pareto-optimal subset of schedules for any tuple of
    minimization objectives (3D via Fenwick tree; 2D via exact sweep).
    """
    if not schedules:
        return []

    pts = np.asarray(
        [[getattr(s, obj) for obj in objectives] for s in schedules],
        dtype=np.float64
    )

    if len(objectives) == 3:
        return _pareto_3d_fenwick(schedules, pts)

    order = np.lexsort((pts[:, 1], pts[:, 0]))
    best_y = np.inf
    pareto_list: List[UnrestrictedSchedule] = []
    seen_coords = set()

    for idx in order:
        y = pts[idx, 1]
        if y < best_y:
            best_y = y
            coord = tuple(np.round(pts[idx], decimals=4))
            if coord not in seen_coords:
                seen_coords.add(coord)
                pareto_list.append(schedules[int(idx)])

    return pareto_list


def generate_candidate_cuts(start_layer: int, end_layer: int, max_cuts: int = 2) -> List[List[int]]:
    """
    Generates all candidate cut-point sets strictly between start_layer and end_layer
    with at most `max_cuts` split points (e.g., [], [2], [1, 3], ...).
    """
    possible_indices = list(range(start_layer + 1, end_layer))
    cuts = [[]]
    for k in range(1, min(max_cuts, len(possible_indices)) + 1):
        for comb in itertools.combinations(possible_indices, k):
            cuts.append(list(comb))
    return cuts


def explore_design_space_v2(
    net: StereoNetwork,
    max_pre_cuts: int = 2,
    max_post_cuts: int = 2,
    max_tile_samples: int = 16,
    n_random_mutations: int = 5000,
    seed: int = 42,
    eval_cache: Optional[Dict[tuple, Tuple[float, float, float, str, str]]] = None
) -> List[UnrestrictedSchedule]:
    """
    Explores the unrestricted DIODEv2 design space in two stages:
      1. Structured sweep across precomputation modes, multi-cut pre/post splits
         (including synchronized shared-weight cuts and asymmetric cuts), and
         Pareto-dominant tile sizes T_k.
      2. Compact evolutionary mutation refinement around the intermediate 3D
         Pareto front to discover fine-grained multi-stage tile combinations.
    """
    rng = random.Random(seed)
    cache = eval_cache if eval_cache is not None else {}
    all_schedules: List[UnrestrictedSchedule] = []
    seen_sigs = set()

    dom_tiles = get_pareto_dominant_tiles(net.Dmax, max_samples=max_tile_samples)
    pre_cut_options = [None] + generate_candidate_cuts(0, net.P - 1, max_cuts=max_pre_cuts)
    post_cut_options = generate_candidate_cuts(net.P, net.Q - 1, max_cuts=max_post_cuts)
    sync_pre_cut_options = [c for c in pre_cut_options if c is not None]

    def _add_schedule(sched: UnrestrictedSchedule) -> None:
        sig = sched.signature()
        if sig in seen_sigs:
            return
        seen_sigs.add(sig)
        all_schedules.append(evaluate_schedule(net, sched, cache=cache))

    # --- STAGE 1: Structured sweep of splits and per-stage tile configurations ---
    for l_cuts in pre_cut_options:
        for r_cuts in pre_cut_options:
            num_r_stages = 0 if r_cuts is None else len(r_cuts) + 1

            if num_r_stages == 0:
                r_tile_combos = [[]]
            elif num_r_stages == 1:
                r_tile_combos = [[t] for t in dom_tiles]
            else:
                key_t = sorted(list({1, dom_tiles[len(dom_tiles) // 2], net.Dmax}))
                r_tile_combos = [list(c) for c in itertools.product(key_t, repeat=num_r_stages)]

            for p_cuts in post_cut_options:
                num_p_stages = len(p_cuts) + 1

                if num_p_stages == 1:
                    p_tile_combos = [[t] for t in dom_tiles]
                elif num_p_stages == 2:
                    sub_t = get_pareto_dominant_tiles(net.Dmax, max_samples=10)
                    p_tile_combos = [[t1, t2] for t1 in sub_t for t2 in sub_t]
                else:
                    sub_t = get_pareto_dominant_tiles(net.Dmax, max_samples=5)
                    p_tile_combos = [list(c) for c in itertools.product(sub_t, repeat=num_p_stages)]

                for r_tiles in r_tile_combos:
                    for p_tiles in p_tile_combos:
                        _add_schedule(
                            UnrestrictedSchedule(
                                left_cuts=l_cuts,
                                right_cuts=r_cuts,
                                right_tiles=r_tiles,
                                post_cuts=p_cuts,
                                post_tiles=p_tiles,
                                weight_stationary=True
                            )
                        )

    # --- STAGE 2: Compact mutation refinement around the current 3D Pareto front ---
    full_dom_tiles = get_pareto_dominant_tiles(net.Dmax, max_samples=None)
    current_pareto = extract_pareto_front(all_schedules, ("io_cost", "sram_memory", "latency"))
    if not current_pareto:
        return all_schedules

    for _ in range(n_random_mutations):
        parent = rng.choice(current_pareto)
        new_l = list(parent.left_cuts) if parent.left_cuts is not None else None
        new_r = list(parent.right_cuts) if parent.right_cuts is not None else None
        new_r_tiles = list(parent.right_tiles)
        new_p = list(parent.post_cuts)
        new_p_tiles = list(parent.post_tiles)

        mutation = rng.choice(["r_tile", "p_tile", "p_cut", "r_cut", "l_cut", "sync_pre_cut"])
        if mutation == "r_tile" and new_r_tiles:
            idx = rng.randrange(len(new_r_tiles))
            new_r_tiles[idx] = rng.choice(full_dom_tiles)
        elif mutation == "p_tile" and new_p_tiles:
            idx = rng.randrange(len(new_p_tiles))
            new_p_tiles[idx] = rng.choice(full_dom_tiles)
        elif mutation == "p_cut" and (net.Q - 1 - net.P) > 1:
            new_p = rng.choice(post_cut_options)
            new_p_tiles = [rng.choice(full_dom_tiles) for _ in range(len(new_p) + 1)]
        elif mutation == "r_cut":
            new_r = rng.choice(pre_cut_options)
            new_r_tiles = [] if new_r is None else [rng.choice(full_dom_tiles) for _ in range(len(new_r) + 1)]
        elif mutation == "l_cut":
            new_l = rng.choice(pre_cut_options)
        elif mutation == "sync_pre_cut" and sync_pre_cut_options:
            shared_c = rng.choice(sync_pre_cut_options)
            new_l = list(shared_c)
            new_r = list(shared_c)
            new_r_tiles = [rng.choice(full_dom_tiles) for _ in range(len(shared_c) + 1)]

        _add_schedule(
            UnrestrictedSchedule(
                left_cuts=new_l,
                right_cuts=new_r,
                right_tiles=new_r_tiles,
                post_cuts=new_p,
                post_tiles=new_p_tiles,
                weight_stationary=True
            )
        )

    return all_schedules


def evaluate_diode_v1_baseline(
    net: StereoNetwork,
    eval_cache: Optional[Dict[tuple, Tuple[float, float, float, str, str]]] = None
) -> List[UnrestrictedSchedule]:
    """
    Evaluates the restricted DIODEv1 schedule set (split only at layer P,
    full-batch precomputation, and a single global tile size T) for comparison.
    """
    v1_schedules = []
    dom_tiles = get_pareto_dominant_tiles(net.Dmax, max_samples=None)

    for t in dom_tiles:
        v1_schedules.append(evaluate_schedule(net, UnrestrictedSchedule(None, None, [], [], [t], False), cache=eval_cache))
        v1_schedules.append(evaluate_schedule(net, UnrestrictedSchedule([], None, [], [], [t], False), cache=eval_cache))
        v1_schedules.append(evaluate_schedule(net, UnrestrictedSchedule(None, [], [net.Dmax], [], [t], False), cache=eval_cache))
        v1_schedules.append(evaluate_schedule(net, UnrestrictedSchedule([], [], [net.Dmax], [], [t], False), cache=eval_cache))

    return v1_schedules


# ==============================================================================
# 4B. QUANTITATIVE PARETO COMPARISON (TERMINAL REPORTING)
# ==============================================================================
def print_pareto_comparison(
    pareto_v2_3d: List[UnrestrictedSchedule],
    pareto_v1_3d: List[UnrestrictedSchedule]
) -> None:
    """
    Prints quantitative differences between the 3D Pareto fronts of DIODEv2 and
    DIODEv1 using the lowest (minimum) value per metric (positive % = lower
    cost in v2) and the dominance share of v1 baseline points.
    """
    print(f"Pareto front sizes (3D): DIODEv2 = {len(pareto_v2_3d)} | DIODEv1 = {len(pareto_v1_3d)}")
    if not pareto_v2_3d or not pareto_v1_3d:
        print("  Comparison skipped: empty Pareto front.")
        return

    metrics = [
        ("io_cost", "IO"),
        ("sram_memory", "Memory"),
        ("latency", "Latency"),
    ]

    for attr, label in metrics:
        v2_min = min(float(getattr(s, attr)) for s in pareto_v2_3d)
        v1_min = min(float(getattr(s, attr)) for s in pareto_v1_3d)

        gain_pct = ((v1_min - v2_min) / v1_min * 100.0) if v1_min > 0 else 0.0
        ratio = (v1_min / v2_min) if v2_min > 0 else float("inf")

        print(
            f"  {label:7s} | lowest: v2={v2_min:.3e} vs v1={v1_min:.3e} "
            f"=> gain={gain_pct:+.2f}% ({ratio:.2f}x)"
        )

    pts_v2 = np.asarray([[s.io_cost, s.sram_memory, s.latency] for s in pareto_v2_3d], dtype=np.float64)
    pts_v1 = np.asarray([[s.io_cost, s.sram_memory, s.latency] for s in pareto_v1_3d], dtype=np.float64)

    dominated_v1 = 0
    for p1 in pts_v1:
        if np.any(np.all(pts_v2 <= p1, axis=1) & np.any(pts_v2 < p1, axis=1)):
            dominated_v1 += 1

    dom_pct = dominated_v1 / len(pts_v1) * 100.0
    print(f"  DIODEv1 Pareto points strictly dominated by DIODEv2: {dominated_v1}/{len(pts_v1)} ({dom_pct:.1f}%)")


# ==============================================================================
# 5. VISUALIZATION ENGINE (3D: DIODEv2 only | 2D: DIODEv2 + light-grey v1 bg)
# ==============================================================================
def plot_diode_v2_results(
    schedules_v2: List[UnrestrictedSchedule],
    schedules_v1: Optional[List[UnrestrictedSchedule]],
    filename_prefix: str,
    pareto_v2: Optional[Dict[Tuple[str, ...], List[UnrestrictedSchedule]]] = None
):
    """
    Generates:
      - <prefix>_3Dpareto.png: DIODEv2 3D Pareto frontier only.
      - <prefix>_2Dpareto.png: DIODEv2 2D Pareto projections with DIODEv1
        reference curves in light grey in the background.
    """
    color_map = {
        "No precomputation": "red",
        "Left precomputation": "green",
        "Right precomputation": "blue",
        "Both precomputation": "black"
    }
    marker_map = {
        "Per-disparity": "x",
        "Full-batch": "^",
        "Tiled / Hybrid": "o"
    }

    obj_3d = ("io_cost", "sram_memory", "latency")
    obj_io_mem = ("io_cost", "sram_memory")
    obj_mem_lat = ("sram_memory", "latency")
    obj_io_lat = ("io_cost", "latency")

    if pareto_v2 is None:
        pareto_3d = extract_pareto_front(schedules_v2, obj_3d)
        pareto_io_mem = extract_pareto_front(schedules_v2, obj_io_mem)
        pareto_mem_lat = extract_pareto_front(schedules_v2, obj_mem_lat)
        pareto_io_lat = extract_pareto_front(schedules_v2, obj_io_lat)
    else:
        pareto_3d = pareto_v2[obj_3d]
        pareto_io_mem = pareto_v2[obj_io_mem]
        pareto_mem_lat = pareto_v2[obj_mem_lat]
        pareto_io_lat = pareto_v2[obj_io_lat]

    # ==========================================================================
    # FIGURE 1: 3D Pareto Optimalities Plot (DIODEv2 only)
    # ==========================================================================
    fig1 = plt.figure(figsize=(11.5, 12))
    ax1 = fig1.add_subplot(projection='3d')

    for s in pareto_3d:
        col = color_map.get(s.category, "gray")
        mrk = marker_map.get(s.batch_regime, "o")
        msize = 220 if mrk in ["x", "^"] else 55
        ax1.scatter(s.io_cost, s.sram_memory, s.latency, c=col, marker=mrk, s=msize, alpha=0.85)

    ax1.set_xlabel('IO', labelpad=12)
    ax1.set_ylabel('Memory', labelpad=12)
    ax1.set_zlabel('Latency', labelpad=8)

    # Zorg dat de z-as ticks en label binnen de rechter marge blijven
    ax1.tick_params(axis='z', pad=4)
    ax1.set_position([0.04, 0.30, 0.68, 0.62])

    legend_handles_3d = [
        mlines.Line2D([], [], color='red', marker='o', linestyle='None', markersize=14, label='No precomputation'),
        mlines.Line2D([], [], color='green', marker='o', linestyle='None', markersize=14, label='Left precomputation'),
        mlines.Line2D([], [], color='blue', marker='o', linestyle='None', markersize=14, label='Right precomputation'),
        mlines.Line2D([], [], color='black', marker='o', linestyle='None', markersize=14, label='Both precomputation'),
        mlines.Line2D([], [], color='gray', marker='x', linestyle='None', markersize=14, label='Per-disparity'),
        mlines.Line2D([], [], color='gray', marker='^', linestyle='None', markersize=14, label='Full-batch'),
        mlines.Line2D([], [], color='gray', marker='o', linestyle='None', markersize=14, label='Tiled / Hybrid'),
    ]
    leg1 = fig1.legend(
        handles=legend_handles_3d,
        loc='lower center',
        bbox_to_anchor=(0.5, 0.03),
        ncol=2,
        frameon=True
    )

    fig1.savefig(
        f"{filename_prefix}_3Dpareto.png",
        dpi=150,
        bbox_inches='tight',
        pad_inches=0.45,
        bbox_extra_artists=[leg1, ax1.xaxis.label, ax1.yaxis.label, ax1.zaxis.label]
    )
    plt.close(fig1)

    # ==========================================================================
    # FIGURE 2: 2D Projections (DIODEv2 foreground + DIODEv1 light-grey bg)
    # ==========================================================================
    fig2, axes = plt.subplots(2, 2, figsize=(14, 12))

    def _plot_2d_panel(ax, front_v2, front_v1, x_attr, y_attr, x_lbl, y_lbl, title, log_x=False, log_y=False):
        if front_v1:
            v1_sorted = sorted(front_v1, key=lambda s: (getattr(s, x_attr), getattr(s, y_attr)))
            xs = [getattr(s, x_attr) for s in v1_sorted]
            ys = [getattr(s, y_attr) for s in v1_sorted]
            ax.plot(
                xs, ys,
                linestyle="--", linewidth=1.4, color="#A8A8A8", alpha=0.85, zorder=1
            )
            ax.scatter(
                xs, ys,
                c="#B0B0B0",
                edgecolors="#8E8E8E",
                linewidths=0.9,
                marker="o",
                s=145,
                alpha=0.65,
                zorder=2
            )

        for s in front_v2:
            col = color_map.get(s.category, "gray")
            mrk = marker_map.get(s.batch_regime, "o")
            msize = 220 if mrk in ["x", "^"] else 65
            ax.scatter(
                getattr(s, x_attr), getattr(s, y_attr),
                c=col, marker=mrk, s=msize, alpha=0.95, zorder=4
            )

        ax.set_xlabel(x_lbl)
        ax.set_ylabel(y_lbl)
        if log_x:
            ax.set_xscale('log')
        if log_y:
            ax.set_yscale('log')
        ax.set_title(title)
        ax.grid(True, which="both", linestyle="--", alpha=0.3)

    v1_io_mem = extract_pareto_front(schedules_v1, obj_io_mem) if schedules_v1 else None
    v1_mem_lat = extract_pareto_front(schedules_v1, obj_mem_lat) if schedules_v1 else None
    v1_io_lat = extract_pareto_front(schedules_v1, obj_io_lat) if schedules_v1 else None

    _plot_2d_panel(axes[0, 0], pareto_io_mem, v1_io_mem, "io_cost", "sram_memory", "IO", "Memory", "IO vs Memory", log_x=True, log_y=True)
    _plot_2d_panel(axes[0, 1], pareto_mem_lat, v1_mem_lat, "sram_memory", "latency", "Memory", "Latency", "Memory vs Latency")
    _plot_2d_panel(axes[1, 0], pareto_io_lat, v1_io_lat, "io_cost", "latency", "IO", "Latency", "IO vs Latency")

    legend_handles_2d = legend_handles_3d + [
        mlines.Line2D(
            [], [], color='#B0B0B0', marker='o', markeredgecolor='#8E8E8E',
            linestyle='--', linewidth=1.4, markersize=13, alpha=0.8, label='DIODEv1 Pareto (bg)'
        ),
    ]
    axes[1, 1].axis('off')
    axes[1, 1].legend(handles=legend_handles_2d, loc='center', frameon=True, fontsize=16)

    plt.tight_layout()
    fig2.savefig(f"{filename_prefix}_2Dpareto.png", dpi=150, bbox_inches='tight')
    plt.close(fig2)


# ==============================================================================
# 6. ENTRY POINT & CASE STUDIES (Mirrors the DIODEv1 experiments)
# ==============================================================================
def DIODEv2(
    listC: List[int],
    listF: List[int],
    P: int,
    Q: int,
    OX: int,
    OY: int,
    r: float,
    w: float,
    N: int,
    Dmax: int,
    filename: str,
    max_pre_cuts: int = 2,
    max_post_cuts: int = 2,
    include_weight_io: bool = False,
    n_random_mutations: int = 1500
) -> List[UnrestrictedSchedule]:
    """
    Main entry point for DIODEv2.
    Runs unrestricted design space exploration with explicit shared-weight
    exploitation, prints quantitative v2-vs-v1 Pareto comparisons and novel
    schedules, and exports the 3D and 2D Pareto figures for DIODEv2.
    """
    net = StereoNetwork(
        listC=listC, listF=listF, P=P, Q=Q, OX=OX, OY=OY,
        r=r, w=w, N=N, Dmax=Dmax, include_weight_io=include_weight_io
    )

    print(f"\n{'='*80}")
    print(f"DIODEv2 Run: {filename} (P={P}, Q={Q}, OX={OX}, OY={OY}, Dmax={Dmax}, weight_io={include_weight_io})")
    print(f"{'='*80}")

    eval_cache: Dict[tuple, Tuple[float, float, float, str, str]] = {}

    schedules_v2 = explore_design_space_v2(
        net,
        max_pre_cuts=max_pre_cuts,
        max_post_cuts=max_post_cuts,
        n_random_mutations=n_random_mutations,
        eval_cache=eval_cache
    )
    schedules_v1 = evaluate_diode_v1_baseline(net, eval_cache=eval_cache)

    obj_3d = ("io_cost", "sram_memory", "latency")
    obj_io_mem = ("io_cost", "sram_memory")
    obj_mem_lat = ("sram_memory", "latency")
    obj_io_lat = ("io_cost", "latency")

    pareto_cache = {
        obj_3d: extract_pareto_front(schedules_v2, obj_3d),
        obj_io_mem: extract_pareto_front(schedules_v2, obj_io_mem),
        obj_mem_lat: extract_pareto_front(schedules_v2, obj_mem_lat),
        obj_io_lat: extract_pareto_front(schedules_v2, obj_io_lat),
    }
    pareto_3d = pareto_cache[obj_3d]
    pareto_v1_3d = extract_pareto_front(schedules_v1, obj_3d)

    print(f"Evaluated schedules: {len(schedules_v2)} | 3D Pareto-optimal points: {len(pareto_3d)}")
    print_pareto_comparison(pareto_3d, pareto_v1_3d)

    novel_schedules = [
        s for s in pareto_3d
        if (s.left_cuts not in (None, []))
        or (s.right_cuts not in (None, []))
        or (len(s.post_cuts) > 0)
        or (len(set(s.right_tiles + s.post_tiles)) > 1)
    ]
    print(f"Pareto points unlocked by DIODEv2 (arbitrary splits / heterogeneous T_k): {len(novel_schedules)}")
    for s in novel_schedules[:5]:
        print("  ->", s.describe())

    plot_diode_v2_results(schedules_v2, schedules_v1, filename, pareto_v2=pareto_cache)
    return pareto_3d


if __name__ == "__main__":
    # 1. AccurateZbontar case study on KITTI (Dmax = 228)
    listC_zbontar = [1, 32, 32, 200, 200, 400, 300, 300, 300, 2]
    listF_zbontar = [5, 5, 1, 1, 0, 1, 1, 1, 1, 0]
    DIODEv2(listC_zbontar, listF_zbontar, P=5, Q=10, OX=1014, OY=375, r=1, w=1, N=32, Dmax=228,
            filename="KITTIAccurateZbontar_v2")

    # 2. Disparity range sweep: Dmax = 10 and Dmax = 3000
    DIODEv2(listC_zbontar, listF_zbontar, P=5, Q=10, OX=1014, OY=375, r=1, w=1, N=32, Dmax=10,
            filename="D10_v2")
    DIODEv2(listC_zbontar, listF_zbontar, P=5, Q=10, OX=1014, OY=375, r=1, w=1, N=32, Dmax=3000,
            filename="D3000_v2")

    # 3. Layer depth distribution before vs. after merge
    listC_layers = [1, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 2]
    listF_before = [3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 0, 3, 3, 0]
    DIODEv2(listC_layers, listF_before, P=11, Q=14, OX=1014, OY=375, r=1, w=1, N=32, Dmax=228,
            filename="muchlayersbeforemerge_v2")

    listF_after = [3, 3, 0, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 0]
    DIODEv2(listC_layers, listF_after, P=3, Q=14, OX=1014, OY=375, r=1, w=1, N=32, Dmax=228,
            filename="muchlayersaftermerge_v2")