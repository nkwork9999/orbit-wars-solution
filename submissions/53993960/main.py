# Modified Producer-based planner for Kaggle Orbit Wars. See ../../NOTICE.md.
# Upstream: Slawek Biel, The Producer agent (Apache-2.0).
from __future__ import annotations

import dataclasses
import ctypes
import importlib
import math
import os
import sys
from dataclasses import dataclass, replace

try:
    _HERE = os.path.dirname(os.path.abspath(__file__))
except NameError:
    _HERE = os.getcwd()
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import torch
from torch import Tensor

try:
    import numpy as np
except Exception:
    np = None

try:
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass

from orbit_lite.geometry import fleet_speed
from orbit_lite.intercept_aim import intercept_angle
from orbit_lite.movement import MovementConfig, PlanetMovement
from orbit_lite.movement_step import (
    LaunchEntries,
    apply_private_planned_launches,
    concat_launch_entries,
    disambiguate_duplicate_launches,
    ensure_planet_movement,
    infer_planned_launches_from_entries,
)
from orbit_lite.obs import parse_obs
from orbit_lite.distance_cache import build_distance_cache
from orbit_lite.planner_core import (
    _candidate_indices,
    _empty_entries,
    _greedy_select,
    _plan_regroup,
    build_target_shortlist,
    capture_floor,
    empty_action_row,
    entries_to_sparse_payload,
    largest_initial_player_count,
    make_launch_set,
    reachable_mask,
    reinforcement_timing_factor,
    safe_drain,
    score_candidates,
)
from orbit_lite.adapter import sparse_action_row_to_moves
from orbit_lite.constants import (
    COMET_EVENTS,
    COMETS_PER_EVENT,
    COMET_PATH_MAX,
    DEFAULT_EPISODE_STEPS,
    F_MAX,
    P_MAX,
)

TOTAL_STEPS = 500


def _motion_metric_read(obs, key, default=None):
    if isinstance(obs, dict):
        return obs.get(key, default)
    return getattr(obs, key, default)


def measure_planet_motion_counts(
    obs,
    *,
    use_initial_planets=True,
    exclude_comets=True,
    center_x=50.0,
    center_y=50.0,
    rotation_limit=50.0,
):
    planets = None
    if use_initial_planets:
        planets = _motion_metric_read(obs, "initial_planets", None)
    if planets is None:
        planets = _motion_metric_read(obs, "planets", []) or []

    comet_ids = set()
    if exclude_comets:
        for pid in _motion_metric_read(obs, "comet_planet_ids", []) or []:
            try:
                ipid = int(pid)
            except (TypeError, ValueError):
                continue
            if ipid >= 0:
                comet_ids.add(ipid)

    total = 0
    moving = 0
    static = 0
    for row in planets:
        if len(row) < 5:
            continue
        planet_id = int(row[0])
        if planet_id < 0 or planet_id in comet_ids:
            continue
        x = float(row[2])
        y = float(row[3])
        radius = float(row[4])
        orbital_radius = math.hypot(x - center_x, y - center_y)
        is_moving = (orbital_radius + radius) < rotation_limit and orbital_radius > 0.5
        total += 1
        if is_moving:
            moving += 1
        else:
            static += 1
    return {
        "total_planets": total,
        "moving_planets": moving,
        "static_planets": static,
        "moving_fraction": moving / total if total else 0.0,
        "static_fraction": static / total if total else 0.0,
    }


_RUST_FUSED_FN = None
_RUST_PRESSURE_FN = None
_RUST_INTERCEPT_FN = None
_PY_RUST_CORE = None


def _init_py_rust_core():
    global _PY_RUST_CORE
    if _PY_RUST_CORE is not None:
        return _PY_RUST_CORE
    extra = os.environ.get("ORBITWARS_RUST_CORE_PATH")
    if extra and extra not in sys.path:
        sys.path.insert(0, extra)
    try:
        _PY_RUST_CORE = importlib.import_module("orbitwars_rust_core")
    except Exception as e:
        if os.environ.get("ORBITWARS_RUST_DEBUG", "0") == "1":
            print("py rust core fallback:", repr(e), file=sys.stderr)
        return None
    return _PY_RUST_CORE


def _init_rust_fused():
    global _RUST_FUSED_FN
    if _RUST_FUSED_FN is not None:
        return _RUST_FUSED_FN
    if np is None:
        return None
    lib_path = os.environ.get(
        "ORBITWARS_RUST_SPEED_LIB",
        "/private/tmp/orbitwars_rust_speed/target/release/liborbitwars_rust_speed.dylib",
    )
    if not os.path.exists(lib_path):
        return None
    try:
        lib = ctypes.CDLL(lib_path)
        fn = lib.orbit_fused_plan_f32
        fn.argtypes = [
            ctypes.c_size_t, ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_float),
            ctypes.c_int64,
            ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t,
            ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
            ctypes.c_float, ctypes.c_float,
            ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_uint8),
        ]
        fn.restype = ctypes.c_size_t
    except Exception as e:
        if os.environ.get("ORBITWARS_RUST_DEBUG", "0") == "1":
            print("rust intercept fallback:", repr(e), file=sys.stderr)
        return None
    _RUST_FUSED_FN = fn
    return fn


def _init_rust_pressure():
    global _RUST_PRESSURE_FN
    if _RUST_PRESSURE_FN is not None:
        return _RUST_PRESSURE_FN
    if np is None or os.environ.get("ORBITWARS_RUST_PRESSURE", "0") != "1":
        return None
    lib_path = os.environ.get(
        "ORBITWARS_RUST_SPEED_LIB",
        "/private/tmp/orbitwars_rust_speed/target/release/liborbitwars_rust_speed.dylib",
    )
    if not os.path.exists(lib_path):
        return None
    try:
        lib = ctypes.CDLL(lib_path)
        fn = lib.orbit_enemy_pressure_owner_i64_f32
        fn.argtypes = [
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_int64,
            ctypes.c_float,
            ctypes.POINTER(ctypes.c_float),
        ]
        fn.restype = None
    except Exception as e:
        if os.environ.get("ORBITWARS_RUST_DEBUG", "0") == "1":
            print("rust intercept fallback:", repr(e), file=sys.stderr)
        return None
    _RUST_PRESSURE_FN = fn
    return fn


def _init_rust_intercept():
    global _RUST_INTERCEPT_FN
    if _RUST_INTERCEPT_FN is not None:
        return _RUST_INTERCEPT_FN
    if np is None:
        return None
    lib_path = os.environ.get(
        "ORBITWARS_RUST_SPEED_LIB",
        "/private/tmp/orbitwars_rust_speed/target/release/liborbitwars_rust_speed.dylib",
    )
    if not os.path.exists(lib_path):
        return None
    try:
        lib = ctypes.CDLL(lib_path)
        fn = lib.orbit_intercept_angle_f32
        fn.argtypes = [
            ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_uint8),
        ]
        fn.restype = None
    except Exception as e:
        if os.environ.get("ORBITWARS_RUST_DEBUG", "0") == "1":
            print("rust intercept fallback:", repr(e), file=sys.stderr)
        return None
    _RUST_INTERCEPT_FN = fn
    return fn


def _rust_intercept_angle_same(
    movement: PlanetMovement,
    source_slots: Tensor,
    target_slots: Tensor,
    fleet_sizes: Tensor,
    *,
    active: Tensor | None = None,
):
    fn = _init_rust_intercept()
    if fn is None or movement.device.type != "cpu":
        return None
    try:
        dev = movement.device
        dt = movement.dtype
        src, tgt, ships = torch.broadcast_tensors(
            source_slots.to(device=dev),
            target_slots.to(device=dev),
            fleet_sizes.to(device=dev, dtype=dt),
        )
        shape = src.shape
        src_np = np.ascontiguousarray(src.long().reshape(-1).detach().numpy(), dtype=np.int64)
        tgt_np = np.ascontiguousarray(tgt.long().reshape(-1).detach().numpy(), dtype=np.int64)
        ships_np = np.ascontiguousarray(ships.reshape(-1).detach().numpy(), dtype=np.float32)
        if active is None:
            active_t = torch.ones(shape, dtype=torch.bool, device=dev)
        else:
            active_t = active.broadcast_to(shape).to(torch.bool)
        active_np = np.ascontiguousarray(active_t.reshape(-1).to(torch.uint8).detach().numpy(), dtype=np.uint8)
        M = int(src_np.shape[0])
        H = int(movement.movement_horizon)
        P = int(movement.P)
        x_np = np.ascontiguousarray(movement.x[: H + 1].detach().numpy(), dtype=np.float32)
        y_np = np.ascontiguousarray(movement.y[: H + 1].detach().numpy(), dtype=np.float32)
        radii_np = np.ascontiguousarray(movement.radii.detach().numpy(), dtype=np.float32)
        alive_np = np.ascontiguousarray(movement.alive_at(0).to(torch.uint8).detach().numpy(), dtype=np.uint8)
        out_angle = np.zeros(M, dtype=np.float32)
        out_eta = np.full(M, np.inf, dtype=np.float32)
        out_viable = np.zeros(M, dtype=np.uint8)
        fn(
            ctypes.c_size_t(P), ctypes.c_size_t(H), ctypes.c_size_t(M),
            x_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            y_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            radii_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            alive_np.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            src_np.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            tgt_np.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            ships_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            active_np.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            out_angle.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            out_eta.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            out_viable.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        )
        return {
            "angle": torch.from_numpy(out_angle).to(device=dev, dtype=dt).reshape(shape),
            "eta": torch.from_numpy(out_eta).to(device=dev, dtype=dt).reshape(shape),
            "viable": torch.from_numpy(out_viable.astype(np.bool_)).to(device=dev).reshape(shape),
        }
    except Exception:
        return None


def _rust_enemy_pressure_same(
    *,
    obs,
    cache,
    horizon: float,
    player_id: int,
):
    if (
        np is None
        or obs.device.type != "cpu"
        or os.environ.get("ORBITWARS_RUST_PRESSURE", "0") != "1"
    ):
        return None
    try:
        P = int(obs.P)
        if P == 0:
            return torch.zeros(P, dtype=obs.ships.dtype, device=obs.device)
        d0_np = cache.cross_dist[0].detach().contiguous().numpy().astype(np.float32, copy=False)
        ships_np = obs.ships.detach().contiguous().numpy().astype(np.float32, copy=False)
        owner_np = obs.owner_abs.detach().contiguous().numpy().astype(np.int64, copy=False)
        alive_np = obs.alive.to(torch.uint8).detach().contiguous().numpy()
        core = _init_py_rust_core()
        if core is not None:
            out_py = core.enemy_pressure_i64(
                d0_np, ships_np, owner_np, alive_np, int(player_id), float(horizon)
            )
            return torch.from_numpy(np.asarray(out_py, dtype=np.float32)).to(
                device=obs.device, dtype=obs.ships.dtype
            )
        fn = _init_rust_pressure()
        if fn is None:
            return None
        out_np = np.zeros(P, dtype=np.float32)
        fn(
            ctypes.c_size_t(P),
            d0_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ships_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            owner_np.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            alive_np.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            ctypes.c_int64(int(player_id)),
            ctypes.c_float(float(horizon)),
            out_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        return torch.from_numpy(out_np).to(device=obs.device, dtype=obs.ships.dtype)
    except Exception:
        return None


def _rust_fused_offense_entries(
    *,
    movement: PlanetMovement,
    obs,
    garrison_status,
    config: "ProducerLiteConfig",
):
    fn = _init_rust_fused()
    if fn is None or movement.device.type != "cpu":
        return None
    try:
        H = min(
            int(config.horizon),
            int(movement.movement_horizon),
            int(garrison_status.ships.shape[-1]) - 1,
        )
        if H <= 0:
            return _empty_entries(obs.device, obs.ships.dtype)
        P = int(obs.P)
        W = max(1, int(config.max_waves_per_turn))

        x_np = movement.x[: H + 1].detach().contiguous().numpy().astype(np.float32, copy=False)
        y_np = movement.y[: H + 1].detach().contiguous().numpy().astype(np.float32, copy=False)
        alive_np = movement.alive_by_step[: H + 1].to(torch.uint8).detach().contiguous().numpy()
        owner_np = obs.owner_abs.detach().contiguous().numpy().astype(np.int64, copy=False)
        ships_np = obs.ships.detach().contiguous().numpy().astype(np.float32, copy=False)
        prod_np = movement.planet_prod.detach().contiguous().numpy().astype(np.float32, copy=False)
        g_owner_np = garrison_status.owner[:, : H + 1].detach().contiguous().numpy().astype(np.int64, copy=False)
        g_ships_np = garrison_status.ships[:, : H + 1].detach().contiguous().numpy().astype(np.float32, copy=False)

        out_src = np.full(W, -1, dtype=np.int64)
        out_tgt = np.full(W, -1, dtype=np.int64)
        out_ship = np.zeros(W, dtype=np.float32)
        out_angle = np.zeros(W, dtype=np.float32)
        out_eta = np.ones(W, dtype=np.float32)
        out_valid = np.zeros(W, dtype=np.uint8)

        fn(
            ctypes.c_size_t(P), ctypes.c_size_t(H),
            x_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            y_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            alive_np.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            owner_np.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            ships_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            prod_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            g_owner_np.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            g_ships_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.c_int64(int(obs.player_id)),
            ctypes.c_size_t(max(1, int(config.max_sources_per_lane))),
            ctypes.c_size_t(max(1, int(config.max_offensive_targets))),
            ctypes.c_size_t(W),
            ctypes.c_float(float(config.min_ships_to_launch)),
            ctypes.c_float(float(config.roi_threshold)),
            ctypes.c_float(float(config.reinforce_size_beta)),
            ctypes.c_float(float(config.reinforce_eta_free)),
            ctypes.c_float(float(config.reinforce_eta_scale)),
            ctypes.c_float(float(config.geometry_weight)),
            out_src.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            out_tgt.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            out_ship.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            out_angle.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            out_eta.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            out_valid.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        )
        device = obs.device
        dtype = obs.ships.dtype
        return LaunchEntries(
            source_slots=torch.from_numpy(out_src).to(device=device, dtype=torch.long),
            target_slots=torch.from_numpy(out_tgt).to(device=device, dtype=torch.long),
            ships=torch.from_numpy(out_ship).to(device=device, dtype=dtype),
            angle=torch.from_numpy(out_angle).to(device=device, dtype=dtype),
            eta=torch.from_numpy(out_eta).to(device=device, dtype=dtype),
            valid=torch.from_numpy(out_valid.astype(np.bool_)).to(device=device),
        )
    except Exception:
        return None


def _infer_player_count_from_obs_fast(planets, fleets, player_id: int) -> int:
    owners = [int(player_id)]
    for row in planets:
        if len(row) >= 2 and int(row[0]) >= 0 and int(row[1]) >= 0:
            owners.append(int(row[1]))
    for row in fleets:
        if len(row) >= 2 and int(row[0]) >= 0 and int(row[1]) >= 0:
            owners.append(int(row[1]))
    return 4 if max(owners, default=0) >= 2 else 2


def single_obs_to_tensor(obs, *, player_id: int, P: int = P_MAX, F: int = F_MAX, device="cpu") -> dict:
    dev = torch.device(device)
    planets_raw = obs.get("planets", [])
    initial_planets_raw = obs.get("initial_planets", planets_raw)
    fleets_raw = obs.get("fleets", [])
    comets_raw = obs.get("comets", [])
    comet_planet_ids_raw = obs.get("comet_planet_ids", [])

    planet_t = torch.zeros(P, 7, dtype=torch.float32, device=dev)
    planet_t[..., 0] = -1.0
    n_planets = min(len(planets_raw), P)
    if n_planets:
        planet_t[:n_planets] = torch.tensor(
            [row[:7] for row in planets_raw[:n_planets]], dtype=torch.float32, device=dev
        )

    initial_planet_t = torch.zeros(P, 7, dtype=torch.float32, device=dev)
    initial_planet_t[..., 0] = -1.0
    n_initial = min(len(initial_planets_raw), P)
    if n_initial:
        initial_planet_t[:n_initial] = torch.tensor(
            [row[:7] for row in initial_planets_raw[:n_initial]], dtype=torch.float32, device=dev
        )

    fleet_t = torch.zeros(F, 7, dtype=torch.float32, device=dev)
    fleet_t[..., 0] = -1.0
    fleet_t[..., 5] = -1.0
    n_fleets = min(len(fleets_raw), F)
    if n_fleets:
        fleet_t[:n_fleets] = torch.tensor(
            [row[:7] for row in fleets_raw[:n_fleets]], dtype=torch.float32, device=dev
        )

    comet_ids = torch.full((COMET_EVENTS, COMETS_PER_EVENT), -1, dtype=torch.int32, device=dev)
    comet_paths = torch.full(
        (COMET_EVENTS, COMETS_PER_EVENT, COMET_PATH_MAX, 2),
        float("nan"),
        dtype=torch.float32,
        device=dev,
    )
    comet_path_index = torch.full((COMET_EVENTS,), -1, dtype=torch.int32, device=dev)
    for group_idx, group in enumerate(comets_raw[:COMET_EVENTS]):
        comet_path_index[group_idx] = int(group.get("path_index", -1))
        group_ids = group.get("planet_ids", [])
        group_paths = group.get("paths", [])
        for comet_idx, pid in enumerate(group_ids[:COMETS_PER_EVENT]):
            comet_ids[group_idx, comet_idx] = int(pid)
        for comet_idx, path in enumerate(group_paths[:COMETS_PER_EVENT]):
            for point_idx, point in enumerate(path[:COMET_PATH_MAX]):
                comet_paths[group_idx, comet_idx, point_idx, 0] = float(point[0])
                comet_paths[group_idx, comet_idx, point_idx, 1] = float(point[1])

    comet_planet_ids = torch.full(
        (COMET_EVENTS * COMETS_PER_EVENT,),
        -1,
        dtype=torch.int32,
        device=dev,
    )
    n_comet_ids = min(len(comet_planet_ids_raw), COMET_EVENTS * COMETS_PER_EVENT)
    if n_comet_ids:
        comet_planet_ids[:n_comet_ids] = torch.tensor(
            comet_planet_ids_raw[:n_comet_ids], dtype=torch.int32, device=dev
        )

    return {
        "planets": planet_t,
        "fleets": fleet_t,
        "player": torch.tensor(player_id, dtype=torch.int32, device=dev),
        "player_count": torch.tensor(
            _infer_player_count_from_obs_fast(planets_raw, fleets_raw, player_id),
            dtype=torch.int32,
            device=dev,
        ),
        "angular_velocity": torch.tensor(float(obs.get("angular_velocity", 0.03)), dtype=torch.float32, device=dev),
        "initial_planets": initial_planet_t,
        "next_fleet_id": torch.tensor(int(obs.get("next_fleet_id", 0)), dtype=torch.int32, device=dev),
        "comets": {
            "planet_ids": comet_ids,
            "paths": comet_paths,
            "path_index": comet_path_index,
        },
        "comet_planet_ids": comet_planet_ids,
        "step": torch.tensor(int(obs.get("step", 0)), dtype=torch.int32, device=dev),
        "episode_steps": torch.tensor(
            int(obs.get("episode_steps", DEFAULT_EPISODE_STEPS)), dtype=torch.int32, device=dev
        ),
        "remainingOverageTime": torch.tensor(
            float(obs.get("remainingOverageTime", 2.0)), dtype=torch.float32, device=dev
        ),
    }


# ---------------------------------------------------------------------------
# Config – extended with dynamic knobs + defense/geometry parameters
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ProducerLiteConfig:
    horizon: int = 18
    max_sources_per_lane: int = 12
    max_offensive_targets: int = 12
    max_defensive_targets: int = 6          # ↑ from 4: defend more planets
    max_waves_per_turn: int = 6
    roi_threshold: float = 1.35             # ↓ from 1.40: slightly more aggressive
    min_ships_to_launch: float = 4.0
    reinforce_size_beta: float = 2.2
    reinforce_eta_free: float = 3.0
    reinforce_eta_scale: float = 12.0
    enable_regroup: bool = True
    max_regroup_time: float = 7.0
    regroup_pressure_delta_min: float = 0.20  # ↓ from 0.25: merge sooner
    max_regroup_sources_per_lane: int = 6
    max_regroup_targets_per_source: int = 7
    regroup_pressure_norm: str = "none"
    regroup_time_penalty_weight: float = 1e-3
    # Dynamic scaling
    min_roi: float = 1.05                   # ↓ from 1.10: push harder when behind
    max_roi: float = 1.45
    horizon_min: int = 8
    horizon_max: int = 24                   # ↑ from 22: plan further ahead
    beta_min: float = 1.2
    beta_max: float = 3.5
    # NEW: Proactive defense parameters
    defense_threat_horizon: float = 14.0    # How far to look for inbound threats
    defense_min_intercept_margin: float = 1.05  # We need 5% more ships to bother defending
    defense_max_waves: int = 3              # Max defense waves per turn
    # NEW: Orbital geometry source scoring
    geometry_weight: float = 0.35          # How much centrality matters in source selection
    # NEW: Production snowball – early-game neutral rush
    prod_rush_steps: int = 120             # Rush high-prod neutrals in first N steps
    prod_rush_top_k: int = 3              # Number of top-prod neutral targets to prioritize
    prod_rush_roi_discount: float = 0.80  # Accept lower ROI for high-prod neutrals early

    # Added local search scoring toggles. Defaults keep the LB-best behavior.
    target_risk_enabled: bool = False
    target_risk_alpha: float = 0.14
    target_risk_min: float = 0.90
    target_risk_max: float = 1.14
    weakpoint_enabled: bool = False
    weakpoint_pressure_quantile: float = 0.40
    weakpoint_max_boost: float = 0.10
    timing_peak_enabled: bool = False
    timing_peak_steps_min: int = 50
    timing_peak_alpha: float = 0.08
    timing_peak_horizon: int = 14
    rotating_window_enabled: bool = False
    rotating_window_alpha: float = 0.10
    rotating_window_eta_ref: float = 7.0
    whole_support_enabled: bool = False
    whole_support_alpha: float = 0.08
    eta_support_diff_enabled: bool = False
    eta_support_alpha: float = 0.0
    eta_support_scale: float = 45.0
    eta_support_horizon: int = 14
    eta_support_min_mult: float = 0.90
    eta_support_max_mult: float = 1.10
    big_chain_enabled: bool = False
    big_chain_steps_min: int = 75
    big_chain_ship_min: float = 95.0
    big_chain_alpha: float = 0.10
    big_chain_radius: float = 34.0
    big_chain_neutral_penalty: float = 0.82
    overmatch_neutral_enabled: bool = False
    overmatch_steps_min: int = 70
    overmatch_enemy_alpha: float = 0.10
    avoid_big_neutral_ship_min: float = 95.0
    avoid_big_neutral_penalty: float = 0.82
    opportunity_enabled: bool = False
    opportunity_steps: int = 130
    opportunity_alpha: float = 0.10
    opportunity_need_margin: float = 1.03
    static_trap_enabled: bool = False
    static_trap_alpha: float = 0.11
    static_trap_static_threshold: float = 0.56
    static_trap_max_step: int = 210
    static_trap_penalty_min: float = 0.84
    moving_frontier_enabled: bool = False
    moving_frontier_alpha: float = 0.055
    moving_frontier_static_threshold: float = 0.50
    moving_frontier_max_step: int = 260
    idle_far_source_enabled: bool = False
    idle_far_source_alpha: float = 0.075
    idle_far_source_score_alpha: float = 0.10
    avoid_overfire_enabled: bool = False
    avoid_overfire_alpha: float = 0.05
    river_trap_enabled: bool = False
    river_trap_alpha: float = 0.050
    river_trap_eta_max: float = 12.0
    river_trap_min_commit_frac: float = 0.16
    river_trap_min_fleet_ships: float = 5.0
    river_trap_step_min: int = 55
    river_trap_step_max: int = 240
    river_trap_max_send_frac: float = 0.58
    river_target_enabled: bool = False
    river_target_max_extra: int = 2


# ---------------------------------------------------------------------------
# Strength proxy with production weight (unchanged)
# ---------------------------------------------------------------------------

def _owner_strength(obs, prod: Tensor, player_count: int) -> Tensor:
    dtype = prod.dtype
    device = prod.device
    strength = torch.zeros(int(player_count), dtype=dtype, device=device)
    owner = obs.owner_abs.to(device=device)
    alive = obs.alive.to(device=device)
    ships = obs.ships.to(device=device, dtype=dtype)
    prod_v = prod.to(device=device, dtype=dtype)
    for oid in range(int(player_count)):
        mask = alive & (owner == oid)
        if bool(mask.any()):
            strength[oid] = prod_v[mask].sum() + 0.025 * ships[mask].sum()
    return strength


def _apply_avoid_overfire_v1(
    *,
    score: Tensor,
    obs,
    garrison_status,
    target_idx: Tensor,
    cand_tgt_short: Tensor,
    cand_is_def: Tensor,
    cand_valid: Tensor,
    player_id: int,
    player_count: int,
    config: ProducerLiteConfig,
) -> Tensor:
    if (
        int(player_count) != 2
        or not bool(getattr(config, "avoid_overfire_enabled", False))
        or garrison_status.arrivals_by_owner is None
    ):
        return score

    P = int(obs.P)
    if P <= 0 or cand_tgt_short.numel() == 0:
        return score

    dtype = score.dtype
    tgt_abs = target_idx[cand_tgt_short].clamp(0, P - 1)
    own_inbound_by_target = garrison_status.arrivals_by_owner[
        target_idx.clamp(0, P - 1), :, int(player_id)
    ].sum(dim=-1)
    own_inbound = own_inbound_by_target[cand_tgt_short].reshape(score.shape).to(dtype)
    target_ships = obs.ships.to(dtype)[tgt_abs].reshape(score.shape).clamp(min=1.0)
    pressure = (own_inbound / (target_ships + 1.0)).clamp(min=0.0, max=1.0)
    penalty = 1.0 - float(getattr(config, "avoid_overfire_alpha", 0.05)) * pressure
    non_def = (~cand_is_def).reshape(score.shape)
    valid = cand_valid.reshape(score.shape)
    return torch.where(non_def & valid & (score > 0.0), score * penalty, score)



def _river_committed_source_context(
    *,
    obs,
    obs_tensors: dict,
    prod: Tensor,
    cache,
    config: ProducerLiteConfig,
    player_count: int,
    step: int,
) -> dict[str, Tensor] | None:
    if (
        int(player_count) != 2
        or int(step) < int(getattr(config, "river_trap_step_min", 55))
        or int(step) > int(getattr(config, "river_trap_step_max", 240))
    ):
        return None
    P = int(obs.P)
    if P <= 1:
        return None
    fleets = obs_tensors.get("fleets")
    planets = obs_tensors.get("planets")
    if fleets is None or planets is None or fleets.numel() == 0:
        return None

    device = obs.device
    dtype = obs.ships.dtype
    pid = int(obs.player_id)
    fleet_alive = fleets[..., 0].to(device=device) >= 0
    fleet_owner = fleets[..., 1].to(device=device)
    fleet_from = fleets[..., 5].to(device=device).long()
    fleet_ships = fleets[..., 6].to(device=device, dtype=dtype).clamp(min=0.0)
    enemy_fleet = (
        fleet_alive
        & (fleet_owner >= 0)
        & (fleet_owner != float(pid))
        & (fleet_from >= 0)
        & (fleet_ships >= float(getattr(config, "river_trap_min_fleet_ships", 5.0)))
    )
    if not bool(enemy_fleet.any()):
        return None

    planet_ids = planets[..., 0].to(device=device).long().clamp(min=-1)
    from_ids = fleet_from[enemy_fleet]
    out_ships = fleet_ships[enemy_fleet]
    matches = planet_ids.view(P, 1) == from_ids.view(1, -1)
    committed = torch.where(
        matches,
        out_ships.view(1, -1),
        torch.zeros(P, int(out_ships.numel()), dtype=dtype, device=device),
    ).sum(dim=1)

    alive = obs.alive.to(device=device)
    owner = obs.owner_abs.to(device=device)
    ships = obs.ships.to(device=device, dtype=dtype).clamp(min=0.0)
    prod_v = prod.to(device=device, dtype=dtype)
    enemy_planet = alive & (owner >= 0) & (owner != float(pid))
    commit_frac = (committed / (committed + ships + 1.0)).clamp(min=0.0, max=1.0)

    d0 = cache.cross_dist[0].to(device=device, dtype=dtype)
    pair_alive = alive.view(1, P) & alive.view(P, 1)
    mean_dist = torch.where(pair_alive, d0, torch.zeros_like(d0)).sum(dim=1) / alive.float().sum().clamp(min=1.0).to(dtype)
    centrality = 1.0 / (mean_dist + 1.0)
    centrality_n = _unit_norm(centrality, alive)
    prod_n = _unit_norm(prod_v, alive)
    value = (0.50 * commit_frac + 0.30 * prod_n + 0.20 * centrality_n).clamp(min=0.0, max=1.0)
    trap_source = enemy_planet & (commit_frac >= float(getattr(config, "river_trap_min_commit_frac", 0.16)))
    source_score = torch.where(trap_source, value, torch.full_like(value, float("-inf")))
    return {
        "committed": committed,
        "commit_frac": commit_frac,
        "trap_source": trap_source,
        "value": value,
        "source_score": source_score,
    }


def _append_river_trap_targets(
    *,
    obs,
    obs_tensors: dict,
    prod: Tensor,
    cache,
    target_idx: Tensor,
    target_exists: Tensor,
    config: ProducerLiteConfig,
    player_count: int,
    step: int,
) -> tuple[Tensor, Tensor]:
    if not bool(getattr(config, "river_target_enabled", False)):
        return target_idx, target_exists
    ctx = _river_committed_source_context(
        obs=obs, obs_tensors=obs_tensors, prod=prod, cache=cache,
        config=config, player_count=int(player_count), step=int(step),
    )
    if ctx is None or not bool(ctx["trap_source"].any()):
        return target_idx, target_exists
    P = int(obs.P)
    max_extra = max(1, min(int(getattr(config, "river_target_max_extra", 2)), P))
    extra_idx, extra_exists = _candidate_indices(ctx["source_score"], ctx["trap_source"], max_extra)
    if extra_idx.numel() == 0 or not bool(extra_exists.any()):
        return target_idx, target_exists
    existing = target_idx[target_exists] if target_idx.numel() else target_idx
    keep = []
    for i in range(int(extra_idx.numel())):
        if not bool(extra_exists[i]):
            continue
        val = extra_idx[i]
        if existing.numel() and bool((existing == val).any()):
            continue
        keep.append(i)
    if not keep:
        return target_idx, target_exists
    keep_t = torch.tensor(keep, dtype=torch.long, device=target_idx.device)
    return torch.cat([target_idx, extra_idx[keep_t]], dim=0), torch.cat([target_exists, extra_exists[keep_t]], dim=0)


def _apply_river_source_depletion_trap_score(
    *,
    score: Tensor,
    obs,
    obs_tensors: dict,
    prod: Tensor,
    cache,
    target_idx: Tensor,
    cand_src: Tensor,
    cand_tgt_short: Tensor,
    cand_send: Tensor,
    cand_eta: Tensor,
    cand_is_def: Tensor,
    cand_valid: Tensor,
    step: int,
    config: ProducerLiteConfig,
    player_count: int,
) -> Tensor:
    if (
        int(player_count) != 2
        or not bool(getattr(config, "river_trap_enabled", False))
        or score.numel() == 0
    ):
        return score
    ctx = _river_committed_source_context(
        obs=obs, obs_tensors=obs_tensors, prod=prod, cache=cache,
        config=config, player_count=int(player_count), step=int(step),
    )
    if ctx is None or not bool(ctx["trap_source"].any()):
        return score
    P = int(obs.P)
    device = score.device
    dtype = score.dtype
    ships = obs.ships.to(device=device, dtype=dtype).clamp(min=0.0)
    src = cand_src[:, 0].clamp(0, P - 1)
    tgt = target_idx[cand_tgt_short].clamp(0, P - 1)
    eta = cand_eta.min(dim=-1).values.to(device=device, dtype=dtype).clamp(min=1.0)
    send = cand_send.sum(dim=-1).to(device=device, dtype=dtype)
    src_ships = ships[src].clamp(min=1.0)
    send_frac = (send / src_ships).clamp(min=0.0, max=2.0)
    eta_max = float(getattr(config, "river_trap_eta_max", 12.0))
    eta_fit = (1.0 - eta / max(1.0, eta_max)).clamp(min=0.0, max=1.0)
    small_enough = send_frac <= float(getattr(config, "river_trap_max_send_frac", 0.58))
    trap = ctx["value"][tgt].to(device=device, dtype=dtype) * eta_fit
    trap_source = ctx["trap_source"].to(device=device)
    valid = (
        cand_valid.reshape(score.shape)
        & (~cand_is_def.reshape(score.shape))
        & trap_source[tgt].reshape(score.shape)
        & small_enough.reshape(score.shape)
        & (eta <= eta_max).reshape(score.shape)
        & torch.isfinite(score)
        & (score > 0)
        & (trap.reshape(score.shape) > 0)
    )
    factor = 1.0 + float(getattr(config, "river_trap_alpha", 0.050)) * trap.reshape(score.shape)
    return torch.where(valid, score * factor, score)


# ---------------------------------------------------------------------------
# NEW: Orbital centrality score – how well-positioned a planet is as a source
# A planet that is close to many other planets (owned + neutral) is geometrically
# central, meaning its fleets arrive faster on average.  We use the inverse of
# the mean distance to all alive planets as the centrality metric.
# ---------------------------------------------------------------------------

def _orbital_centrality(obs, cache) -> Tensor:
    """Return a [P] tensor: higher = more central in the map."""
    P = int(obs.P)
    device = obs.device
    if P <= 1:
        return torch.ones(P, device=device)
    d0 = cache.cross_dist[0].float()                      # [P, P]
    alive = obs.alive.to(device=device)
    zero = d0.new_zeros(())
    # Zero out distances to dead planets so they don't pollute the mean
    d0 = torch.where(alive.view(1, P) & alive.view(P, 1), d0, zero)
    n_alive = alive.float().sum().clamp(min=1.0)
    mean_dist = d0.sum(dim=1) / n_alive                   # [P]  avg dist to all alive
    # Invert: closer on average → higher centrality
    centrality = 1.0 / (mean_dist + 1.0)
    return centrality.to(obs.ships.dtype)


# ---------------------------------------------------------------------------
# NEW: Proactive defense – detect enemy fleets heading for our planets and
# reinforce those planets BEFORE they fall.
#
# Strategy:
#   For each owned planet that has inbound enemy ships arriving in < horizon:
#     If current_ships + inbound_friendly < enemy_ships_arriving:
#       Launch a reinforcement wave from the nearest friendly planet that can
#       still arrive in time.
# ---------------------------------------------------------------------------

def _build_defense_entries(
    *,
    movement: PlanetMovement,
    obs,
    cache,
    config: ProducerLiteConfig,
    player_count: int,
    defense_status=None,
):
    """Build emergency reinforcement entries for threatened planets."""
    P = int(obs.P)
    device = obs.device
    dtype = obs.ships.dtype
    pid = int(obs.player_id)

    if P == 0:
        return _empty_entries(device, dtype)

    owned = obs.owned & obs.alive                         # [P] bool – my alive planets
    if not bool(owned.any()):
        return _empty_entries(device, dtype)

    # ------------------------------------------------------------------
    # Step 1: estimate net balance on each owned planet over the defense horizon
    # We use garrison_status which already tracks inbound fleets by step.
    requested_horizon = int(config.defense_threat_horizon)
    status = defense_status
    if status is None or int(status.ships.shape[-1]) <= requested_horizon:
        status = movement.garrison_status(max_horizon=requested_horizon)
    H = min(requested_horizon, int(status.ships.shape[-1]) - 1)
    if H <= 0:
        return _empty_entries(device, dtype)

    # ships[p, h] = expected ship count at planet p at step h
    # Look at step H (the end of our threat window)
    ships_at_H = status.ships[:, H]   # [P]

    # Planets that are ours now but are projected to fall (ships_at_H < 0)
    threatened = owned & (ships_at_H < 0)
    if not bool(threatened.any()):
        return _empty_entries(device, dtype)

    # ------------------------------------------------------------------
    # Step 2: for each threatened planet, find the best rescue source
    tgt_indices = threatened.nonzero(as_tuple=False).squeeze(1)   # [T_def]
    src_indices = owned.nonzero(as_tuple=False).squeeze(1)         # [S]

    if src_indices.numel() == 0 or tgt_indices.numel() == 0:
        return _empty_entries(device, dtype)

    d0 = cache.cross_dist[0].to(dtype)    # [P, P]
    src_ships = obs.ships[src_indices].to(dtype)  # [S]

    all_entries = []
    waves_launched = 0

    for t_i in range(int(tgt_indices.shape[0])):
        if waves_launched >= int(config.defense_max_waves):
            break
        tgt = int(tgt_indices[t_i].item())
        deficit = float(-ships_at_H[tgt].item())          # How many ships we need
        need = deficit * float(config.defense_min_intercept_margin)

        # Find sources that have surplus ships and can reach in time
        # Speed approximation: fleet_speed depends on ship count (orbit_lite convention)
        dists = d0[src_indices, tgt]                       # [S]
        speeds = fleet_speed(src_ships.clamp(min=1.0))    # [S]
        etas = (dists / speeds.clamp(min=1e-6)).ceil()    # [S] steps to arrive

        can_arrive = etas <= float(H)
        has_surplus = src_ships > (need + float(config.min_ships_to_launch))
        src_neq_tgt = src_indices != tgt
        valid_src = can_arrive & has_surplus & src_neq_tgt

        if not bool(valid_src.any()):
            continue

        # Prefer closest valid source
        best_src_local = int(torch.where(valid_src, dists, torch.full_like(dists, 1e9)).argmin().item())
        best_src = int(src_indices[best_src_local].item())
        send_ships = min(float(src_ships[best_src_local].item()) * 0.6,  # send up to 60% garrison
                         need + float(config.min_ships_to_launch))
        send_ships = max(send_ships, float(config.min_ships_to_launch))

        # Build a single-lane entry using make_launch_set
        src_t = torch.tensor([[best_src]], dtype=torch.long, device=device)
        tgt_t = torch.tensor([tgt],       dtype=torch.long, device=device)
        send_t = torch.tensor([[send_ships]], dtype=dtype, device=device)
        eta_t = torch.tensor([[float(etas[best_src_local].item())]], dtype=dtype, device=device)
        valid_t = torch.tensor([[True]], dtype=torch.bool, device=device)

        entry = make_launch_set(
            source_slots=src_t,
            target_slots=tgt_t.unsqueeze(-1).expand(1, 1),
            ships=send_t,
            eta=eta_t,
            valid=valid_t,
            player_id=pid,
        )
        all_entries.append(entry)
        waves_launched += 1

    if not all_entries:
        return _empty_entries(device, dtype)
    return concat_launch_entries(all_entries)


# ---------------------------------------------------------------------------
# Dynamic adjustment – multi-knob (enhanced)
# ---------------------------------------------------------------------------

def _adjust_config(
    config: ProducerLiteConfig,
    *,
    obs,
    prod: Tensor,
    step: int,
    player_count: int,
) -> ProducerLiteConfig:
    pid = int(obs.player_id)
    strength = _owner_strength(obs, prod, int(player_count))
    if pid < 0 or pid >= int(player_count) or strength.numel() == 0:
        return config

    my = float(strength[pid].item())
    leader = float(strength.max().item())
    ratio = my / max(leader, 1e-6)

    remaining = TOTAL_STEPS - int(step)

    # ---- ROI: exponential drop, with extra penalty if far behind ----
    if ratio < 1.0:
        deficit = 1.0 - ratio
        roi_drop = 0.30 * (1.0 - torch.exp(torch.tensor(-3.0 * deficit))).item()
        if remaining < 150 and ratio < 0.90:
            time_urgency = (150 - remaining) / 150.0
            roi_drop += 0.12 * time_urgency * deficit
        new_roi = max(config.min_roi, config.max_roi - roi_drop)
        config = replace(config, roi_threshold=new_roi)

    # ---- Horizon: shorter when ahead, longer when behind ----
    base_horizon = float(config.horizon)
    if ratio > 1.1:
        new_horizon = max(config.horizon_min, int(base_horizon * 0.7))
    elif ratio < 0.8:
        new_horizon = min(config.horizon_max, int(base_horizon * 1.3))
    else:
        new_horizon = int(base_horizon)
    config = replace(config, horizon=new_horizon)

    # ---- Beta: scale with enemy mass ----
    enemy_total = strength.sum() - my
    if enemy_total > 0:
        beta_scale = 1.0 + 0.3 * (enemy_total / (my + 1e-6)).clamp(0, 2)
        beta = max(config.beta_min, min(config.beta_max, config.reinforce_size_beta * beta_scale))
        config = replace(config, reinforce_size_beta=beta)

    # ---- Waves: more when behind ----
    base_waves = int(config.max_waves_per_turn)
    if ratio < 0.70:
        base_waves = min(8, base_waves + 1)
    if remaining < 100 and ratio < 0.95:
        base_waves = min(8, base_waves + 1)
    config = replace(config, max_waves_per_turn=base_waves)

    # ---- Min launch size ----
    if remaining < 100:
        min_size = max(6.0, float(config.min_ships_to_launch) + 2.0 * (1.0 - ratio))
    else:
        min_size = float(config.min_ships_to_launch)
    config = replace(config, min_ships_to_launch=min_size)

    # ---- NEW: Tighten regroup threshold as game ends to force consolidation ----
    if remaining < 200:
        # As time runs out, lower bar so lone fleets merge aggressively
        scale = remaining / 200.0
        tighter = max(0.05, config.regroup_pressure_delta_min * scale)
        config = replace(config, regroup_pressure_delta_min=tighter)

    return config


# ---------------------------------------------------------------------------
# Movement + pressure helpers (unchanged)
# ---------------------------------------------------------------------------

def _movement_config(config: ProducerLiteConfig, *, player_count: int) -> MovementConfig:
    return MovementConfig(
        movement_horizon=int(config.horizon),
        drift_epsilon=1e-3,
        track_fleets=True,
        player_count=int(player_count),
        max_tracked_fleets=128,
    )


def cheap_enemy_pressure(obs, cache, *, horizon: float, player_id: int) -> Tensor:
    P = int(obs.P)
    device = obs.device
    dtype = obs.ships.dtype
    if P == 0:
        return torch.zeros(P, dtype=dtype, device=device)
    rust_out = _rust_enemy_pressure_same(
        obs=obs, cache=cache, horizon=float(horizon), player_id=int(player_id)
    )
    if rust_out is not None:
        return rust_out
    d0 = cache.cross_dist[0].to(dtype)
    ships = obs.ships.to(dtype)
    speeds = fleet_speed(ships.clamp(min=1e-6))
    reach_dist = (speeds.view(P, 1) * float(horizon)).clamp(min=1e-6)
    enemy = obs.alive & (obs.owner_abs >= 0) & (obs.owner_abs != int(player_id))
    valid = enemy.view(P, 1) & obs.alive.view(1, P)
    valid.fill_diagonal_(False)
    decay = (1.0 - d0 / reach_dist).clamp(min=0.0)
    contrib = torch.where(valid, ships.view(P, 1) * decay, torch.zeros_like(decay))
    return contrib.sum(dim=0)


# ---------------------------------------------------------------------------
# Late-game suppression – unchanged
# ---------------------------------------------------------------------------

def _suppress_late_candidates(
    *,
    score: Tensor,
    obs,
    target_idx: Tensor,
    cand_tgt_short: Tensor,
    cand_is_def: Tensor,
    cand_eta: Tensor,
    step: int,
    player_id: int,
) -> Tensor:
    remaining = TOTAL_STEPS - int(step)
    if remaining > 120:
        return score
    P = int(obs.P)
    if P <= 0 or score.numel() == 0:
        return score
    device = score.device
    dtype = score.dtype
    pid = int(player_id)
    tgt_abs = target_idx[cand_tgt_short].clamp(0, P - 1)
    tgt_owner = obs.owner_abs.to(device=device)[tgt_abs].long()
    eta = cand_eta.reshape(score.shape).to(device=device, dtype=dtype)

    is_neutral = tgt_owner < 0
    is_enemy = (tgt_owner >= 0) & (tgt_owner != pid) & (~cand_is_def)

    neutral_time = (remaining - eta) / max(1.0, 30.0)
    neutral_factor = torch.sigmoid(neutral_time * 0.5)
    score = torch.where(is_neutral, score * neutral_factor, score)

    enemy_time = (remaining - eta) / max(1.0, 20.0)
    enemy_factor = torch.sigmoid(enemy_time * 0.5)
    score = torch.where(is_enemy, score * enemy_factor, score)

    too_late = eta >= remaining
    return torch.where(too_late, torch.full_like(score, float("-inf")), score)


# ---------------------------------------------------------------------------
# NEW: Production snowball – boost scores for top-production neutral planets
# in the early game so the agent prioritises them over random neutrals.
# ---------------------------------------------------------------------------

def _apply_prod_snowball_boost(
    *,
    score: Tensor,
    obs,
    target_idx: Tensor,
    cand_tgt_short: Tensor,
    prod: Tensor,
    step: int,
    config: ProducerLiteConfig,
) -> Tensor:
    if int(step) > int(config.prod_rush_steps):
        return score  # Only active in early game

    P = int(obs.P)
    device = score.device
    dtype = score.dtype

    neutral_mask = obs.owner_abs < 0                    # [P] neutral planets
    if not bool(neutral_mask.any()):
        return score

    prod_neutral = torch.where(neutral_mask & obs.alive, prod.to(dtype), torch.zeros(P, dtype=dtype, device=device))
    if int(prod_neutral.numel()) == 0:
        return score

    # Find the top-K production values among neutrals
    top_k = min(int(config.prod_rush_top_k), int(prod_neutral.numel()))
    top_vals = torch.topk(prod_neutral, top_k).values
    if top_vals.numel() == 0:
        return score
    threshold = float(top_vals[-1].item())             # Minimum qualifying prod value

    # Identify which candidates target a top-prod neutral
    tgt_abs = target_idx[cand_tgt_short].clamp(0, P - 1)
    tgt_prod = prod.to(dtype)[tgt_abs]
    tgt_neutral = (obs.owner_abs[tgt_abs] < 0)
    is_top_prod_neutral = tgt_neutral & (tgt_prod >= threshold - 1e-6)

    # Boost: lower effective ROI requirement = divide score threshold; here we
    # multiply the raw score so these candidates survive greedy_select easier.
    boost_factor = 1.0 / float(config.prod_rush_roi_discount)  # e.g. 1/0.80 = 1.25
    score = torch.where(is_top_prod_neutral.reshape(score.shape), score * boost_factor, score)
    return score




# ---------------------------------------------------------------------------
# Added 2P local-search scoring functions
# ---------------------------------------------------------------------------

def _unit_norm(values: Tensor, mask: Tensor) -> Tensor:
    if values.numel() == 0:
        return values
    active = torch.where(mask, values, torch.zeros_like(values))
    return (active / active.max().clamp(min=1.0e-6)).clamp(min=0.0, max=1.0)


def _support_context(obs, cache, prod: Tensor, *, player_id: int, player_count: int, horizon: float) -> dict[str, Tensor]:
    P = int(obs.P)
    device = obs.device
    dtype = obs.ships.dtype
    if P == 0:
        z = torch.zeros(P, dtype=dtype, device=device)
        return {"own": z, "enemy": z, "enemy_prod_near": z, "enemy_ships_near": z}

    d0 = cache.cross_dist[0].to(device=device, dtype=dtype)
    ships = obs.ships.to(device=device, dtype=dtype)
    prod_v = prod.to(device=device, dtype=dtype)
    alive = obs.alive.to(device=device)
    owner = obs.owner_abs.to(device=device)
    speeds = fleet_speed(ships.clamp(min=1.0e-6))
    reach = (speeds.view(P, 1) * float(horizon)).clamp(min=1.0e-6)
    decay = (1.0 - d0 / reach).clamp(min=0.0)
    eye = torch.eye(P, dtype=torch.bool, device=device)
    pair_alive = alive.view(P, 1) & alive.view(1, P) & ~eye
    pid = int(player_id)
    own_src = pair_alive & (owner.view(P, 1) == float(pid))
    enemy_src = pair_alive & (owner.view(P, 1) >= 0) & (owner.view(P, 1) != float(pid))
    own = torch.where(own_src, ships.view(P, 1) * decay, torch.zeros_like(decay)).sum(dim=0)
    enemy = torch.where(enemy_src, ships.view(P, 1) * decay, torch.zeros_like(decay)).sum(dim=0)

    enemy_planet = alive & (owner >= 0) & (owner != float(pid))
    near = d0 <= 34.0
    enemy_prod_near = torch.where(
        near & enemy_planet.view(1, P),
        prod_v.view(1, P),
        torch.zeros_like(d0),
    ).sum(dim=1)
    enemy_ships_near = torch.where(
        near & enemy_planet.view(1, P),
        ships.view(1, P),
        torch.zeros_like(d0),
    ).sum(dim=1)
    return {
        "own": own,
        "enemy": enemy,
        "enemy_prod_near": enemy_prod_near,
        "enemy_ships_near": enemy_ships_near,
    }


def _board_motion_stats(obs, prod: Tensor) -> dict[str, float]:
    P = int(obs.P)
    if P <= 0:
        return {
            "total_planets": 0.0,
            "static_planets": 0.0,
            "moving_planets": 0.0,
            "static_fraction": 0.0,
            "static_prod": 0.0,
            "moving_prod": 0.0,
            "moving_prod_ratio": 0.0,
        }
    device = obs.device
    alive = obs.alive.to(device=obs.device)
    total = alive.float().sum()
    if float(total.item()) <= 0.0:
        return {
            "total_planets": 0.0,
            "static_planets": 0.0,
            "moving_planets": 0.0,
            "static_fraction": 0.0,
            "static_prod": 0.0,
            "moving_prod": 0.0,
            "moving_prod_ratio": 0.0,
        }
    stationary = (~obs.is_orbiting.to(device=obs.device)) & alive
    moving = obs.is_orbiting.to(device=device) & alive
    prod_v = prod.to(device=device, dtype=obs.ships.dtype)
    static_prod = float(prod_v[stationary].sum().item()) if bool(stationary.any()) else 0.0
    moving_prod = float(prod_v[moving].sum().item()) if bool(moving.any()) else 0.0
    static_count = float(stationary.float().sum().item())
    moving_count = float(moving.float().sum().item())
    return {
        "total_planets": float(total.item()),
        "static_planets": static_count,
        "moving_planets": moving_count,
        "static_fraction": static_count / max(1.0, float(total.item())),
        "static_prod": static_prod,
        "moving_prod": moving_prod,
        "moving_prod_ratio": moving_prod / max(1.0, static_prod),
    }


def _parsed_static_fraction(obs) -> float:
    return _board_motion_stats(obs, obs.ships)["static_fraction"]


def _candidate_support_at_eta(
    *,
    obs,
    cache,
    target_abs: Tensor,
    cand_eta: Tensor,
    horizon: int,
    player_id: int,
) -> tuple[Tensor, Tensor]:
    P = int(obs.P)
    device = obs.device
    dtype = obs.ships.dtype
    if P <= 0:
        return torch.zeros_like(cand_eta, dtype=dtype), torch.zeros_like(cand_eta, dtype=dtype)

    K = min(int(horizon), int(getattr(cache, "K", int(cache.cross_dist.shape[0]) - 1)))
    if K <= 0:
        return torch.zeros_like(cand_eta, dtype=dtype), torch.zeros_like(cand_eta, dtype=dtype)

    owner = obs.owner_abs.to(device=device)
    alive = obs.alive.to(device=device)
    ships = obs.ships.to(device=device, dtype=dtype)
    owned = alive & (owner == float(int(player_id)))
    enemy = alive & (owner >= 0) & (owner != float(int(player_id)))

    d = cache.cross_dist[1 : K + 1].to(device=device, dtype=dtype)
    k = torch.arange(1, K + 1, dtype=dtype, device=device).view(K, 1, 1)
    speed = fleet_speed(ships.clamp(min=1.0e-6)).view(1, P, 1)
    reach = (speed * k).clamp(min=1.0e-6)
    closeness = (1.0 - d / reach).clamp(min=0.0)

    own_by_k = torch.where(
        owned.view(1, P, 1),
        ships.view(1, P, 1) * closeness,
        torch.zeros_like(closeness),
    ).sum(dim=1)
    enemy_by_k = torch.where(
        enemy.view(1, P, 1),
        ships.view(1, P, 1) * closeness,
        torch.zeros_like(closeness),
    ).sum(dim=1)

    flat_tgt = target_abs.reshape(-1).clamp(0, P - 1)
    eta_k = cand_eta.reshape(-1).ceil().long().clamp(1, K) - 1
    own_t = own_by_k[:, flat_tgt].transpose(0, 1)
    enemy_t = enemy_by_k[:, flat_tgt].transpose(0, 1)
    own_eta = own_t.gather(1, eta_k.reshape(-1, 1)).reshape(cand_eta.shape)
    enemy_eta = enemy_t.gather(1, eta_k.reshape(-1, 1)).reshape(cand_eta.shape)
    return own_eta, enemy_eta


def _apply_eta_support_diff_score(
    *,
    score: Tensor,
    obs,
    cache,
    target_idx: Tensor,
    cand_tgt_short: Tensor,
    cand_is_def: Tensor,
    cand_valid: Tensor,
    cand_eta: Tensor,
    config: ProducerLiteConfig,
    player_count: int,
    horizon: int,
) -> Tensor:
    alpha = float(getattr(config, "eta_support_alpha", 0.0))
    if (
        int(player_count) != 2
        or not bool(getattr(config, "eta_support_diff_enabled", False))
        or alpha == 0.0
        or score.numel() == 0
    ):
        return score
    P = int(obs.P)
    if P <= 0:
        return score

    device = score.device
    dtype = score.dtype
    tgt_abs = target_idx[cand_tgt_short].clamp(0, P - 1)
    eta_horizon = min(int(horizon), int(getattr(config, "eta_support_horizon", 14)))
    own_eta, enemy_eta = _candidate_support_at_eta(
        obs=obs,
        cache=cache,
        target_abs=tgt_abs.reshape(score.shape),
        cand_eta=cand_eta.reshape(score.shape).to(device=device, dtype=dtype),
        horizon=eta_horizon,
        player_id=int(obs.player_id),
    )
    scale = max(1.0, float(getattr(config, "eta_support_scale", 45.0)))
    adv = torch.tanh((own_eta - enemy_eta) / scale)
    owner = obs.owner_abs.to(device=device)[tgt_abs].reshape(score.shape)
    defense = cand_is_def.reshape(score.shape)
    attack = (owner != float(int(obs.player_id))) & (~defense)
    shaped = torch.where(defense, (-adv).clamp(min=-1.0, max=1.0), adv)
    mult = 1.0 + alpha * shaped.clamp(min=-1.0, max=1.0)
    mult = mult.clamp(
        min=float(getattr(config, "eta_support_min_mult", 0.90)),
        max=float(getattr(config, "eta_support_max_mult", 1.10)),
    )
    mask = cand_valid.reshape(score.shape) & torch.isfinite(score) & (attack | defense)
    return torch.where(mask, score * mult, score)


def _idle_far_source_pressure(
    *,
    obs,
    cache,
    horizon: int,
    player_id: int,
) -> Tensor:
    P = int(obs.P)
    device = obs.device
    dtype = obs.ships.dtype
    if P <= 0:
        return torch.zeros(P, dtype=dtype, device=device)

    alive = obs.alive.to(device=device)
    owned = obs.owned.to(device=device) & alive
    if not bool(owned.any()):
        return torch.zeros(P, dtype=dtype, device=device)

    enemy_pressure = cheap_enemy_pressure(
        obs, cache, horizon=float(max(1, min(int(horizon), 18))), player_id=int(player_id)
    ).to(device=device, dtype=dtype)
    enemy_near = _unit_norm(enemy_pressure, alive)
    enemy_far = (1.0 - enemy_near).clamp(min=0.0, max=1.0)
    ship_load = _unit_norm(
        torch.log1p(obs.ships.to(device=device, dtype=dtype).clamp(min=0.0)),
        owned,
    )
    return torch.where(owned, enemy_far * ship_load, torch.zeros(P, dtype=dtype, device=device))


def _apply_static_neutral_trap_penalty(
    *,
    score: Tensor,
    obs,
    target_idx: Tensor,
    cand_tgt_short: Tensor,
    cand_is_def: Tensor,
    cand_valid: Tensor,
    cand_eta: Tensor,
    prod: Tensor,
    cache,
    enemy_mass: Tensor | None,
    step: int,
    player_count: int,
    horizon: int,
    config: ProducerLiteConfig,
) -> Tensor:
    if (
        not bool(getattr(config, "static_trap_enabled", False))
        or int(player_count) != 2
        or score.numel() == 0
    ):
        return score
    max_step = int(getattr(config, "static_trap_max_step", 210))
    if int(step) > max_step:
        return score
    stats = _board_motion_stats(obs, prod)
    static_frac = float(stats["static_fraction"])
    threshold = float(getattr(config, "static_trap_static_threshold", 0.56))
    if static_frac <= threshold:
        return score

    P = int(obs.P)
    if P <= 0:
        return score
    device = score.device
    dtype = score.dtype
    tgt_abs = target_idx[cand_tgt_short].clamp(0, P - 1)
    owner = obs.owner_abs.to(device=device)[tgt_abs]
    stationary = (~obs.is_orbiting.to(device=device))[tgt_abs].reshape(score.shape)
    neutral = (owner < 0).reshape(score.shape)
    attack = (
        cand_valid.reshape(score.shape)
        & (~cand_is_def.reshape(score.shape))
        & neutral
        & stationary
        & torch.isfinite(score)
        & (score > 0)
    )
    if not bool(attack.any()):
        return score

    prod_n = _unit_norm(prod.to(device=device, dtype=dtype), obs.alive.to(device=device))
    ships_n = _unit_norm(
        torch.log1p(obs.ships.to(device=device, dtype=dtype).clamp(min=0.0)),
        obs.alive.to(device=device),
    )
    tgt_prod_bad = (1.0 - prod_n[tgt_abs]).reshape(score.shape).clamp(min=0.0, max=1.0)
    tgt_guard = ships_n[tgt_abs].reshape(score.shape).clamp(min=0.0, max=1.0)
    eta_norm = (
        cand_eta.reshape(score.shape).to(device=device, dtype=dtype)
        / float(max(1, int(horizon)))
    ).clamp(min=0.0, max=1.0)
    own_eta, enemy_eta = _candidate_support_at_eta(
        obs=obs, cache=cache, target_abs=tgt_abs.reshape(score.shape),
        cand_eta=cand_eta.reshape(score.shape).to(device=device, dtype=dtype),
        horizon=int(horizon), player_id=int(obs.player_id),
    )
    support_bad = torch.sigmoid((enemy_eta - own_eta) / 35.0).clamp(min=0.0, max=1.0)
    if enemy_mass is None:
        enemy_pressure = support_bad
    else:
        enemy_n = _unit_norm(enemy_mass.to(device=device, dtype=dtype), obs.alive.to(device=device))
        enemy_pressure = enemy_n[tgt_abs].reshape(score.shape).clamp(min=0.0, max=1.0)

    trap = (
        eta_norm
        * (0.35 + 0.65 * tgt_guard)
        * (0.25 + 0.75 * tgt_prod_bad)
        * (0.35 + 0.65 * support_bad)
        * (0.50 + 0.50 * enemy_pressure)
    ).clamp(min=0.0, max=1.0)
    high_value_static = prod_n[tgt_abs].reshape(score.shape) >= 0.75
    supported = own_eta >= enemy_eta * 1.15
    trap = torch.where(high_value_static, trap * 0.35, trap)
    trap = torch.where(supported, trap * 0.55, trap)

    base_regime = min(1.0, max(0.0, (static_frac - threshold) / max(1.0e-6, 1.0 - threshold)))
    moving_count = float(stats["moving_planets"])
    moving_ratio = float(stats["moving_prod_ratio"])
    if moving_count >= 12.0:
        moving_count_damper = 0.62
    elif moving_count >= 10.0:
        moving_count_damper = 0.78
    elif moving_count <= 8.0 and static_frac >= 0.60:
        moving_count_damper = 1.15
    else:
        moving_count_damper = 1.0
    if moving_ratio >= 0.75:
        moving_value_damper = 0.55
    elif moving_ratio >= 0.55:
        moving_value_damper = 0.75
    else:
        moving_value_damper = 1.0
    regime = min(1.15, max(0.0, base_regime * moving_count_damper * moving_value_damper))
    if regime <= 1.0e-6:
        return score
    step_scale = max(0.0, 1.0 - float(step) / float(max(1, max_step))) ** 0.35
    alpha = float(getattr(config, "static_trap_alpha", 0.11))
    penalty = (alpha * regime * step_scale) * trap
    factor = (1.0 - penalty).clamp(
        min=float(getattr(config, "static_trap_penalty_min", 0.84)),
        max=1.0,
    )
    return torch.where(attack, score * factor, score)


def _apply_moving_frontier_tempo_bonus(
    *,
    score: Tensor,
    obs,
    target_idx: Tensor,
    cand_tgt_short: Tensor,
    cand_is_def: Tensor,
    cand_valid: Tensor,
    cand_eta: Tensor,
    prod: Tensor,
    cache,
    enemy_mass: Tensor | None,
    step: int,
    player_count: int,
    horizon: int,
    player_id: int,
    config: ProducerLiteConfig,
) -> Tensor:
    if (
        not bool(getattr(config, "moving_frontier_enabled", False))
        or int(player_count) != 2
        or score.numel() == 0
    ):
        return score
    if int(step) > int(getattr(config, "moving_frontier_max_step", 260)):
        return score
    stats = _board_motion_stats(obs, prod)
    static_frac = float(stats["static_fraction"])
    threshold = float(getattr(config, "moving_frontier_static_threshold", 0.50))
    static_regime = min(1.0, max(0.0, (static_frac - threshold) / max(1.0e-6, 1.0 - threshold)))
    moving_count = float(stats["moving_planets"])
    moving_ratio = float(stats["moving_prod_ratio"])
    moving_regime = min(1.0, max(0.0, (moving_count - 8.0) / 8.0))
    moving_value = 0.75 + 0.25 * min(1.0, max(0.0, moving_ratio / 0.75))
    regime = max(static_regime, moving_regime * moving_value)
    if regime <= 1.0e-6:
        return score

    P = int(obs.P)
    if P <= 0:
        return score
    device = score.device
    dtype = score.dtype
    tgt_abs = target_idx[cand_tgt_short].clamp(0, P - 1)
    owner = obs.owner_abs.to(device=device)[tgt_abs]
    moving = obs.is_orbiting.to(device=device)[tgt_abs].reshape(score.shape)
    attack = (
        cand_valid.reshape(score.shape)
        & (~cand_is_def.reshape(score.shape))
        & moving
        & torch.isfinite(score)
        & (score > 0)
    )
    if not bool(attack.any()):
        return score

    eta_fit = (
        1.0
        - cand_eta.reshape(score.shape).to(device=device, dtype=dtype)
        / float(max(1, int(horizon)))
    ).clamp(min=0.0, max=1.0)
    prod_n = _unit_norm(prod.to(device=device, dtype=dtype), obs.alive.to(device=device))
    tgt_prod = prod_n[tgt_abs].reshape(score.shape).clamp(min=0.0, max=1.0)
    own_eta, enemy_eta = _candidate_support_at_eta(
        obs=obs, cache=cache, target_abs=tgt_abs.reshape(score.shape),
        cand_eta=cand_eta.reshape(score.shape).to(device=device, dtype=dtype),
        horizon=int(horizon), player_id=int(player_id),
    )
    own_adv = (own_eta / (own_eta + enemy_eta + 1.0)).clamp(min=0.0, max=1.0)
    enemy_contact = _unit_norm(enemy_eta, attack).clamp(min=0.0, max=1.0)
    if enemy_mass is None:
        front = enemy_contact
    else:
        front_n = _unit_norm(enemy_mass.to(device=device, dtype=dtype), obs.alive.to(device=device))
        front = torch.maximum(front_n[tgt_abs].reshape(score.shape).clamp(min=0.0, max=1.0), enemy_contact)
    is_enemy = ((owner >= 0) & (owner != int(player_id))).reshape(score.shape)
    owner_weight = torch.where(is_enemy, torch.ones_like(score), torch.full_like(score, 0.75))
    quality = owner_weight * (0.25 * eta_fit + 0.25 * tgt_prod + 0.30 * own_adv + 0.20 * front).clamp(min=0.0, max=1.0)

    arrival = float(step) + cand_eta.reshape(score.shape).to(device=device, dtype=dtype)
    comet_near = torch.zeros_like(score, dtype=torch.bool)
    for event in (50.0, 150.0, 250.0, 350.0, 450.0):
        comet_near = comet_near | ((arrival - event).abs() <= 4.0)
    quality = torch.where(comet_near, quality * 0.88, quality)
    alpha = float(getattr(config, "moving_frontier_alpha", 0.055))
    boost = 1.0 + alpha * regime * quality
    return torch.where(attack, score * boost, score)


def _apply_idle_far_source_launch_bonus(
    *,
    score: Tensor,
    obs,
    cache,
    cand_src: Tensor,
    cand_is_def: Tensor,
    cand_valid: Tensor,
    cand_eta: Tensor,
    step: int,
    player_count: int,
    horizon: int,
    player_id: int,
    config: ProducerLiteConfig,
) -> Tensor:
    if (
        not bool(getattr(config, "idle_far_source_enabled", False))
        or int(player_count) != 2
        or score.numel() == 0
    ):
        return score
    P = int(obs.P)
    if P <= 0:
        return score

    device = score.device
    dtype = score.dtype
    idle_far = _idle_far_source_pressure(
        obs=obs, cache=cache, horizon=int(horizon), player_id=int(player_id),
    ).to(device=device, dtype=dtype)
    src = cand_src[:, 0].clamp(0, P - 1)
    source_pressure = idle_far[src].reshape(score.shape).clamp(min=0.0, max=1.0)
    eta_fit = (
        1.0
        - cand_eta.reshape(score.shape).to(device=device, dtype=dtype)
        / float(max(1, int(horizon)))
    ).clamp(min=0.0, max=1.0)
    active = (
        cand_valid.reshape(score.shape)
        & (~cand_is_def.reshape(score.shape))
        & torch.isfinite(score)
        & (score > 0)
    )
    if not bool(active.any()):
        return score
    early_scale = max(0.0, 1.0 - float(step) / 320.0) ** 0.30
    alpha = float(getattr(config, "idle_far_source_alpha", 0.075))
    boost = 1.0 + alpha * early_scale * source_pressure * (0.35 + 0.65 * eta_fit)
    return torch.where(active, score * boost, score)


def _future_source_centrality(obs, cache, *, k_ref: int) -> Tensor:
    P = int(obs.P)
    device = obs.device
    dtype = obs.ships.dtype
    if P <= 1:
        return torch.ones(P, dtype=dtype, device=device)
    K = int(getattr(cache, "K", int(cache.cross_dist.shape[0]) - 1))
    k = max(0, min(int(k_ref), K))
    d = cache.cross_dist[k].to(device=device, dtype=dtype)
    alive = obs.alive.to(device=device)
    pair_alive = alive.view(1, P) & alive.view(P, 1)
    d = torch.where(pair_alive, d, torch.zeros_like(d))
    n_alive = alive.float().sum().clamp(min=1.0).to(dtype)
    mean_dist = d.sum(dim=1) / n_alive
    cen = 1.0 / (mean_dist + 1.0)
    return cen / cen.mean().clamp(min=1.0e-6)


def _target_risk_multiplier_py(
    *,
    obs,
    cache,
    prod: Tensor,
    target_idx: Tensor,
    player_count: int,
    horizon: float,
    config: ProducerLiteConfig,
) -> Tensor:
    T = int(target_idx.numel())
    dtype = obs.ships.dtype
    device = obs.device
    if (
        not bool(getattr(config, "target_risk_enabled", False))
        or int(player_count) != 2
        or T == 0
        or int(obs.P) == 0
    ):
        return torch.ones(T, dtype=dtype, device=device)

    P = int(obs.P)
    pid = int(obs.player_id)
    tgt = target_idx.clamp(0, P - 1)
    d0 = cache.cross_dist[0].to(device=device, dtype=dtype)
    ships = obs.ships.to(device=device, dtype=dtype)
    prod_v = prod.to(device=device, dtype=dtype)
    owner = obs.owner_abs.to(device=device)
    alive = obs.alive.to(device=device)
    dist = d0[tgt]
    reach = float(max(1.0, min(float(horizon), 18.0))) * 2.8
    decay = (1.0 - dist / max(reach, 1.0e-6)).clamp(min=0.0)
    enemy = alive & (owner >= 0) & (owner != float(pid))
    mine = alive & (owner == float(pid))
    enemy_mass = torch.where(
        enemy.view(1, P),
        (ships + 4.0 * prod_v).view(1, P) * decay,
        torch.zeros_like(decay),
    ).sum(dim=1)
    own_mass = torch.where(
        mine.view(1, P),
        (ships + 2.5 * prod_v).view(1, P) * decay,
        torch.zeros_like(decay),
    ).sum(dim=1)
    target_owner = owner[tgt]
    target_enemy = (target_owner >= 0) & (target_owner != float(pid))
    neutral = target_owner < 0
    raw = torch.tanh((enemy_mass - own_mass) / 55.0)
    alpha = float(getattr(config, "target_risk_alpha", 0.14))
    mult = 1.0 + alpha * raw
    mult = torch.where(neutral, 1.0 + 0.55 * alpha * raw, mult)
    mult = torch.where(target_enemy, mult + 0.03 * torch.sigmoid(raw), mult)
    lo = float(getattr(config, "target_risk_min", 0.90))
    hi = float(getattr(config, "target_risk_max", 1.14))
    return mult.clamp(min=lo, max=hi).to(device=device, dtype=dtype)


def _normalize_by_alive(values: Tensor, alive: Tensor) -> Tensor:
    if values.numel() == 0:
        return values
    active = values[alive]
    if active.numel() == 0:
        return torch.zeros_like(values)
    return (values / active.max().clamp(min=1.0e-6)).clamp(min=0.0, max=1.0)


def _apply_adaptive_weakpoint_score(
    *,
    score: Tensor,
    obs,
    target_idx: Tensor,
    cand_tgt_short: Tensor,
    cand_is_def: Tensor,
    cand_valid: Tensor,
    cand_eta: Tensor,
    prod: Tensor,
    enemy_mass: Tensor | None,
    config: ProducerLiteConfig,
    player_count: int,
    horizon: int,
) -> Tensor:
    if (
        not bool(getattr(config, "weakpoint_enabled", False))
        or int(player_count) != 2
        or enemy_mass is None
        or score.numel() == 0
    ):
        return score
    P = int(obs.P)
    if P <= 0:
        return score
    device = score.device
    dtype = score.dtype
    tgt_abs = target_idx[cand_tgt_short].clamp(0, P - 1)
    tgt_eta = cand_eta.reshape(score.shape).to(device=device, dtype=dtype).clamp(min=1.0)
    tgt_prod = prod.to(device=device, dtype=dtype)[tgt_abs].reshape(score.shape)
    tgt_ships = obs.ships.to(device=device, dtype=dtype)[tgt_abs].reshape(score.shape)
    tgt_pressure = enemy_mass.to(device=device, dtype=dtype)[tgt_abs].reshape(score.shape)
    hold_mass = (tgt_ships + 0.35 * tgt_prod * tgt_eta + 1.0).clamp(min=1.0)
    pressure_ratio = tgt_pressure / hold_mass
    non_def = (~cand_is_def).reshape(score.shape)
    valid = cand_valid.reshape(score.shape) & non_def & torch.isfinite(score)
    if not bool(valid.any()):
        return score
    ratios = pressure_ratio[valid]
    if ratios.numel() == 0:
        return score
    q = min(0.85, max(0.05, float(getattr(config, "weakpoint_pressure_quantile", 0.40))))
    cutoff = torch.quantile(ratios, q)
    weakness = ((cutoff - pressure_ratio) / (cutoff.abs() + 1.0)).clamp(min=0.0, max=1.0)
    prod_norm = _normalize_by_alive(prod.to(device=device, dtype=dtype), obs.alive.to(device=device))
    tgt_prod_norm = prod_norm[tgt_abs].reshape(score.shape)
    eta_norm = (1.0 - tgt_eta / max(1.0, float(horizon))).clamp(min=0.0, max=1.0)
    shaped = weakness * (0.55 + 0.25 * eta_norm + 0.20 * tgt_prod_norm)
    boost = 1.0 + float(getattr(config, "weakpoint_max_boost", 0.10)) * shaped.clamp(min=0.0, max=1.0)
    return torch.where(valid, score * boost, score)


def _apply_timing_peak_bonus(
    *,
    score: Tensor,
    obs,
    cache,
    target_idx: Tensor,
    cand_tgt_short: Tensor,
    cand_eta: Tensor,
    step: int,
    config: ProducerLiteConfig,
) -> Tensor:
    if not bool(getattr(config, "timing_peak_enabled", False)) or int(step) < int(getattr(config, "timing_peak_steps_min", 50)):
        return score
    P = int(obs.P)
    K = min(int(getattr(config, "timing_peak_horizon", 14)), int(getattr(cache, "K", int(cache.cross_dist.shape[0]) - 1)))
    if P == 0 or K <= 1:
        return score
    device = score.device
    dtype = score.dtype
    owned = obs.owned.to(device=device) & obs.alive.to(device=device)
    if not bool(owned.any()):
        return score
    ships = obs.ships.to(device=device, dtype=dtype)
    d = cache.cross_dist[1 : K + 1].to(device=device, dtype=dtype)
    k = torch.arange(1, K + 1, dtype=dtype, device=device).view(K, 1, 1)
    speed = fleet_speed(ships.clamp(min=1.0e-6)).view(1, P, 1)
    reach = (speed * k).clamp(min=1.0e-6)
    reachable = (d <= reach) & owned.view(1, P, 1)
    support_by_k = torch.where(
        reachable,
        ships.view(1, P, 1) * (1.0 - d / reach).clamp(min=0.0),
        torch.zeros_like(d),
    ).sum(dim=1)
    peak = support_by_k.max(dim=0).values.clamp(min=1.0)
    tgt_abs = target_idx[cand_tgt_short].clamp(0, P - 1)
    eta_k = cand_eta.reshape(score.shape).ceil().long().clamp(1, K) - 1
    target_support = support_by_k[:, tgt_abs].transpose(0, 1)
    at_eta = target_support.gather(1, eta_k.reshape(-1, 1)).reshape(score.shape)
    peak_ratio = (at_eta / peak[tgt_abs].reshape(score.shape)).clamp(min=0.0, max=1.0)
    return score * (1.0 + float(getattr(config, "timing_peak_alpha", 0.08)) * peak_ratio)


def _apply_whole_support_prior(
    *,
    score: Tensor,
    obs,
    target_idx: Tensor,
    cand_tgt_short: Tensor,
    cand_is_def: Tensor,
    support_ctx: dict[str, Tensor],
    player_id: int,
    config: ProducerLiteConfig,
) -> Tensor:
    if not bool(getattr(config, "whole_support_enabled", False)):
        return score
    P = int(obs.P)
    if P == 0:
        return score
    owner = obs.owner_abs.to(device=score.device)[target_idx[cand_tgt_short].clamp(0, P - 1)]
    tgt_abs = target_idx[cand_tgt_short].clamp(0, P - 1)
    own = support_ctx["own"][tgt_abs]
    enemy = support_ctx["enemy"][tgt_abs]
    adv = torch.tanh((own - enemy) / 45.0)
    enemy_or_neutral = (owner < 0) | ((owner >= 0) & (owner != int(player_id)))
    boost = 1.0 + float(getattr(config, "whole_support_alpha", 0.08)) * adv.clamp(min=-0.8, max=1.0)
    score = torch.where(enemy_or_neutral.reshape(score.shape), score * boost.reshape(score.shape), score)
    def_boost = 1.0 + float(getattr(config, "whole_support_alpha", 0.08)) * torch.tanh((enemy - own) / 45.0).clamp(min=0.0, max=1.0)
    return torch.where(cand_is_def.reshape(score.shape), score * def_boost.reshape(score.shape), score)


def _apply_big_chain_value(
    *,
    score: Tensor,
    obs,
    target_idx: Tensor,
    cand_tgt_short: Tensor,
    cand_send: Tensor,
    support_ctx: dict[str, Tensor],
    step: int,
    player_id: int,
    config: ProducerLiteConfig,
) -> Tensor:
    if not bool(getattr(config, "big_chain_enabled", False)) or int(step) < int(getattr(config, "big_chain_steps_min", 75)):
        return score
    P = int(obs.P)
    if P == 0:
        return score
    device = score.device
    dtype = score.dtype
    owner = obs.owner_abs.to(device=device)
    tgt_abs = target_idx[cand_tgt_short].clamp(0, P - 1)
    tgt_owner = owner[tgt_abs]
    is_enemy_tgt = (tgt_owner >= 0) & (tgt_owner != int(player_id))
    is_neutral_tgt = tgt_owner < 0
    send = cand_send.reshape(score.shape).to(device=device, dtype=dtype)
    large = send >= float(getattr(config, "big_chain_ship_min", 95.0))
    own_support = support_ctx["own"][tgt_abs]
    enemy_support = support_ctx["enemy"][tgt_abs]
    enemy_network = support_ctx["enemy_prod_near"][tgt_abs] * 8.0 + 0.04 * support_ctx["enemy_ships_near"][tgt_abs]
    chain_value = torch.sigmoid((enemy_network + enemy_support - own_support) / 40.0)
    boost = 1.0 + float(getattr(config, "big_chain_alpha", 0.10)) * chain_value
    score = torch.where(is_enemy_tgt.reshape(score.shape) & large, score * boost.reshape(score.shape), score)
    return torch.where(is_neutral_tgt.reshape(score.shape) & large, score * float(getattr(config, "big_chain_neutral_penalty", 0.82)), score)


def _apply_overmatch_avoid_neutral(
    *,
    score: Tensor,
    obs,
    target_idx: Tensor,
    cand_tgt_short: Tensor,
    cand_send: Tensor,
    support_ctx: dict[str, Tensor],
    step: int,
    player_id: int,
    config: ProducerLiteConfig,
) -> Tensor:
    if not bool(getattr(config, "overmatch_neutral_enabled", False)) or int(step) < int(getattr(config, "overmatch_steps_min", 70)):
        return score
    P = int(obs.P)
    if P == 0:
        return score
    device = score.device
    dtype = score.dtype
    tgt_abs = target_idx[cand_tgt_short].clamp(0, P - 1)
    owner = obs.owner_abs.to(device=device)[tgt_abs]
    send = cand_send.reshape(score.shape).to(device=device, dtype=dtype)
    enemy_tgt = (owner >= 0) & (owner != int(player_id))
    neutral_tgt = owner < 0
    garrison = obs.ships.to(device=device, dtype=dtype)[tgt_abs]
    overmatch = (send / (garrison.reshape(score.shape) + support_ctx["enemy"][tgt_abs].reshape(score.shape) + 1.0)).clamp(max=3.0)
    boost = 1.0 + float(getattr(config, "overmatch_enemy_alpha", 0.10)) * torch.sigmoid(overmatch - 1.0)
    large = send >= float(getattr(config, "avoid_big_neutral_ship_min", 95.0))
    score = torch.where(enemy_tgt.reshape(score.shape) & large, score * boost, score)
    return torch.where(neutral_tgt.reshape(score.shape) & large, score * float(getattr(config, "avoid_big_neutral_penalty", 0.82)), score)


def _apply_late_opportunity_cost_bonus(
    *,
    score: Tensor,
    obs,
    prod: Tensor,
    cache,
    target_idx: Tensor,
    cand_src: Tensor,
    cand_tgt_short: Tensor,
    cand_send: Tensor,
    cand_eta: Tensor,
    cand_is_def: Tensor,
    cand_valid: Tensor,
    step: int,
    player_count: int,
    horizon: int,
    config: ProducerLiteConfig,
) -> Tensor:
    if not bool(getattr(config, "opportunity_enabled", False)) or int(player_count) != 2:
        return score
    P = int(obs.P)
    if P == 0:
        return score
    remaining = TOTAL_STEPS - int(step)
    steps = int(getattr(config, "opportunity_steps", 130))
    if remaining > steps or remaining <= 8:
        return score
    strength = _owner_strength(obs, prod, int(player_count))
    pid = int(obs.player_id)
    if pid < 0 or pid >= int(strength.numel()) or strength.numel() == 0:
        return score
    my_strength = float(strength[pid].item())
    leader_strength = float(strength.max().item())
    margin = float(getattr(config, "opportunity_need_margin", 1.03))
    ratio = my_strength / max(leader_strength, 1.0e-6)
    if ratio >= margin:
        return score
    dtype = score.dtype
    pressure = cheap_enemy_pressure(
        obs, cache, horizon=float(max(1, min(int(horizon), 18))), player_id=pid
    ).to(dtype)
    centrality = _orbital_centrality(obs, cache).to(dtype)
    prod_v = prod.to(dtype)
    alive = obs.alive
    pressure_n = _unit_norm(pressure, alive)
    centrality_n = _unit_norm(centrality, alive)
    prod_n = _unit_norm(prod_v, alive)
    ship_n = _unit_norm(torch.log1p(obs.ships.to(dtype).clamp(min=0.0)), obs.owned & alive)
    src = cand_src[:, 0].clamp(0, P - 1)
    tgt = target_idx[cand_tgt_short].clamp(0, P - 1)
    source_idle = ship_n[src] * (1.0 - 0.75 * pressure_n[src]).clamp(min=0.0) * (1.05 - 0.35 * centrality_n[src]).clamp(min=0.2)
    target_front = (0.68 * pressure_n[tgt] + 0.22 * centrality_n[tgt] + 0.10 * prod_n[tgt]).clamp(min=0.0, max=1.0)
    ship_src = obs.ships[src].to(dtype).clamp(min=1.0)
    send_frac = (cand_send.sum(dim=-1).to(dtype) / ship_src).clamp(min=0.0, max=1.0)
    eta = cand_eta.min(dim=-1).values.to(dtype)
    time_fit = (1.0 - eta / float(max(1, remaining))).clamp(min=0.0, max=1.0)
    urgency = ((float(steps) - float(remaining)) / float(max(1, steps))) ** 1.25
    need = max(0.18, min(1.0, (margin - ratio) / 0.25))
    attack_w = torch.where(cand_is_def, torch.full_like(score, 0.35), torch.ones_like(score))
    alpha = float(getattr(config, "opportunity_alpha", 0.10))
    bonus = alpha * urgency * need * source_idle * target_front * send_frac * time_fit * attack_w
    bonus = torch.where(cand_valid, bonus, torch.zeros_like(bonus))
    return score + bonus


# ---------------------------------------------------------------------------
# Core planner – with orbital geometry source selection + snowball scoring
# ---------------------------------------------------------------------------

def plan_lite_waves(
    *,
    movement: PlanetMovement,
    obs,
    obs_tensors: dict,
    cache,
    garrison_status,
    prod: Tensor,
    alive_by_step: Tensor,
    config: ProducerLiteConfig,
    player_count: int,
):
    P = obs.P
    device = obs.device
    dtype = obs.ships.dtype
    pid = int(obs.player_id)
    step = int(obs_tensors["step"].reshape(-1)[0].item())

    H_axis = int(garrison_status.ships.shape[-1])
    H = max(H_axis - 1, 0)
    K_eta = max(1, min(int(config.horizon), H))
    W = max(1, int(config.max_waves_per_turn))

    ships = obs.ships.to(dtype)
    prod_val = prod.to(dtype)

    # ---- NEW: Orbital-geometry-aware source scoring ----
    centrality = _orbital_centrality(obs, cache)          # [P]
    geo_w = float(config.geometry_weight)
    source_score = (
        (1.0 - geo_w) * (ships + 0.5 * prod_val * (ships / (ships + 1.0)))
        + geo_w * centrality * ships                       # central planets get a bonus
    )
    if bool(getattr(config, "rotating_window_enabled", False)):
        k_ref = int(round(float(getattr(config, "rotating_window_eta_ref", 7.0))))
        future_centrality = _future_source_centrality(obs, cache, k_ref=k_ref)
        source_score = source_score * (1.0 + float(getattr(config, "rotating_window_alpha", 0.10)) * future_centrality)
    if bool(getattr(config, "idle_far_source_enabled", False)) and int(player_count) == 2:
        idle_far = _idle_far_source_pressure(
            obs=obs, cache=cache, horizon=int(K_eta), player_id=pid,
        ).to(device=device, dtype=dtype)
        source_score = source_score * (
            1.0 + float(getattr(config, "idle_far_source_score_alpha", 0.10)) * idle_far
        )
    source_mask = obs.owned & obs.alive & (ships >= float(config.min_ships_to_launch))
    source_score = torch.where(source_mask, source_score, torch.tensor(float("-inf"), device=device, dtype=dtype))
    S_cap = max(1, min(int(config.max_sources_per_lane), P))
    source_idx = torch.topk(source_score, min(S_cap, int(source_score.numel())), dim=0).indices
    source_exists = source_mask[source_idx]

    target_idx, target_exists = build_target_shortlist(
        obs, obs_tensors, garrison_status, cache,
        config=config, K_eta=K_eta, H=H, prod=prod, source_mask=source_mask,
    )
    target_idx, target_exists = _append_river_trap_targets(
        obs=obs, obs_tensors=obs_tensors, prod=prod, cache=cache,
        target_idx=target_idx, target_exists=target_exists,
        config=config, player_count=int(player_count), step=int(step),
    )
    if not bool(target_exists.any()):
        return _empty_entries(device, dtype)
    S = int(source_idx.shape[0])
    T = int(target_idx.shape[0])
    target_is_mine = obs.owned[target_idx.clamp(0, P - 1)]

    source_ships = obs.ships[source_idx.clamp(0, P - 1)].to(dtype)
    H_eff = torch.full((), float(H), dtype=dtype, device=device)
    drain = safe_drain(
        garrison_status, source_idx=source_idx, source_ships=source_ships,
        H_eff=H_eff, player_id=pid,
    )

    eta_cap = torch.full((T,), float(K_eta), dtype=dtype, device=device)

    beta = float(config.reinforce_size_beta)
    enemy_mass = (
        cheap_enemy_pressure(obs, cache, horizon=float(K_eta), player_id=pid)
        if beta > 0.0 or bool(config.enable_regroup) else None
    )

    reinforcement = None
    if beta > 0.0:
        enemy_mass_t = enemy_mass[target_idx.clamp(0, P - 1)]
        k_arange = torch.arange(1, K_eta + 1, device=device, dtype=dtype)
        rho = reinforcement_timing_factor(
            k_arange, eta_free=float(config.reinforce_eta_free),
            eta_scale=float(config.reinforce_eta_scale),
        )
        risk_mult = _target_risk_multiplier_py(
            obs=obs, cache=cache, prod=prod, target_idx=target_idx,
            player_count=int(player_count), horizon=float(K_eta), config=config,
        ).to(device=device, dtype=dtype)
        reinforcement = beta * risk_mult.view(T, 1) * rho.view(1, K_eta) * enemy_mass_t.view(T, 1)
    floor = capture_floor(
        garrison_status, target_idx=target_idx, k_max=K_eta,
        capture_overhead=1.0, player_id=pid,
        reinforcement=reinforcement,
    )
    K = int(floor.shape[-1])

    sizes = drain.view(S, 1).expand(S, T).floor().clamp(min=1.0)

    active = reachable_mask(
        movement, source_idx=source_idx, target_idx=target_idx,
        fleet_sizes=sizes.unsqueeze(-1), eta_cap=eta_cap,
    ).squeeze(-1)
    aim = intercept_angle(
        movement,
        source_idx.unsqueeze(1),
        target_idx.unsqueeze(0),
        sizes,
        active=active,
    )
    angle = aim["angle"]
    eta = aim["eta"]
    viable = aim["viable"] & (eta <= eta_cap.view(1, T))

    if K > 0:
        k_arr = (eta.clamp(min=1.0, max=float(K)).ceil().long() - 1).clamp(0, K - 1)
        floor_at_arr = floor.unsqueeze(0).expand(S, T, K).gather(-1, k_arr.unsqueeze(-1)).squeeze(-1)
    else:
        floor_at_arr = torch.ones(S, T, dtype=dtype, device=device)
    clears_floor = sizes >= floor_at_arr

    src_neq_tgt = source_idx.view(S, 1) != target_idx.view(1, T)
    valid = (
        viable & clears_floor & (sizes >= float(config.min_ships_to_launch))
        & src_neq_tgt & source_exists.view(S, 1) & target_exists.view(1, T)
    )

    L = 1
    C = S * T
    cand_src = source_idx.view(S, 1).expand(S, T).reshape(C, L)
    cand_tgt_slot = target_idx.view(1, T).expand(S, T).reshape(C)
    cand_tgt_short = torch.arange(T, device=device).view(1, T).expand(S, T).reshape(C)
    cand_send = torch.where(valid, sizes, torch.zeros_like(sizes)).reshape(C, L)
    cand_angle = angle.reshape(C, L)
    cand_eta = torch.where(valid, eta, torch.ones_like(eta)).reshape(C, L)
    cand_active = valid.reshape(C, L)
    cand_valid = valid.reshape(C)
    cand_is_def = target_is_mine[cand_tgt_short]

    launches = make_launch_set(
        source_slots=cand_src,
        target_slots=cand_tgt_slot.unsqueeze(-1).expand(C, L),
        ships=cand_send,
        eta=cand_eta,
        valid=cand_active & cand_valid.unsqueeze(-1),
        player_id=pid,
    )
    score = score_candidates(
        garrison_status, prod=prod, alive_by_step=alive_by_step,
        player_count=int(player_count), launches=launches, player_id=pid,
    )
    score = _apply_avoid_overfire_v1(
        score=score, obs=obs, garrison_status=garrison_status,
        target_idx=target_idx, cand_tgt_short=cand_tgt_short,
        cand_is_def=cand_is_def, cand_valid=cand_valid,
        player_id=pid, player_count=int(player_count), config=config,
    )

    # Late-game suppression
    score = _suppress_late_candidates(
        score=score, obs=obs, target_idx=target_idx,
        cand_tgt_short=cand_tgt_short, cand_is_def=cand_is_def,
        cand_eta=cand_eta, step=int(step), player_id=pid,
    )

    # ---- NEW: Production snowball boost ----
    score = _apply_prod_snowball_boost(
        score=score, obs=obs, target_idx=target_idx,
        cand_tgt_short=cand_tgt_short, prod=prod,
        step=int(step), config=config,
    )

    score = _apply_static_neutral_trap_penalty(
        score=score, obs=obs, target_idx=target_idx,
        cand_tgt_short=cand_tgt_short, cand_is_def=cand_is_def,
        cand_valid=cand_valid, cand_eta=cand_eta, prod=prod,
        cache=cache, enemy_mass=enemy_mass,
        step=int(step), player_count=int(player_count), horizon=int(K_eta),
        config=config,
    )
    score = _apply_moving_frontier_tempo_bonus(
        score=score, obs=obs, target_idx=target_idx,
        cand_tgt_short=cand_tgt_short, cand_is_def=cand_is_def,
        cand_valid=cand_valid, cand_eta=cand_eta, prod=prod,
        cache=cache, enemy_mass=enemy_mass, step=int(step), player_count=int(player_count),
        horizon=int(K_eta), player_id=pid, config=config,
    )
    score = _apply_idle_far_source_launch_bonus(
        score=score, obs=obs, cache=cache, cand_src=cand_src,
        cand_is_def=cand_is_def, cand_valid=cand_valid, cand_eta=cand_eta,
        step=int(step), player_count=int(player_count), horizon=int(K_eta),
        player_id=pid, config=config,
    )

    score = _apply_river_source_depletion_trap_score(
        score=score, obs=obs, obs_tensors=obs_tensors, prod=prod, cache=cache,
        target_idx=target_idx, cand_src=cand_src, cand_tgt_short=cand_tgt_short,
        cand_send=cand_send, cand_eta=cand_eta,
        cand_is_def=cand_is_def, cand_valid=cand_valid,
        step=int(step), config=config, player_count=int(player_count),
    )

    score = _apply_timing_peak_bonus(
        score=score, obs=obs, cache=cache, target_idx=target_idx,
        cand_tgt_short=cand_tgt_short, cand_eta=cand_eta,
        step=int(step), config=config,
    )
    score = _apply_eta_support_diff_score(
        score=score, obs=obs, cache=cache, target_idx=target_idx,
        cand_tgt_short=cand_tgt_short, cand_is_def=cand_is_def,
        cand_valid=cand_valid, cand_eta=cand_eta, config=config,
        player_count=int(player_count), horizon=int(K_eta),
    )
    support_ctx = None
    if (
        bool(getattr(config, "whole_support_enabled", False))
        or bool(getattr(config, "big_chain_enabled", False))
        or bool(getattr(config, "overmatch_neutral_enabled", False))
    ):
        support_ctx = _support_context(
            obs, cache, prod, player_id=pid, player_count=int(player_count),
            horizon=max(float(K_eta), float(getattr(config, "big_chain_radius", 34.0))),
        )
    if support_ctx is not None:
        score = _apply_whole_support_prior(
            score=score, obs=obs, target_idx=target_idx,
            cand_tgt_short=cand_tgt_short, cand_is_def=cand_is_def,
            support_ctx=support_ctx, player_id=pid, config=config,
        )
        score = _apply_big_chain_value(
            score=score, obs=obs, target_idx=target_idx,
            cand_tgt_short=cand_tgt_short, cand_send=cand_send,
            support_ctx=support_ctx, step=int(step), player_id=pid, config=config,
        )
        score = _apply_overmatch_avoid_neutral(
            score=score, obs=obs, target_idx=target_idx,
            cand_tgt_short=cand_tgt_short, cand_send=cand_send,
            support_ctx=support_ctx, step=int(step), player_id=pid, config=config,
        )
    score = _apply_adaptive_weakpoint_score(
        score=score, obs=obs, target_idx=target_idx,
        cand_tgt_short=cand_tgt_short, cand_is_def=cand_is_def,
        cand_valid=cand_valid, cand_eta=cand_eta, prod=prod,
        enemy_mass=enemy_mass, config=config,
        player_count=int(player_count), horizon=int(K_eta),
    )
    score = _apply_late_opportunity_cost_bonus(
        score=score, obs=obs, prod=prod, cache=cache,
        target_idx=target_idx, cand_src=cand_src, cand_tgt_short=cand_tgt_short,
        cand_send=cand_send, cand_eta=cand_eta, cand_is_def=cand_is_def,
        cand_valid=cand_valid, step=int(step), player_count=int(player_count),
        horizon=int(K_eta), config=config,
    )

    score = torch.where(cand_valid, score, torch.full_like(score, float("-inf")))

    wave_entries, leftover = _greedy_select(
        P=P, W=W, device=device, dtype=dtype, score=score,
        cand_src=cand_src, cand_send=cand_send, cand_angle=cand_angle, cand_eta=cand_eta,
        cand_active=cand_active, cand_tgt_slot=cand_tgt_slot, cand_tgt_short=cand_tgt_short,
        cand_is_def=cand_is_def, source_budget=obs.ships.to(dtype).clone(),
        target_exists=target_exists, roi_threshold=float(config.roi_threshold),
    )

    if not bool(config.enable_regroup):
        return wave_entries

    regroup_entries = _plan_regroup(
        movement=movement, obs=obs, obs_tensors=obs_tensors, garrison_status=garrison_status,
        leftover=leftover, original_ships=obs.ships.to(dtype), pressure=enemy_mass,
        config=config, H=H,
    )
    return concat_launch_entries([wave_entries, regroup_entries])


# ---------------------------------------------------------------------------
# Turn pipeline – now also runs proactive defense before offense
# ---------------------------------------------------------------------------

def run_turn(obs_tensors: dict, *, config: ProducerLiteConfig, player_count: int, memory) -> dict:
    device = obs_tensors["planets"].device
    obs = parse_obs(obs_tensors)
    P = obs.P
    if P == 0:
        return empty_action_row(device)

    movement = ensure_planet_movement(
        obs_tensors=obs_tensors,
        expected_cfg=_movement_config(config, player_count=int(player_count)),
        cached_movement=getattr(memory, "movement", None),
    )
    memory.movement = movement
    step = int(obs_tensors["step"].reshape(-1)[0].item())

    config = _adjust_config(
        config, obs=obs, prod=movement.planet_prod, step=step, player_count=int(player_count)
    )

    cache = build_distance_cache(movement, max_k=int(config.horizon))
    H = int(config.horizon)
    status = movement.garrison_status(max_horizon=H)
    alive_by_step = movement.alive_by_step[: H + 1]

    # ---- NEW: Build defensive entries first, before planning offense ----
    defense_entries = _build_defense_entries(
        movement=movement, obs=obs, cache=cache,
        config=config, player_count=int(player_count), defense_status=status,
    )

    # ---- Offensive wave planning ----
    rust_mode = os.environ.get("ORBITWARS_RUST_OFFENSE", "0") == "1"
    use_rust_offense = rust_mode and (step >= 8) and ((step % 20) != 0)
    rust_entries = (
        _rust_fused_offense_entries(
            movement=movement, obs=obs, garrison_status=status, config=config,
        )
        if use_rust_offense else None
    )
    if rust_entries is None:
        entries = plan_lite_waves(
            movement=movement, obs=obs, obs_tensors=obs_tensors, cache=cache,
            garrison_status=status, prod=movement.planet_prod,
            alive_by_step=alive_by_step, config=config, player_count=int(player_count),
        )
    else:
        entries = rust_entries

    # Merge defense + offense, defense entries listed first (higher priority)
    entries = concat_launch_entries([defense_entries, entries])
    entries = disambiguate_duplicate_launches(entries)

    launches = infer_planned_launches_from_entries(
        obs_tensors=obs_tensors, movement=movement, entries=entries, player_id=int(obs.player_id),
    )
    apply_private_planned_launches(
        movement=movement, launches=launches, owner_id=int(obs.player_id),
        obs_tensors=obs_tensors,
    )
    planet_ids = obs_tensors["planets"][..., 0].long()
    return entries_to_sparse_payload(entries, planet_ids=planet_ids)


# ---------------------------------------------------------------------------
# Mode presets
# ---------------------------------------------------------------------------

CONFIG_2P = replace(ProducerLiteConfig(), horizon=18, max_sources_per_lane=12, max_offensive_targets=13, max_defensive_targets=5, max_waves_per_turn=6, roi_threshold=1.31, min_roi=1.02, max_roi=1.41, beta_min=0.95, beta_max=3.05, min_ships_to_launch=4.7, defense_threat_horizon=15.381, defense_min_intercept_margin=1.0754, defense_max_waves=3, geometry_weight=0.28, prod_rush_steps=125, prod_rush_top_k=3, prod_rush_roi_discount=0.77, max_regroup_time=6.9, regroup_pressure_delta_min=0.2, max_regroup_targets_per_source=7, weakpoint_enabled=True, weakpoint_pressure_quantile=0.36, weakpoint_max_boost=0.075, target_risk_enabled=False, timing_peak_enabled=False, opportunity_enabled=False, static_trap_enabled=True, static_trap_alpha=0.11, static_trap_static_threshold=0.56, static_trap_max_step=210, static_trap_penalty_min=0.84, moving_frontier_enabled=True, moving_frontier_alpha=0.055, moving_frontier_static_threshold=0.50, moving_frontier_max_step=260, idle_far_source_enabled=True, idle_far_source_alpha=0.075, idle_far_source_score_alpha=0.10, avoid_overfire_enabled=True, avoid_overfire_alpha=0.05, river_trap_enabled=True, river_trap_alpha=0.050, river_trap_eta_max=12.0, river_trap_min_commit_frac=0.16, river_trap_min_fleet_ships=5.0, river_trap_step_min=55, river_trap_step_max=240, river_trap_max_send_frac=0.58, river_target_enabled=True, river_target_max_extra=2, eta_support_diff_enabled=True, eta_support_alpha=0.045, eta_support_scale=45.0, eta_support_horizon=14, eta_support_min_mult=0.90, eta_support_max_mult=1.10)

CONFIG_3P = replace(
    ProducerLiteConfig(),
    horizon=15,
    max_sources_per_lane=8,
    max_offensive_targets=10,
    max_defensive_targets=5,
    roi_threshold=1.30,
    prod_rush_steps=100,
)

CONFIG_4P = replace(
    ProducerLiteConfig(),
    horizon=13,
    roi_threshold=1.20,
    max_sources_per_lane=6,
    max_defensive_targets=4,
    max_waves_per_turn=5,
    max_regroup_time=6.0,
    max_regroup_targets_per_source=8,
    prod_rush_steps=75,
    geometry_weight=0.45,
    weakpoint_enabled=False,
    whole_support_enabled=False,
    rotating_window_enabled=False,
    timing_peak_enabled=True,
    timing_peak_alpha=0.04,
    big_chain_enabled=False,
    overmatch_neutral_enabled=False,
)


def _config_for(player_count: int) -> ProducerLiteConfig:
    pc = int(player_count)
    if pc >= 4:
        return CONFIG_4P
    elif pc == 3:
        return CONFIG_3P
    return CONFIG_2P


# ---------------------------------------------------------------------------
# Runtime & entry point (unchanged)
# ---------------------------------------------------------------------------

class ProducerLiteMemory:
    def __init__(self) -> None:
        self.movement = None
        self.cached_player_count: int | None = None
        self.last_sparse_action_row: dict | None = None

    def reset(self) -> None:
        self.movement = None
        self.cached_player_count = None
        self.last_sparse_action_row = None


class ProducerLiteRuntime:
    def __init__(self, memory: ProducerLiteMemory | None = None) -> None:
        self.memory = memory if memory is not None else ProducerLiteMemory()

    def reset(self) -> None:
        self.memory.reset()

    def tensor_action(self, obs_tensors: dict):
        mem = self.memory
        if bool((obs_tensors["step"] == 0).all()):
            mem.cached_player_count = None
        if mem.cached_player_count is None:
            mem.cached_player_count = largest_initial_player_count(obs_tensors)
        config = _config_for(mem.cached_player_count)
        row = run_turn(
            obs_tensors, config=config,
            player_count=int(mem.cached_player_count), memory=mem,
        )
        mem.last_sparse_action_row = row
        return row


_RUNTIME = ProducerLiteRuntime()


def agent(obs):
    player = obs.get("player", 0) if isinstance(obs, dict) else obs.player
    player_id = int(player)
    obs_tensors = single_obs_to_tensor(obs, player_id=player_id)
    with torch.inference_mode():
        sparse_row = _RUNTIME.tensor_action(obs_tensors)
    return sparse_action_row_to_moves(sparse_row, obs, player_id=player_id)
