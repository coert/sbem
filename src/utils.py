import numpy as np
import pandas as pd
import struct

from pathlib import Path

IMU_ID = 126  # composite IMU stream (from your file)
IMU_LEN = 52  # bytes
TICK_HZ = 32768.0  # ~30.517 µs / tick (RTC-like clock)
US_PER_TICK = 1_000_000.0 / TICK_HZ
UINT32_MOD = 2**32


# Mapping (12 float32s from offset 4)
ACC0 = (0, 3)  # ax0, ay0, az0
ACC1 = (3, 6)  # ax1, ay1, az1
GYRO0 = (6, 9)  # gx0, gy0, gz0
GYRO1 = (9, 12)  # gx1, gy1, gz1


def _read_exact(f, n):
    b = f.read(n)
    return b if b and len(b) == n else None


def _read_id(f):
    b = f.read(1)
    if not b:
        return None
    v = b[0]
    if v != 0xFF:  # 1-byte ID
        return v
    more = _read_exact(f, 2)  # 0xFF escape -> 2 more bytes (LE)
    return int.from_bytes(more, "little") if more else None


def _read_len(f):
    b = f.read(1)
    if not b:
        return None
    v = b[0]
    if v != 0xFF:  # 1-byte length
        return v
    more = _read_exact(f, 4)  # 0xFF escape -> 4 more bytes (LE)
    return int.from_bytes(more, "little") if more else None


def sbem_to_imu9_df(path: Path) -> pd.DataFrame:
    # Read ticks + 12 floats
    ticks, F = [], []
    with path.open("rb") as f:
        _ = _read_exact(f, 8)
        while True:
            id_ = _read_id(f)
            if id_ is None:
                break
            ln = _read_len(f)
            if ln is None:
                break
            payload = _read_exact(f, ln)
            if payload is None:
                break
            if id_ == 0:
                continue
            if id_ == IMU_ID and ln == IMU_LEN:
                ticks.append(int.from_bytes(payload[0:4], "little", signed=False))
                F.append(struct.unpack_from("<" + "f" * 12, payload, 4))

    F = np.asarray(F, dtype=np.float32)  # (N,12)
    ticks = np.asarray(ticks, dtype=np.uint32)

    # Unwrap tick counter → monotonic timeline
    t64 = ticks.astype(np.uint64)
    dt = ((t64[1:] - t64[:-1]) & (UINT32_MOD - 1)).astype(np.uint64)
    t_unw = np.empty_like(t64)
    t_unw[0] = t64[0]
    if dt.size:
        t_unw[1:] = t_unw[0] + np.cumsum(dt)

    t_rel_us = ((t_unw - t_unw[0]) * US_PER_TICK).astype(np.float64)
    t_rel_s = t_rel_us / 1e6

    # Slice helpers
    def sl(a, b):
        return F[:, a:b]

    ax0, ay0, az0 = sl(*ACC0).T
    ax1, ay1, az1 = sl(*ACC1).T
    gx0, gy0, gz0 = sl(*GYRO0).T
    gx1, gy1, gz1 = sl(*GYRO1).T

    df = pd.DataFrame(
        {
            "t_rel_us": t_rel_us,
            "t_rel_s": t_rel_s,
            "ax0": ax0,
            "ay0": ay0,
            "az0": az0,  # accel variant 1
            "ax1": ax1,
            "ay1": ay1,
            "az1": az1,  # accel variant 2
            "gx0": gx0,
            "gy0": gy0,
            "gz0": gz0,  # gyro variant 1
            "gx1": gx1,
            "gy1": gy1,
            "gz1": gz1,  # gyro variant 2
        }
    )

    # Quick effective-rate estimate from ticks
    eff_rate = (TICK_HZ / float(np.median(dt))) if dt.size else np.nan
    print(
        {
            "n": len(df),
            "duration_s": float(df["t_rel_s"].iloc[-1]),
            "effective_rate_hz": eff_rate,
        }
    )

    return df


# helper: extract ticks from SBEM if needed
def extract_ticks_from_sbem(sbem_path: Path, imu_id=126, imu_len=52):
    ESC = 0xFF
    DESC_ID = 0

    def read_exact(f, n):
        b = f.read(n)
        return b if b and len(b) == n else None

    def read_id(f):
        b = f.read(1)
        if not b:
            return None
        v = b[0]
        if v != ESC:
            return v
        more = read_exact(f, 2)
        return int.from_bytes(more, "little", signed=False) if more else None

    def read_len(f):
        b = f.read(1)
        if not b:
            return None
        v = b[0]
        if v != ESC:
            return v
        more = read_exact(f, 4)
        return int.from_bytes(more, "little", signed=False) if more else None

    ticks = []
    with sbem_path.open("rb") as f:
        _ = read_exact(f, 8)  # SBEM header
        while True:
            id_ = read_id(f)
            if id_ is None:
                break
            ln = read_len(f)
            if ln is None:
                break
            payload = read_exact(f, ln)
            if payload is None:
                break
            if id_ == DESC_ID:
                continue
            if id_ == imu_id and ln == imu_len:
                # first 4 bytes are 32-bit tick counter at ~32.768 kHz
                ticks.append(int.from_bytes(payload[0:4], "little", signed=False))
    return np.array(ticks, dtype=np.uint32)
