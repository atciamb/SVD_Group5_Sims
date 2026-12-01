import csv
from datetime import datetime, timedelta
import numpy as np
import matplotlib.pyplot as plt

# =============================================================================
# 1. MISSION & HARDWARE CONFIGURATION
# =============================================================================
CSV_ACCESS_PATH = "Facility-AccessFacitily-Sensor-Dish-To-Satellite-SVDsat_Access.csv"
CSV_LIGHTING_PATH = "SVDsat_Lighting_Times.csv"  # Optional: path to STK Lighting Times (Sunlight) CSV

DT = 1.0  # Simulation time step [seconds]
SCENARIO_EPOCH_UTC = datetime(2026, 11, 21, 17, 0, 0)  # Matches STK scenario start

# Orbit: 500 km Sun-Synchronous Orbit
R_EARTH_KM = 6378.137
MU_KM3_S2 = 398600.4418
ALT_KM = 500.0
SEMI_MAJOR_AXIS_KM = R_EARTH_KM + ALT_KM
ORBIT_PERIOD_S = 2.0 * np.pi * np.sqrt(SEMI_MAJOR_AXIS_KM**3 / MU_KM3_S2)
HALF_ORBIT_S = ORBIT_PERIOD_S / 2.0  # ~2838.5 s (~47.31 min)

# Daylight Model (used when CSV_LIGHTING_PATH is None)
#   "orbital"       -> spacecraft in sunlight (~62% sunlit / 38% eclipse for 500 km LEO)
#   "fairbanks_day" -> local daytime at Fairbanks (06:00-18:00 AKST)
DAYLIGHT_MODE = "orbital"
ORBITAL_SUNLIT_FRACTION = 0.62  # Set to 0.50 for strict 50/50 day/night split
ORBITAL_PHASE_OFFSET_S = 0.0    # Shift sunlight phase [s] if not using STK lighting CSV

# Ground Pass Protection (No Science Mode during passes or ADCS slews)
PASS_GUARD_S = 120.0  # 2-min slew buffer before & after each Fairbanks pass (set 0 for exact pass only)

# Communications: 2 Mbps S-band Downlink (SatLab SRS-4)
DOWNLINK_RAW_BPS = 2.0e6
PROTOCOL_EFFICIENCY = 0.85  # Set to 1.0 for raw 2 Mbps without CCSDS/FEC overhead
DOWNLINK_NET_BYTES_S = (DOWNLINK_RAW_BPS * PROTOCOL_EFFICIENCY) / 8.0

# Data Generation Rates
SCIENCE_HZ = 10.0
SCIENCE_PACKET_BYTES_NOMINAL = 128.0     # State/metrology/IMU packet (10.24 kbps)
SCIENCE_PACKET_BYTES_HEAVY = 32768.0     # Stress test: raw 128x128 16-bit ROI @ 10 Hz (~2.62 Mbps)

STANDBY_INTERVAL_S = 10.0                # 1 attitude record every 10 s (0.1 Hz)
STANDBY_ATTITUDE_BYTES = 48.0            # 36 B attitude state + 12 B framing/CRC
STANDBY_BYTES_S = STANDBY_ATTITUDE_BYTES / STANDBY_INTERVAL_S

# Storage Architecture (32 GB RAID-1 microSD on Xiphos Q7S)
TOTAL_STORAGE_GB = 32.0
STATIC_OS_OVERHEAD_GB = 1.3              # RTOS/Linux A/B partitions, FPGA bitstreams, star catalog


# =============================================================================
# 2. STK CSV LOADERS & DAYLIGHT MASK
# =============================================================================
def load_stk_access_csv(
    csv_path: str,
    dt: float = 1.0,
    epoch_utc: datetime | None = None,
    num_steps: int | None = None,
) -> tuple[np.ndarray, datetime]:
    """
    Parses the STK Access Report CSV:
        "Access","Start Time (UTCG)","Stop Time (UTCG)","Duration (sec)"
    and stops before the trailing "Statistics" summary section.
    """
    fmt = "%d %b %Y %H:%M:%S.%f"
    intervals: list[tuple[datetime, datetime]] = []

    with open(csv_path, mode="r", encoding="utf-8-sig", newline="") as f:
        for row in csv.reader(f):
            if not row:
                continue
            first_cell = row[0].strip()
            if first_cell.lower() == "statistics":
                break
            if not first_cell.isdigit() or len(row) < 3:
                continue
            t_start = datetime.strptime(row[1].strip(), fmt)
            t_stop = datetime.strptime(row[2].strip(), fmt)
            intervals.append((t_start, t_stop))

    if not intervals:
        raise ValueError(f"No valid STK access intervals found in {csv_path}")

    if epoch_utc is None:
        epoch_utc = intervals[0][0].replace(minute=0, second=0, microsecond=0)

    if num_steps is None:
        total_span_s = (intervals[-1][1] - epoch_utc).total_seconds()
        num_steps = int(np.ceil(total_span_s / dt)) + 1

    in_contact = np.zeros(num_steps, dtype=bool)
    for t_start, t_stop in intervals:
        start_s = (t_start - epoch_utc).total_seconds()
        stop_s = (t_stop - epoch_utc).total_seconds()
        if stop_s <= 0 or start_s >= num_steps * dt:
            continue
        i0 = max(0, round(start_s / dt))
        i1 = min(num_steps, round(stop_s / dt))
        in_contact[i0:i1] = True

    return in_contact, epoch_utc


def load_stk_lighting_csv(
    csv_path: str,
    epoch_utc: datetime,
    num_steps: int,
    dt: float = 1.0,
) -> np.ndarray:
    """
    Optional: parses STK Satellite 'Lighting Times' (Sunlight) CSV export:
        "Start Time (UTCG)","Stop Time (UTCG)","Duration (sec)"
    Stops before the Penumbra, Umbra, or Statistics blocks.
    """
    fmt = "%d %b %Y %H:%M:%S.%f"
    in_daylight = np.zeros(num_steps, dtype=bool)

    with open(csv_path, mode="r", encoding="utf-8-sig", newline="") as f:
        for row in csv.reader(f):
            if not row:
                continue
            first = row[0].strip().lower()
            if any(k in first for k in ("penumbra", "umbra", "statistics")):
                break
            col_offset = 1 if row[0].strip().isdigit() else 0
            if len(row) < col_offset + 2:
                continue
            try:
                t_start = datetime.strptime(row[col_offset].strip(), fmt)
                t_stop = datetime.strptime(row[col_offset + 1].strip(), fmt)
            except ValueError:
                continue
            start_s = (t_start - epoch_utc).total_seconds()
            stop_s = (t_stop - epoch_utc).total_seconds()
            if stop_s <= 0 or start_s >= num_steps * dt:
                continue
            i0 = max(0, round(start_s / dt))
            i1 = min(num_steps, round(stop_s / dt))
            in_daylight[i0:i1] = True

    return in_daylight


def build_daylight_mask(
    num_steps: int,
    dt: float,
    epoch_utc: datetime,
    mode: str = DAYLIGHT_MODE,
    sunlit_fraction: float = ORBITAL_SUNLIT_FRACTION,
    phase_offset_s: float = ORBITAL_PHASE_OFFSET_S,
) -> np.ndarray:
    """Generates a boolean daylight mask when no STK Lighting CSV is supplied."""
    t = np.arange(num_steps, dtype=np.float64) * dt
    if mode == "orbital":
        orb_phase = ((t + phase_offset_s) % ORBIT_PERIOD_S) / ORBIT_PERIOD_S
        return orb_phase < sunlit_fraction
    if mode == "fairbanks_day":
        utc_sec0 = epoch_utc.hour * 3600 + epoch_utc.minute * 60 + epoch_utc.second
        akst_hours = (((utc_sec0 + t) / 3600.0) - 9.0) % 24.0
        return (akst_hours >= 6.0) & (akst_hours < 18.0)
    raise ValueError(f"Unsupported DAYLIGHT_MODE: {mode}")


def extract_passes(in_contact: np.ndarray, dt: float) -> list[tuple[float, float, float]]:
    """Returns list of (start_s, end_s, duration_s) for each access pass."""
    padded = np.concatenate(([False], in_contact, [False]))
    starts = np.where(~padded[:-1] & padded[1:])[0]
    ends = np.where(padded[:-1] & ~padded[1:])[0]
    return [(s * dt, e * dt, (e - s) * dt) for s, e in zip(starts, ends)]


# =============================================================================
# 3. STORAGE & DOWNLINK STATE-MACHINE SIMULATION
# =============================================================================
def precompute_valid_science_starts(
    in_contact: np.ndarray,
    in_daylight: np.ndarray,
    duration_steps: int,
    guard_steps: int = 0,
) -> np.ndarray:
    """
    True at index `i` iff a full half-orbit Science Mode run [i, i + duration_steps):
      1. Has ZERO overlap with any Fairbanks comms pass (including +/- guard_steps slew buffer)
      2. Remains 100% inside the daylight mask for the entire run
    """
    n = len(in_contact)
    if guard_steps > 0:
        kernel = np.ones(2 * guard_steps + 1, dtype=np.int32)
        blocked = np.convolve(in_contact.astype(np.int32), kernel, mode="same") > 0
    else:
        blocked = in_contact

    science_ok = in_daylight & (~blocked)
    csum = np.concatenate(([0], np.cumsum(science_ok, dtype=np.int64)))

    valid_starts = np.zeros(n, dtype=bool)
    max_start = n - duration_steps
    if max_start > 0:
        window_sum = csum[duration_steps : max_start + duration_steps] - csum[:max_start]
        valid_starts[:max_start] = (window_sum == duration_steps)
    return valid_starts


def run_storage_sim(
    in_contact: np.ndarray,
    in_daylight: np.ndarray,
    science_packet_bytes: float,
    dt: float = DT,
    pass_guard_s: float = PASS_GUARD_S,
) -> dict:
    """
    Simulates storage occupancy over time with strict CONOPS rules:
      - Science Mode: 10 Hz for half an orbit (~47.31 min), DAYTIME ONLY.
      - No Comms in Science: Cannot start if any Fairbanks pass (+/- pass_guard_s)
        occurs during the half-orbit window.
      - Backlog Rule: Science Mode runs only ONCE before stored data clears to 0 B.
      - Standby Mode: 1 attitude record every 10 s (0.1 Hz); downlinks at 2 Mbps
        (scaled by PROTOCOL_EFFICIENCY) during Fairbanks passes.
    """
    n = len(in_contact)
    science_bytes_s = SCIENCE_HZ * science_packet_bytes
    duration_steps = int(round(HALF_ORBIT_S / dt))
    guard_steps = int(round(pass_guard_s / dt))

    can_start_science = precompute_valid_science_starts(
        in_contact, in_daylight, duration_steps, guard_steps
    )

    stored_bytes = np.zeros(n, dtype=np.float64)
    in_science = np.zeros(n, dtype=bool)
    downlink_active = np.zeros(n, dtype=bool)

    buf = 0.0
    state = "STANDBY"
    science_steps_left = 0
    science_pending_clear = False
    science_runs = 0
    total_downlinked_bytes = 0.0
    clearance_durations_s = []
    run_end_time = None

    for i in range(n):
        contact = bool(in_contact[i])

        # Trigger Science Mode ONLY if backlog is cleared AND the entire upcoming
        # half-orbit is in daylight with zero Fairbanks pass overlap
        if state == "STANDBY" and (not science_pending_clear) and can_start_science[i]:
            state = "SCIENCE"
            science_steps_left = duration_steps
            science_pending_clear = True
            science_runs += 1

        if state == "SCIENCE":
            # Strictly NO ground comms during Science Mode
            in_science[i] = True
            buf += science_bytes_s * dt
            science_steps_left -= 1
            if science_steps_left <= 0:
                state = "STANDBY"
                run_end_time = (i + 1) * dt
        else:
            # Standby Mode: 1 attitude record every 10 seconds
            buf += STANDBY_BYTES_S * dt

            if contact and buf > 0.0:
                tx = min(buf, DOWNLINK_NET_BYTES_S * dt)
                buf -= tx
                total_downlinked_bytes += tx
                downlink_active[i] = True

            # Backlog cleared -> re-arm Science Mode for next valid daytime window
            if science_pending_clear and buf <= 1e-9:
                buf = 0.0
                science_pending_clear = False
                if run_end_time is not None:
                    clearance_durations_s.append(i * dt - run_end_time)
                    run_end_time = None

        stored_bytes[i] = buf

    return {
        "stored_mb": stored_bytes / 1e6,
        "total_used_gb": STATIC_OS_OVERHEAD_GB + (stored_bytes / 1e9),
        "in_science": in_science,
        "downlink_active": downlink_active,
        "science_runs": science_runs,
        "run_duration_s": duration_steps * dt,
        "peak_dynamic_mb": float(np.max(stored_bytes) / 1e6),
        "peak_total_gb": float(STATIC_OS_OVERHEAD_GB + np.max(stored_bytes) / 1e9),
        "total_downlinked_mb": total_downlinked_bytes / 1e6,
        "avg_clear_wait_hr": float(np.mean(clearance_durations_s) / 3600.0) if clearance_durations_s else np.nan,
        "active_tx_minutes": float((total_downlinked_bytes / DOWNLINK_NET_BYTES_S) / 60.0),
        "pass_overlap_s": int(np.sum(in_science & in_contact)),
        "night_science_s": int(np.sum(in_science & (~in_daylight))),
    }


# =============================================================================
# 4. RUN & PLOT RESULTS
# =============================================================================
def main():
    in_contact, epoch_utc = load_stk_access_csv(
        CSV_ACCESS_PATH, dt=DT, epoch_utc=SCENARIO_EPOCH_UTC
    )
    num_steps = len(in_contact)
    sim_days = (num_steps * DT) / 86400.0
    t_days = (np.arange(num_steps) * DT) / 86400.0

    if CSV_LIGHTING_PATH:
        in_daylight = load_stk_lighting_csv(CSV_LIGHTING_PATH, epoch_utc, num_steps, dt=DT)
        daylight_label = "STK Sunlight CSV"
    else:
        in_daylight = build_daylight_mask(num_steps, DT, epoch_utc, mode=DAYLIGHT_MODE)
        daylight_label = (
            f"{DAYLIGHT_MODE} ({ORBITAL_SUNLIT_FRACTION*100:.0f}% sunlit)"
            if DAYLIGHT_MODE == "orbital"
            else DAYLIGHT_MODE
        )

    passes = extract_passes(in_contact, DT)
    durations_min = [p[2] / 60.0 for p in passes]

    nom = run_storage_sim(in_contact, in_daylight, SCIENCE_PACKET_BYTES_NOMINAL, DT)
    heavy = run_storage_sim(in_contact, in_daylight, SCIENCE_PACKET_BYTES_HEAVY, DT)

    print(f"=== 500 km SSO -> Fairbanks (10 deg mask) | {sim_days:.2f}-Day STK Simulation ===")
    print(f"Daylight Constraint: {daylight_label} | Pass Slew Guard: +/-{PASS_GUARD_S:.0f} s")
    print(f"Orbital Period: {ORBIT_PERIOD_S/60:.2f} min | Half-Orbit Science: {HALF_ORBIT_S/60:.2f} min")
    print(f"Total Passes: {len(passes)} ({len(passes)/sim_days:.1f}/day)")
    print(f"Pass Duration: min={min(durations_min):.2f} min, avg={np.mean(durations_min):.2f} min, max={max(durations_min):.2f} min")
    print(f"Total Contact Time: {sum(durations_min):.1f} min ({sum(durations_min)/sim_days:.1f} min/day)")
    print(f"Net Downlink Speed: {DOWNLINK_NET_BYTES_S*8/1e6:.2f} Mbps ({DOWNLINK_NET_BYTES_S/1e3:.1f} KB/s)\n")

    for label, res, pkt_b in [
        ("NOMINAL (128 B @ 10 Hz = 10.24 kbps)", nom, SCIENCE_PACKET_BYTES_NOMINAL),
        ("STRESS TEST (32 KB ROI @ 10 Hz = 2.62 Mbps)", heavy, SCIENCE_PACKET_BYTES_HEAVY),
    ]:
        data_per_run_mb = (SCIENCE_HZ * pkt_b * res["run_duration_s"]) / 1e6
        pure_tx_s = (data_per_run_mb * 1e6) / DOWNLINK_NET_BYTES_S
        pct_32gb = (res["peak_total_gb"] / TOTAL_STORAGE_GB) * 100.0
        print(f"--- {label} ---")
        print(f"  Data per Half-Orbit Science Run : {data_per_run_mb:.2f} MB (pure TX time: {pure_tx_s:.1f} s)")
        print(f"  Completed/Started Science Runs  : {res['science_runs']}")
        print(f"  Peak Dynamic Buffer             : {res['peak_dynamic_mb']:.2f} MB")
        print(f"  Peak Total Storage (+1.3 GB OS) : {res['peak_total_gb']:.3f} GB / {TOTAL_STORAGE_GB:.0f} GB ({pct_32gb:.2f}%)")
        print(f"  Full-Rate Active Downlink Time  : {res['active_tx_minutes']:.2f} min over {sim_days:.2f} days")
        print(f"  Avg Time to Clear Backlog       : {res['avg_clear_wait_hr']:.2f} hours")
        print(f"  Constraint Check (Overlap/Night): {res['pass_overlap_s']} s / {res['night_science_s']} s\n")

    # 3-Panel Engineering Plot
    fig, axes = plt.subplots(3, 1, figsize=(13, 9), sharex=True, gridspec_kw={"height_ratios": [0.7, 1.3, 1.3]})
    fig.suptitle("SVDsat Storage & 2 Mbps Fairbanks Downlink Simulation (Daytime-Only Science, No Pass Overlap)", fontsize=12.5, fontweight="bold")

    ax0 = axes[0]
    for s_s, e_s, _ in passes:
        ax0.axvspan(s_s / 86400.0, e_s / 86400.0, color="crimson", alpha=0.85)
    ax0.set_yticks([])
    ax0.set_ylabel("Fairbanks\nAccess")
    ax0.set_title(f"STK Fairbanks Contact Windows ({len(passes)} passes, avg {np.mean(durations_min):.1f} min/pass)", fontsize=10)

    ax1 = axes[1]
    ax1.plot(t_days, nom["stored_mb"], color="#1f77b4", lw=1.5, label="Stored Buffer (Nominal 128 B @ 10 Hz)")
    ax1.fill_between(t_days, 0, nom["stored_mb"], color="#1f77b4", alpha=0.18)
    ax1.fill_between(
        t_days, 0, max(nom["peak_dynamic_mb"] * 1.15, 0.5),
        where=nom["in_science"], color="orange", alpha=0.20, label="Science Mode Active (Daytime, 0.5 orbit)"
    )
    nom_clear_s = (SCIENCE_HZ * SCIENCE_PACKET_BYTES_NOMINAL * nom["run_duration_s"]) / DOWNLINK_NET_BYTES_S
    ax1.set_ylabel("Dynamic Buffer\n[MB]")
    ax1.set_title(f"Nominal Mode: {nom['science_runs']} runs | Peak = {nom['peak_dynamic_mb']:.2f} MB | Clears in ~{nom_clear_s:.1f} s/pass", fontsize=10)
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="upper right", fontsize=9)

    ax2 = axes[2]
    ax2.plot(t_days, heavy["total_used_gb"], color="#2ca02c", lw=1.6, label="Stress Test Total Used (32 KB ROI @ 10 Hz + 1.3 GB OS)")
    ax2.plot(t_days, nom["total_used_gb"], color="#1f77b4", lw=1.2, linestyle="--", label="Nominal Total Used (+ 1.3 GB OS)")
    ax2.axhline(TOTAL_STORAGE_GB, color="black", linestyle=":", lw=1.5, label="32 GB Total Storage Capacity")
    ax2.set_ylabel("Total Storage\n[GB]")
    ax2.set_ylim(0, TOTAL_STORAGE_GB * 1.08)
    ax2.set_title("Total Onboard Storage Occupancy vs. 32 GB Capacity", fontsize=10)
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="center right", fontsize=9)

    # Align x-axis ticks to UTC midnights
    first_midnight = (epoch_utc + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
    end_dt = epoch_utc + timedelta(seconds=num_steps * DT)
    tick_dt = first_midnight
    tick_pos, tick_lbl = [], []
    while tick_dt <= end_dt:
        tick_pos.append((tick_dt - epoch_utc).total_seconds() / 86400.0)
        tick_lbl.append(tick_dt.strftime("%d %a"))
        tick_dt += timedelta(days=1)

    ax2.set_xlabel(f"Mission Time (UTC, starting {epoch_utc.strftime('%d %b %Y %H:%M')})")
    ax2.set_xticks(tick_pos)
    ax2.set_xticklabels(tick_lbl)
    ax2.set_xlim(0, sim_days)

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()