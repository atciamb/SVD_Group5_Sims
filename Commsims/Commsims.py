import csv
from datetime import datetime, timedelta
import numpy as np
import matplotlib.pyplot as plt

# =============================================================================
# 1. MISSION & HARDWARE CONFIGURATION
# =============================================================================
SIM_DAYS = 7
DT = 1.0  # Simulation time step [seconds]
EPOCH_UTC = datetime(2026, 11, 22, 0, 0, 0)

# Orbit: 500 km Sun-Synchronous Orbit (J2 nodal precession)
R_EARTH_KM = 6378.137
MU_KM3_S2 = 398600.4418
ALT_KM = 500.0
SEMI_MAJOR_AXIS_KM = R_EARTH_KM + ALT_KM
INC_DEG = 97.40
RAAN0_DEG = 327.0       # 18:00 LTAN matching STK Nov 2026 cluster timing
U0_DEG = 10.0           # Initial argument of latitude
GMST0_DEG = 60.5        # Approx GMST on 22 Nov 2026 00:00 UTC
OMEGA_EARTH_RAD_S = 7.2921159e-5
RAAN_DOT_RAD_S = np.deg2rad(0.9856) / 86400.0

ORBIT_PERIOD_S = 2.0 * np.pi * np.sqrt(SEMI_MAJOR_AXIS_KM**3 / MU_KM3_S2)
HALF_ORBIT_S = ORBIT_PERIOD_S / 2.0  # ~2838.5 s (~47.31 min)

# Ground Station: Fairbanks, Alaska
GS_LAT_DEG = 64.8378
GS_LON_DEG = -147.7164
MIN_ELEV_DEG = 10.0     # 10-degree horizon elevation mask

# Communications: 2 Mbps S-band Downlink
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

# Storage Architecture (32 GB RAID-1 microSD)
TOTAL_STORAGE_GB = 32.0
STATIC_OS_OVERHEAD_GB = 1.3              # RTOS/Linux A/B partitions, FPGA bitstreams, star catalog
ALLOW_DOWNLINK_IN_SCIENCE = False        # False = must slew patch antenna to Fairbanks in Standby


# =============================================================================
# 2. ACCESS SCHEDULE GENERATOR (MATCHES STK 500 KM SSO + FAIRBANKS 10 DEG MASK)
# =============================================================================
def generate_fairbanks_access(num_steps: int, dt: float) -> tuple[np.ndarray, np.ndarray]:
    """Computes satellite elevation over Fairbanks and boolean contact array."""
    t = np.arange(num_steps, dtype=np.float64) * dt
    n_orb = np.sqrt(MU_KM3_S2 / SEMI_MAJOR_AXIS_KM**3)

    u = np.deg2rad(U0_DEG) + n_orb * t
    raan = np.deg2rad(RAAN0_DEG) + RAAN_DOT_RAD_S * t
    inc = np.deg2rad(INC_DEG)

    # ECI position [km]
    cos_u, sin_u = np.cos(u), np.sin(u)
    cos_o, sin_o = np.cos(raan), np.sin(raan)
    cos_i, sin_i = np.cos(inc), np.sin(inc)

    x_eci = SEMI_MAJOR_AXIS_KM * (cos_o * cos_u - sin_o * sin_u * cos_i)
    y_eci = SEMI_MAJOR_AXIS_KM * (sin_o * cos_u + cos_o * sin_u * cos_i)
    z_eci = SEMI_MAJOR_AXIS_KM * (sin_u * sin_i)

    # ECI -> ECEF rotation
    gmst = np.deg2rad(GMST0_DEG) + OMEGA_EARTH_RAD_S * t
    cos_g, sin_g = np.cos(gmst), np.sin(gmst)

    x_ecef = cos_g * x_eci + sin_g * y_eci
    y_ecef = -sin_g * x_eci + cos_g * y_eci
    z_ecef = z_eci

    # Fairbanks ECEF position & local zenith unit vector
    lat = np.deg2rad(GS_LAT_DEG)
    lon = np.deg2rad(GS_LON_DEG)
    up_x = np.cos(lat) * np.cos(lon)
    up_y = np.cos(lat) * np.sin(lon)
    up_z = np.sin(lat)

    rx = x_ecef - R_EARTH_KM * up_x
    ry = y_ecef - R_EARTH_KM * up_y
    rz = z_ecef - R_EARTH_KM * up_z

    slant_range = np.sqrt(rx**2 + ry**2 + rz**2)
    sin_el = (rx * up_x + ry * up_y + rz * up_z) / slant_range
    elev_deg = np.rad2deg(np.arcsin(np.clip(sin_el, -1.0, 1.0)))

    in_contact = elev_deg >= MIN_ELEV_DEG
    return elev_deg, in_contact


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

    Returns
    -------
    in_contact : np.ndarray (bool)
        Boolean contact mask at step size `dt` (seconds).
    epoch_utc : datetime
        Reference UTC start time corresponding to index 0.
    """
    fmt = "%d %b %Y %H:%M:%S.%f"
    intervals: list[tuple[datetime, datetime]] = []

    with open(csv_path, mode="r", encoding="utf-8-sig", newline="") as f:
        for row in csv.reader(f):
            if not row:
                continue
            first_cell = row[0].strip()

            # Stop before STK's trailing Statistics footer
            if first_cell.lower() == "statistics":
                break
            # Skip header and any non-pass rows (valid passes start with numeric Access ID)
            if not first_cell.isdigit() or len(row) < 3:
                continue

            t_start = datetime.strptime(row[1].strip(), fmt)
            t_stop = datetime.strptime(row[2].strip(), fmt)
            intervals.append((t_start, t_stop))

    if not intervals:
        raise ValueError(f"No valid STK access intervals found in {csv_path}")

    # Default epoch to 00:00:00 UTC on the first pass's date (21 Nov 2026 for this file)
    if epoch_utc is None:
        first_dt = intervals[0][0]
        epoch_utc = datetime(first_dt.year, first_dt.month, first_dt.day, 0, 0, 0)

    # Default array length to cover through the end of the final pass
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


def extract_passes(in_contact: np.ndarray, dt: float) -> list[tuple[float, float, float]]:
    """Returns list of (start_s, end_s, duration_s) for each access pass."""
    padded = np.concatenate(([False], in_contact, [False]))
    starts = np.where(~padded[:-1] & padded[1:])[0]
    ends = np.where(padded[:-1] & ~padded[1:])[0]
    return [(s * dt, e * dt, (e - s) * dt) for s, e in zip(starts, ends)]


# =============================================================================
# 3. STORAGE & DOWNLINK STATE-MACHINE SIMULATION
# =============================================================================
def run_storage_sim(
    in_contact: np.ndarray,
    science_packet_bytes: float,
    dt: float = DT,
) -> dict:
    """
    Simulates storage occupancy over time:
      - Science Mode: 10 Hz for half an orbit (~47.31 min).
      - Rule: Activated only ONCE before backlog is completely cleared to 0 B.
      - Standby Mode: 1 attitude packet every 10 s (0.1 Hz).
      - Downlink: 2 Mbps (scaled by PROTOCOL_EFFICIENCY) during Fairbanks passes.
    """
    n = len(in_contact)
    science_bytes_s = SCIENCE_HZ * science_packet_bytes

    stored_bytes = np.zeros(n, dtype=np.float64)
    in_science = np.zeros(n, dtype=bool)
    downlink_active = np.zeros(n, dtype=bool)

    buf = 0.0
    state = "STANDBY"
    science_timer = 0.0
    science_pending_clear = False
    science_runs = 0
    total_downlinked_bytes = 0.0
    clearance_durations_s = []
    run_end_time = None

    for i in range(n):
        contact = bool(in_contact[i])

        # Trigger Science Mode only when in Standby, backlog is cleared, and not in a ground pass
        if state == "STANDBY" and (not science_pending_clear) and (not contact):
            state = "SCIENCE"
            science_timer = 0.0
            science_pending_clear = True
            science_runs += 1

        if state == "SCIENCE":
            in_science[i] = True
            buf += science_bytes_s * dt
            science_timer += dt

            if contact and ALLOW_DOWNLINK_IN_SCIENCE and buf > 0.0:
                tx = min(buf, DOWNLINK_NET_BYTES_S * dt)
                buf -= tx
                total_downlinked_bytes += tx
                downlink_active[i] = True

            if science_timer >= HALF_ORBIT_S:
                state = "STANDBY"
                run_end_time = i * dt
        else:
            # Standby Mode: 1 attitude record every 10 seconds
            buf += STANDBY_BYTES_S * dt

            if contact and buf > 0.0:
                tx = min(buf, DOWNLINK_NET_BYTES_S * dt)
                buf -= tx
                total_downlinked_bytes += tx
                downlink_active[i] = True

            # Backlog cleared -> allow next Science Mode activation after pass ends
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
        "peak_dynamic_mb": float(np.max(stored_bytes) / 1e6),
        "peak_total_gb": float(STATIC_OS_OVERHEAD_GB + np.max(stored_bytes) / 1e9),
        "total_downlinked_mb": total_downlinked_bytes / 1e6,
        "avg_clear_wait_hr": float(np.mean(clearance_durations_s) / 3600.0) if clearance_durations_s else np.nan,
        "active_tx_minutes": float((total_downlinked_bytes / DOWNLINK_NET_BYTES_S) / 60.0),
    }


# =============================================================================
# 4. RUN & PLOT RESULTS
# =============================================================================
def main():
    csv_path = "Facility-AccessFacitily-Sensor-Dish-To-Satellite-SVDsat_Access.csv"

    # Load exact Fairbanks passes from STK CSV
    in_contact, epoch_utc = load_stk_access_csv(csv_path,dt=DT,epoch_utc=datetime(2026, 11, 21, 17, 0, 0),)
    num_steps = len(in_contact)
    sim_days = (num_steps * DT) / 86400.0
    t_days = (np.arange(num_steps) * DT) / 86400.0

    passes = extract_passes(in_contact, DT)
    durations_min = [p[2] / 60.0 for p in passes]

    # Run Nominal (128 B @ 10 Hz) and Heavy Stress-Test (32 KB raw ROI @ 10 Hz)
    nom = run_storage_sim(in_contact, SCIENCE_PACKET_BYTES_NOMINAL, DT)
    heavy = run_storage_sim(in_contact, SCIENCE_PACKET_BYTES_HEAVY, DT)

    # Console Summary
    print(f"=== 500 km SSO -> Fairbanks (10 deg mask) | {sim_days:.1f}-Day Simulation ===")
    print(f"Orbital Period: {ORBIT_PERIOD_S/60:.2f} min | Half-Orbit Science: {HALF_ORBIT_S/60:.2f} min")
    print(f"Total Passes: {len(passes)} ({len(passes)/sim_days:.1f}/day)")
    print(f"Pass Duration: min={min(durations_min):.2f} min, avg={np.mean(durations_min):.2f} min, max={max(durations_min):.2f} min")
    print(f"Total Contact Time: {sum(durations_min):.1f} min ({sum(durations_min)/sim_days:.1f} min/day)")
    print(f"Net Downlink Speed: {DOWNLINK_NET_BYTES_S*8/1e6:.2f} Mbps ({DOWNLINK_NET_BYTES_S/1e3:.1f} KB/s)\n")

    for label, res, pkt_b in [
        ("NOMINAL (128 B @ 10 Hz = 10.24 kbps)", nom, SCIENCE_PACKET_BYTES_NOMINAL),
        ("STRESS TEST (32 KB ROI @ 10 Hz = 2.62 Mbps)", heavy, SCIENCE_PACKET_BYTES_HEAVY),
    ]:
        data_per_run_mb = (SCIENCE_HZ * pkt_b * HALF_ORBIT_S) / 1e6
        pure_tx_s = (data_per_run_mb * 1e6) / DOWNLINK_NET_BYTES_S
        pct_32gb = (res["peak_total_gb"] / TOTAL_STORAGE_GB) * 100.0
        print(f"--- {label} ---")
        print(f"  Data per Half-Orbit Science Run : {data_per_run_mb:.2f} MB (pure TX time: {pure_tx_s:.1f} s)")
        print(f"  Completed/Started Science Runs  : {res['science_runs']}")
        print(f"  Peak Dynamic Buffer             : {res['peak_dynamic_mb']:.2f} MB")
        print(f"  Peak Total Storage (+1.3 GB OS) : {res['peak_total_gb']:.3f} GB / {TOTAL_STORAGE_GB:.0f} GB ({pct_32gb:.2f}%)")
        print(f"  Total Active Downlink Time      : {res['active_tx_minutes']:.2f} min over {sim_days:.1f} days")
        print(f"  Avg Time to Clear Backlog       : {res['avg_clear_wait_hr']:.2f} hours\n")

    # 3-Panel Engineering Plot
    fig, axes = plt.subplots(3, 1, figsize=(13, 9), sharex=True, gridspec_kw={"height_ratios": [0.7, 1.3, 1.3]})
    fig.suptitle("SVDsat Storage & 2 Mbps Fairbanks Downlink Simulation (500 km SSO, 10° Mask)", fontsize=13, fontweight="bold")

    # Panel 1: Access Timeline (STK-style red ticks)
    ax0 = axes[0]
    for s_s, e_s, _ in passes:
        ax0.axvspan(s_s / 86400.0, e_s / 86400.0, color="crimson", alpha=0.85)
    ax0.set_yticks([])
    ax0.set_ylabel("Fairbanks\nAccess")
    ax0.set_title(f"Ground Station Contact Windows ({len(passes)} passes, avg {np.mean(durations_min):.1f} min/pass)", fontsize=10)

    # Panel 2: Nominal 10 Hz Telemetry Buffer
    ax1 = axes[1]
    ax1.plot(t_days, nom["stored_mb"], color="#1f77b4", lw=1.5, label="Stored Buffer (Nominal 128 B @ 10 Hz)")
    ax1.fill_between(t_days, 0, nom["stored_mb"], color="#1f77b4", alpha=0.18)
    ax1.fill_between(
        t_days, 0, ax1.get_ylim()[1] * 1.15,
        where=nom["in_science"], color="orange", alpha=0.15, label="Science Mode Active (0.5 orbit)"
    )
    ax1.set_ylabel("Dynamic Buffer\n[MB]")
    nom_clear_s = (SCIENCE_HZ * SCIENCE_PACKET_BYTES_NOMINAL * HALF_ORBIT_S) / DOWNLINK_NET_BYTES_S
    ax1.set_title(f"Nominal Mode: Peak = {nom['peak_dynamic_mb']:.2f} MB | Clears in ~{nom_clear_s:.1f} s per pass", fontsize=10)
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="upper right", fontsize=9)

    # Panel 3: Heavy Stress Test vs. 32 GB Limit
    ax2 = axes[2]
    ax2.plot(t_days, heavy["total_used_gb"], color="#2ca02c", lw=1.6, label="Stress Test Total Used (32 KB ROI @ 10 Hz + 1.3 GB OS)")
    ax2.plot(t_days, nom["total_used_gb"], color="#1f77b4", lw=1.2, linestyle="--", label="Nominal Total Used (+ 1.3 GB OS)")
    ax2.axhline(TOTAL_STORAGE_GB, color="black", linestyle=":", lw=1.5, label="32 GB Total Storage Capacity")
    ax2.set_ylabel("Total Storage\n[GB]")
    ax2.set_ylim(0, TOTAL_STORAGE_GB * 1.08)
    ax2.set_title("Total Onboard Storage Occupancy vs. 32 GB Capacity", fontsize=10)
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="center right", fontsize=9)

    # Format X-axis to match STK CSV start date (21 Nov 2026) and span
    ax2.set_xlabel(f"Mission Time (UTC Days from {epoch_utc.strftime('%d %b %Y')})")
    day_ticks = np.arange(0, int(np.ceil(sim_days)) + 1)
    day_labels = [(epoch_utc + timedelta(days=int(d))).strftime("%d %a") for d in day_ticks]
    ax2.set_xticks(day_ticks)
    ax2.set_xticklabels(day_labels)
    ax2.set_xlim(0, sim_days)

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()