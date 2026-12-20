
import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import csv
import io

# ============================================================
# SMB WAVE GENERATION AND DEPTH-LIMITED BREAKING
# ============================================================

st.set_page_config(
    page_title="SMB Wave Calculator",
    page_icon="🌊",
    layout="wide"
)

g = 9.81
KNOT_TO_MS = 0.514444
NM_TO_KM = 1.852


# ============================================================
# 1. FETCH-LIMITED SMB EQUATIONS
# ============================================================

def hs_fetch(U_kts, F_km):

    U = U_kts * KNOT_TO_MS
    F = F_km * 1000.0

    F_hat = g * F / U**2

    return (
        U**2 / g
        * 0.283
        * np.tanh(0.0125 * F_hat**0.42)
    )


def ts_fetch(U_kts, F_km):

    U = U_kts * KNOT_TO_MS
    F = F_km * 1000.0

    F_hat = g * F / U**2

    return (
        U / g
        * 7.54
        * np.tanh(0.077 * F_hat**0.25)
    )


# ============================================================
# 2. BRETSCHNEIDER MINIMUM DURATION
# ============================================================

def d_min_hours(U_kts, F_km):

    U = U_kts * KNOT_TO_MS
    F = F_km * 1000.0

    X = np.log(g * F / U**2)

    exponent = (
        np.sqrt(
            0.0161 * X**2
            - 0.3692 * X
            + 2.2024
        )
        + 0.8798 * X
    )

    return (
        0.00183 * U / g
        * np.exp(exponent)
    )


# ============================================================
# 3. INVERSE BRETSCHNEIDER DURATION RELATIONSHIP
# ============================================================

def duration_fetch_hat(U_kts, t_hr):

    U = U_kts * KNOT_TO_MS

    t = np.asarray(t_hr, dtype=float)

    tau = g * t * 3600.0 / U

    result = np.zeros_like(t)

    valid = tau > 0

    if not np.any(valid):
        return result

    target = np.log(tau[valid] / 6.5882)

    low = np.full_like(target, -100.0)
    high = np.full_like(target, 100.0)

    for _ in range(100):

        mid = (low + high) / 2.0

        exponent = (
            np.sqrt(
                0.0161 * mid**2
                - 0.3692 * mid
                + 2.2024
            )
            + 0.8798 * mid
        )

        below = exponent < target

        low = np.where(below, mid, low)
        high = np.where(below, high, mid)

    result[valid] = np.exp((low + high) / 2.0)

    return result


# ============================================================
# 4. DURATION-LIMITED WAVE HEIGHT
# ============================================================

def hs_duration(U_kts, t_hr):

    U = U_kts * KNOT_TO_MS

    F_hat = duration_fetch_hat(U_kts, t_hr)

    hs = (
        U**2 / g
        * 0.283
        * np.tanh(0.0125 * F_hat**0.42)
    )

    return np.where(F_hat == 0, 0.0, hs)


# ============================================================
# 5. DURATION-LIMITED WAVE PERIOD
# ============================================================

def ts_duration(U_kts, t_hr):

    U = U_kts * KNOT_TO_MS

    F_hat = duration_fetch_hat(U_kts, t_hr)

    ts = (
        U / g
        * 7.54
        * np.tanh(0.077 * F_hat**0.25)
    )

    return np.where(F_hat == 0, 0.0, ts)


# ============================================================
# 6. DEPTH-LIMITED SIGNIFICANT WAVE HEIGHT
# ============================================================

def hs_depth_limited(depth_m, gamma_br=0.55):
    """
    Approximate depth-limited significant wave height.

    Hs_limit = gamma_br * water depth

    gamma_br default 0.55 for irregular waves.
    This is an empirical local breaking limit.
    """

    return gamma_br * depth_m


# ============================================================
# 7. STREAMLIT INTERFACE
# ============================================================

st.title("🌊 SMB Wave Generation Calculator")

st.subheader(
    "Wave Height, Wave Period and Depth-Limited Breaking"
)

st.markdown(
    """
    Calculate wave growth using the
    **Sverdrup-Munk-Bretschneider method**,
    including an empirical depth-limited breaking criterion.
    """
)

st.info(
    "Wind speed is referenced to 10 m above mean sea level. "
    "The SMB equations assume uniform, constant wind conditions."
)


# ============================================================
# 8. INPUT PARAMETERS
# ============================================================

st.header("1. Environmental inputs")

col1, col2 = st.columns(2)

with col1:

    U_kts = st.number_input(
        "Wind speed at 10 m (knots)",
        min_value=0.1,
        max_value=100.0,
        value=20.0,
        step=1.0
    )

with col2:

    F_unit = st.selectbox(
        "Fetch unit",
        ["km", "NM"]
    )

if F_unit == "km":

    F_val = st.number_input(
        "Effective fetch (km)",
        min_value=0.1,
        max_value=5000.0,
        value=50.0
    )

    F_km = F_val

else:

    F_val = st.number_input(
        "Effective fetch (NM)",
        min_value=0.05,
        max_value=2700.0,
        value=27.0
    )

    F_km = F_val * NM_TO_KM


# ------------------------------------------------------------
# DEPTH INPUTS
# ------------------------------------------------------------

st.subheader("Water depth and wave breaking")

depth_m = st.number_input(
    "Water depth at the breaking location (m)",
    min_value=0.1,
    max_value=100.0,
    value=5.0,
    step=0.5
)

gamma_br = st.slider(
    "Significant-wave breaker index (gamma)",
    min_value=0.40,
    max_value=0.80,
    value=0.55,
    step=0.01,
    help=(
        "Typical significant-wave values are approximately "
        "0.5–0.6. The appropriate value depends on wave "
        "period and seabed slope."
    )
)

T_MAX = st.slider(
    "Maximum calculation duration (hours)",
    min_value=1,
    max_value=12,
    value=4
)


# ============================================================
# 9. CALCULATIONS
# ============================================================

t_hr = np.linspace(0.0, float(T_MAX), 1000)

# Fetch-limited conditions

hs_f = hs_fetch(U_kts, F_km)
ts_f = ts_fetch(U_kts, F_km)

# Duration-limited conditions

hs_d = hs_duration(U_kts, t_hr)
ts_d = ts_duration(U_kts, t_hr)

# Depth-limited significant wave height

hs_b = hs_depth_limited(depth_m, gamma_br)

# Combined wave height

hs_fd = np.minimum(hs_d, hs_f)

hs = np.minimum(hs_fd, hs_b)

# Wave period: SMB duration/fetch estimate.
# No depth-dependent period transformation is included.

ts = np.minimum(ts_d, ts_f)

# Bretschneider minimum duration

Dmin = d_min_hours(U_kts, F_km)

# Limiting mechanism at the end of the calculation

if hs_b <= hs_f and hs_b <= hs_d[-1]:
    limiting_condition = "Depth-limited"
elif hs_f <= hs_d[-1]:
    limiting_condition = "Fetch-limited"
else:
    limiting_condition = "Duration-limited"


# ============================================================
# 10. MAIN RESULTS
# ============================================================

st.divider()

st.header("2. Wave generation results")

c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "Fetch-limited Hs",
    f"{hs_f:.3f} m"
)

c2.metric(
    "Depth-limited Hs",
    f"{hs_b:.3f} m"
)

c3.metric(
    "Fetch-limited Ts",
    f"{ts_f:.2f} s"
)

c4.metric(
    "Minimum duration",
    f"{Dmin:.2f} hr"
)

st.metric(
    "Combined Hs at end of calculation",
    f"{hs[-1]:.3f} m",
    help="Minimum of duration, fetch and depth limits."
)

st.write(
    f"**Limiting condition at {T_MAX} hours:** "
    f"{limiting_condition}"
)

if hs_b < hs_f:

    st.warning(
        "Depth limitation is below the fetch-limited wave "
        "height. Depth-induced breaking may therefore "
        "limit the achievable significant wave height."
    )

else:

    st.info(
        "The depth-limited wave height is above the "
        "fetch-limited wave height. Fetch or duration "
        "currently controls the calculated wave height."
    )

if Dmin > T_MAX:

    st.warning(
        f"The sea remains duration-limited at the end "
        f"of the {T_MAX}-hour calculation period."
    )


# ============================================================
# 11. SIGNIFICANT WAVE HEIGHT CHART
# ============================================================

st.divider()

st.header("3. Significant wave height development")

fig1, ax1 = plt.subplots(figsize=(11, 6))

ax1.plot(
    t_hr,
    hs,
    color="tab:blue",
    linewidth=3,
    label="Combined significant wave height"
)

ax1.plot(
    t_hr,
    hs_fd,
    color="tab:gray",
    linestyle=":",
    linewidth=1.8,
    label="SMB duration/fetch wave height"
)

ax1.axhline(
    hs_f,
    color="tab:green",
    linestyle="--",
    linewidth=2,
    label=f"Fetch limit = {hs_f:.2f} m"
)

ax1.axhline(
    hs_b,
    color="tab:red",
    linestyle="-.",
    linewidth=2,
    label=f"Depth limit = {hs_b:.2f} m"
)

if Dmin < T_MAX:

    ax1.axvline(
        Dmin,
        color="orange",
        linestyle="--",
        linewidth=1.5,
        label=f"Minimum duration = {Dmin:.2f} hr"
    )

ax1.set_title(
    f"SMB Wave Height with Depth Limitation\n"
    f"Wind = {U_kts:.1f} kt | "
    f"Fetch = {F_val:.1f} {F_unit} | "
    f"Depth = {depth_m:.1f} m"
)

ax1.set_xlabel("Wind duration (hours)")
ax1.set_ylabel("Significant wave height Hs (m)")

ax1.set_xlim(0, T_MAX)

ax1.set_ylim(
    0,
    max(hs_f, hs_b, hs[-1]) * 1.3 + 0.1
)

ax1.grid(True, alpha=0.3)
ax1.legend(loc="lower right")

fig1.tight_layout()

st.pyplot(fig1)
plt.close(fig1)


# ============================================================
# 12. SIGNIFICANT WAVE PERIOD CHART
# ============================================================

st.header("4. Significant wave period development")

fig2, ax2 = plt.subplots(figsize=(11, 5))

ax2.plot(
    t_hr,
    ts,
    color="tab:purple",
    linewidth=2.8,
    label="SMB significant wave period"
)

ax2.axhline(
    ts_f,
    color="tab:green",
    linestyle="--",
    linewidth=2,
    label=f"Fetch-limited Ts = {ts_f:.2f} s"
)

if Dmin < T_MAX:

    ax2.axvline(
        Dmin,
        color="orange",
        linestyle="--",
        linewidth=1.5,
        label=f"Dmin = {Dmin:.2f} hr"
    )

ax2.set_title("Significant Wave Period versus Wind Duration")

ax2.set_xlabel("Wind duration (hours)")
ax2.set_ylabel("Significant wave period Ts (seconds)")

ax2.set_xlim(0, T_MAX)
ax2.set_ylim(0, max(ts_f * 1.3, 0.5))

ax2.grid(True, alpha=0.3)
ax2.legend()

fig2.tight_layout()

st.pyplot(fig2)
plt.close(fig2)


# ============================================================
# 13. NUMERICAL RESULTS TABLE
# ============================================================

st.divider()

st.header("5. Numerical wave conditions")

times = np.arange(
    0.5,
    T_MAX + 0.01,
    0.5
)

results = []

for t in times:

    h_duration = float(
        np.interp(t, t_hr, hs_d)
    )

    h_combined = float(
        np.interp(t, t_hr, hs)
    )

    period = float(
        np.interp(t, t_hr, ts)
    )

    results.append({
        "Time (hr)": round(t, 2),
        "Hs duration/fetch (m)": round(
            min(h_duration, hs_f), 3
        ),
        "Hs depth limit (m)": round(hs_b, 3),
        "Combined Hs (m)": round(h_combined, 3),
        "Ts (s)": round(period, 3)
    })

st.dataframe(
    results,
    use_container_width=True,
    hide_index=True
)


# ============================================================
# 14. CSV DOWNLOAD
# ============================================================

output = io.StringIO()

writer = csv.DictWriter(
    output,
    fieldnames=list(results[0].keys())
)

writer.writeheader()
writer.writerows(results)

st.download_button(
    label="Download wave results (CSV)",
    data=output.getvalue(),
    file_name="SMB_depth_limited_wave_results.csv",
    mime="text/csv"
)


# ============================================================
# 15. CALCULATION DETAILS
# ============================================================

st.divider()

with st.expander("Calculation details and assumptions"):

    st.markdown(
        f"""
        ### Environmental inputs

        - Wind speed: {U_kts:.2f} knots
        - Wind speed: {U_kts * KNOT_TO_MS:.3f} m/s
        - Fetch: {F_km:.2f} km
        - Water depth: {depth_m:.2f} m
        - Breaker index: {gamma_br:.2f}

        ### Wave parameters

        - Fetch-limited Hs: {hs_f:.3f} m
        - Fetch-limited Ts: {ts_f:.3f} s
        - Depth-limited Hs: {hs_b:.3f} m
        - Bretschneider Dmin: {Dmin:.3f} hours
        - Combined Hs at end: {hs[-1]:.3f} m

        ### Depth limitation

        Hs_depth = gamma_br × depth

        ### Combined wave height

        Hs = min(Hs_duration, Hs_fetch, Hs_depth)

        ### Model limitations

        - Deep-water SMB wave generation equations.
        - No shoaling transformation.
        - No refraction.
        - No bottom-friction dissipation.
        - No wave-current interaction.
        - No pre-existing swell.
        - No detailed surf-zone modelling.
        - Wave period is not depth-transformed.
        """
    )

st.caption(
    "SMB / Bretschneider wave-generation model with "
    "empirical depth-limited significant wave height."
)
