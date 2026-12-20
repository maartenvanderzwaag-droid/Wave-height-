
import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import csv
import io

# ============================================================
# SMB WAVE GENERATION MODEL
# Sverdrup-Munk-Bretschneider
# Bretschneider duration relationship
#
# Assumptions:
# - Wind speed at 10 m
# - Constant, uniform wind
# - Deep-water formulation
# - No shallow-water corrections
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
# 1. SMB FETCH-LIMITED EQUATIONS
# ============================================================

def hs_fetch(U_kts, F_km):
    """
    Fetch-limited significant wave height (m).
    SMB equation 4.78.
    """

    U = U_kts * KNOT_TO_MS
    F = F_km * 1000.0

    F_hat = g * F / U**2

    return (
        U**2 / g
        * 0.283
        * np.tanh(0.0125 * F_hat**0.42)
    )


def ts_fetch(U_kts, F_km):
    """
    Fetch-limited significant wave period (seconds).
    SMB equation 4.79.
    """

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
    """
    Minimum wind duration for fetch-limited conditions.

    Equivalent forms:
    gt/U = 6.5882 * exp(...)
    or
    t(hours) = 0.00183 * U/g * exp(...)

    U in m/s.
    """

    U = U_kts * KNOT_TO_MS
    F = F_km * 1000.0

    F_hat = g * F / U**2

    X = np.log(F_hat)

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
# 3. INVERT DURATION RELATIONSHIP
# ============================================================

def duration_fetch_hat(U_kts, t_hr):
    """
    Convert wind duration into equivalent dimensionless fetch.

    Numerically inverts the Bretschneider relationship:

    gt/U = 6.5882 * exp(
        sqrt(0.0161*x² - 0.3692*x + 2.2024)
        + 0.8798*x
    )

    x = ln(F_hat)

    Uses numerical bisection.
    """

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
    """
    Duration-limited significant wave height (m).

    Uses equivalent fetch obtained by inverting
    the Bretschneider duration relationship.
    """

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
    """
    Duration-limited significant wave period (seconds).

    Uses the SMB fetch-limited period relationship
    evaluated at equivalent fetch.
    """

    U = U_kts * KNOT_TO_MS

    F_hat = duration_fetch_hat(U_kts, t_hr)

    ts = (
        U / g
        * 7.54
        * np.tanh(0.077 * F_hat**0.25)
    )

    return np.where(F_hat == 0, 0.0, ts)


# ============================================================
# 6. STREAMLIT INTERFACE
# ============================================================

st.title("🌊 SMB Wave Generation Calculator")

st.subheader(
    "Significant Wave Height and Period versus Wind Duration"
)

st.markdown(
    """
    Calculate wave development using the
    **Sverdrup-Munk-Bretschneider (SMB) method**.

    Wind speed is referenced to 10 m above mean sea level.
    """
)

st.info(
    "Model assumptions: constant wind speed, constant wind "
    "direction, uniform wind field and deep-water conditions."
)

# ------------------------------------------------------------
# INPUTS
# ------------------------------------------------------------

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
        value=50.0,
        step=1.0
    )

    F_km = F_val

else:

    F_val = st.number_input(
        "Effective fetch (NM)",
        min_value=0.05,
        max_value=2700.0,
        value=27.0,
        step=1.0
    )

    F_km = F_val * NM_TO_KM


T_MAX = st.slider(
    "Maximum calculation duration (hours)",
    min_value=1,
    max_value=12,
    value=4,
    step=1
)


# ============================================================
# 7. CALCULATIONS
# ============================================================

U_ms = U_kts * KNOT_TO_MS

t_hr = np.linspace(0.0, float(T_MAX), 1000)

# Fetch-limited conditions

hs_f = hs_fetch(U_kts, F_km)
ts_f = ts_fetch(U_kts, F_km)

# Duration-limited conditions

hs_d = hs_duration(U_kts, t_hr)
ts_d = ts_duration(U_kts, t_hr)

# Actual conditions: limited by fetch or duration

hs = np.minimum(hs_d, hs_f)
ts = np.minimum(ts_d, ts_f)

# Minimum duration for actual fetch

Dmin = d_min_hours(U_kts, F_km)


# ============================================================
# 8. MAIN RESULTS
# ============================================================

st.divider()

st.header("2. Wave generation results")

c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "Fetch-limited Hs",
    f"{hs_f:.3f} m"
)

c2.metric(
    "Fetch-limited Ts",
    f"{ts_f:.2f} s"
)

c3.metric(
    "Minimum duration",
    f"{Dmin:.2f} hr"
)

c4.metric(
    "Wind speed",
    f"{U_ms:.2f} m/s"
)

if Dmin <= T_MAX:

    st.success(
        f"Fetch-limited conditions are reached after "
        f"{Dmin:.2f} hours."
    )

else:

    st.warning(
        f"Duration-limited conditions persist throughout "
        f"the calculation period. Minimum duration is "
        f"{Dmin:.2f} hours."
    )


# ============================================================
# 9. SIGNIFICANT WAVE HEIGHT CHART
# ============================================================

st.divider()

st.header("3. Significant wave height development")

fig1, ax1 = plt.subplots(figsize=(11, 6))

ax1.plot(
    t_hr,
    hs,
    color="tab:blue",
    linewidth=2.8,
    label="Significant wave height Hs"
)

ax1.axhline(
    hs_f,
    color="tab:green",
    linestyle="--",
    linewidth=2,
    label=f"Fetch-limited Hs = {hs_f:.2f} m"
)

if Dmin < T_MAX:

    ax1.axvspan(
        0,
        Dmin,
        color="orange",
        alpha=0.12,
        label="Duration-limited"
    )

    ax1.axvspan(
        Dmin,
        T_MAX,
        color="green",
        alpha=0.10,
        label="Fetch-limited"
    )

    ax1.axvline(
        Dmin,
        color="red",
        linestyle="--",
        linewidth=1.5
    )

    ax1.scatter(
        [Dmin],
        [hs_f],
        color="red",
        zorder=5
    )

    ax1.annotate(
        f"Dmin = {Dmin:.2f} hr",
        xy=(Dmin, hs_f),
        xytext=(Dmin, hs_f * 0.75),
        arrowprops=dict(
            arrowstyle="->",
            color="red"
        ),
        color="red"
    )

else:

    ax1.axvspan(
        0,
        T_MAX,
        color="orange",
        alpha=0.10,
        label="Duration-limited"
    )

ax1.set_title(
    f"SMB Significant Wave Height\n"
    f"Wind = {U_kts:.1f} kt | "
    f"Fetch = {F_val:.1f} {F_unit}"
)

ax1.set_xlabel("Wind duration (hours)")
ax1.set_ylabel("Significant wave height Hs (m)")

ax1.set_xlim(0, T_MAX)
ax1.set_ylim(0, max(hs_f * 1.3, 0.5))

ax1.grid(True, alpha=0.3)
ax1.legend(loc="lower right")

fig1.tight_layout()

st.pyplot(fig1)
plt.close(fig1)


# ============================================================
# 10. SIGNIFICANT WAVE PERIOD CHART
# ============================================================

st.header("4. Significant wave period development")

fig2, ax2 = plt.subplots(figsize=(11, 5))

ax2.plot(
    t_hr,
    ts,
    color="tab:purple",
    linewidth=2.8,
    label="Significant wave period Ts"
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
        color="red",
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
ax2.legend(loc="lower right")

fig2.tight_layout()

st.pyplot(fig2)
plt.close(fig2)


# ============================================================
# 11. NUMERICAL RESULTS TABLE
# ============================================================

st.divider()

st.header("5. Numerical wave conditions")

times = [0.5, 1.0, 2.0, 3.0, 4.0]

# Include additional times if calculation exceeds 4 hours

if T_MAX > 4:
    times.extend(
        np.arange(5, T_MAX + 1, 1).tolist()
    )

times = [t for t in times if t <= T_MAX]

results = []

for t in times:

    h = float(
        np.interp(t, t_hr, hs)
    )

    p = float(
        np.interp(t, t_hr, ts)
    )

    results.append({
        "Duration (hr)": round(t, 2),
        "Hs (m)": round(h, 3),
        "Ts (s)": round(p, 3)
    })

st.dataframe(
    results,
    use_container_width=True,
    hide_index=True
)


# ============================================================
# 12. CSV DOWNLOAD
# ============================================================

output = io.StringIO()

writer = csv.DictWriter(
    output,
    fieldnames=[
        "Duration (hr)",
        "Hs (m)",
        "Ts (s)"
    ]
)

writer.writeheader()
writer.writerows(results)

st.download_button(
    label="Download wave results (CSV)",
    data=output.getvalue(),
    file_name="SMB_wave_results.csv",
    mime="text/csv"
)


# ============================================================
# 13. CALCULATION DETAILS
# ============================================================

st.divider()

with st.expander("Calculation details and assumptions"):

    st.markdown(
        f"""
        **Input conditions**

        - Wind speed: {U_kts:.2f} knots
        - Wind speed: {U_ms:.3f} m/s
        - Fetch: {F_val:.2f} {F_unit}
        - Fetch: {F_km:.3f} km
        - Calculation period: {T_MAX} hours

        **Calculated conditions**

        - Fetch-limited Hs: {hs_f:.4f} m
        - Fetch-limited Ts: {ts_f:.4f} s
        - Bretschneider minimum duration: {Dmin:.4f} hours

        **Method**

        1. SMB fetch-limited equations.
        2. Bretschneider minimum-duration equation.
        3. Numerical inversion of the dimensionless duration relationship.
        4. Equivalent-fetch calculation.
        5. Fetch and duration limitation applied to Hs and Ts.

        **Important limitations**

        - Deep-water formulation.
        - Uniform and constant wind.
        - No bathymetric limitation.
        - No wave-current interaction.
        - No pre-existing swell.
        - No wind-direction variability.
        """
    )

st.caption(
    "SMB / Bretschneider wave-generation calculator. "
    "Results are estimates under the stated assumptions."
)
