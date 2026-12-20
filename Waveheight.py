
import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import csv
import io
import math

# ==================================================
# CONSTANTS
# ==================================================

G = 9.81
GAMMA_BR = 0.55

KNOT_TO_MS = 0.514444
NM_TO_M = 1852.0
KM_TO_M = 1000.0

# Representative Beaufort wind speeds (m/s)
BEAUFORT_MS = {
    0: 0.0,
    1: 0.9,
    2: 2.45,
    3: 4.4,
    4: 6.7,
    5: 9.35,
    6: 12.3,
    7: 15.5,
    8: 18.95,
    9: 22.6,
    10: 26.45,
    11: 30.55,
    12: 33.5
}


# ==================================================
# UNIT CONVERSIONS
# ==================================================

def wind_to_ms(value, unit):

    if unit == "m/s":
        return value

    elif unit == "knots":
        return value * KNOT_TO_MS

    elif unit == "Beaufort":
        return BEAUFORT_MS[int(value)]

    raise ValueError("Unknown wind unit")


def fetch_to_m(value, unit):

    if unit == "km":
        return value * KM_TO_M

    elif unit == "nautical miles":
        return value * NM_TO_M

    raise ValueError("Unknown fetch unit")


# ==================================================
# SMB FETCH-LIMITED EQUATIONS
# ==================================================

def hs_fetch(U, F):
    """Fetch-limited significant wave height (m)."""

    if U <= 0 or F <= 0:
        return 0.0

    X = G * F / U**2

    return (
        (U**2 / G)
        * 0.283
        * np.tanh(0.0125 * X**0.42)
    )


def ts_fetch(U, F):
    """Fetch-limited significant wave period (seconds)."""

    if U <= 0 or F <= 0:
        return 0.0

    X = G * F / U**2

    return (
        (U / G)
        * 7.54
        * np.tanh(0.077 * X**0.25)
    )


# ==================================================
# SMB MINIMUM DURATION EQUATION
# ==================================================

def minimum_duration_hours(U, log_X):
    """
    Minimum wind duration in hours.

    log_X = ln(gF/U²)
    """

    exponent_term = (
        0.0161 * log_X**2
        - 0.3692 * log_X
        + 2.2024
    )

    if exponent_term < 0:
        return float("inf")

    exponent = (
        math.sqrt(exponent_term)
        + 0.8798 * log_X
    )

    try:
        return (
            0.00183
            * (U / G)
            * math.exp(exponent)
        )

    except OverflowError:
        return float("inf")


# ==================================================
# INVERT DURATION EQUATION
# ==================================================

def equivalent_fetch_from_duration(U, duration_hours):
    """
    Calculates equivalent dimensionless fetch
    corresponding to the entered wind duration.
    """

    if U <= 0 or duration_hours <= 0:
        return 0.0

    low = -50.0
    high = 50.0

    if minimum_duration_hours(U, low) > duration_hours:
        return 0.0

    for _ in range(150):

        mid = (low + high) / 2

        calculated_duration = minimum_duration_hours(
            U, mid
        )

        if calculated_duration < duration_hours:
            low = mid
        else:
            high = mid

    log_X = (low + high) / 2

    return math.exp(log_X)


# ==================================================
# DEPTH-LIMITED WAVE HEIGHT
# ==================================================

def hs_depth_limited(depth_m):
    """Fixed significant breaker index of 0.55."""

    return GAMMA_BR * depth_m


# ==================================================
# STREAMLIT PAGE
# ==================================================

st.set_page_config(
    page_title="SMB Wave Height Calculator",
    page_icon="🌊",
    layout="wide"
)

st.title("SMB Wave Height Calculator")

st.write(
    "Calculate significant wave height and wave period "
    "using SMB fetch-limited, duration-limited and "
    "depth-limited methods."
)

st.info(
    "The significant breaker index is fixed at 0.55."
)


# ==================================================
# USER INPUTS
# ==================================================

st.sidebar.header("Input parameters")


# --------------------------------------------------
# WIND UNIT - DEFAULT KNOTS
# --------------------------------------------------

wind_unit = st.sidebar.selectbox(
    "Wind speed unit",
    ["knots", "m/s", "Beaufort"],
    index=0
)

if wind_unit == "knots":

    wind_input = st.sidebar.number_input(
        "Wind speed (knots)",
        min_value=0.1,
        max_value=200.0,
        value=19.4,
        step=1.0
    )

elif wind_unit == "m/s":

    wind_input = st.sidebar.number_input(
        "Wind speed (m/s)",
        min_value=0.1,
        max_value=100.0,
        value=10.0,
        step=0.5
    )

else:

    wind_input = st.sidebar.selectbox(
        "Beaufort force",
        list(range(13)),
        index=5
    )


# Convert wind speed to m/s
U = wind_to_ms(wind_input, wind_unit)


# --------------------------------------------------
# FETCH UNIT - DEFAULT NAUTICAL MILES
# --------------------------------------------------

fetch_unit = st.sidebar.selectbox(
    "Fetch distance unit",
    ["nautical miles", "km"],
    index=0
)

if fetch_unit == "nautical miles":

    fetch_input = st.sidebar.number_input(
        "Fetch length (nautical miles)",
        min_value=0.01,
        max_value=10000.0,
        value=5.4,
        step=0.5
    )

else:

    fetch_input = st.sidebar.number_input(
        "Fetch length (km)",
        min_value=0.01,
        max_value=10000.0,
        value=10.0,
        step=1.0
    )


# Convert fetch to metres
fetch_m = fetch_to_m(fetch_input, fetch_unit)


# --------------------------------------------------
# WIND DURATION
# --------------------------------------------------

duration_hours = st.sidebar.number_input(
    "Wind duration (hours)",
    min_value=0.01,
    max_value=1000.0,
    value=6.0,
    step=0.5
)


# --------------------------------------------------
# WATER DEPTH
# --------------------------------------------------

depth_m = st.sidebar.number_input(
    "Water depth at breaking location (m)",
    min_value=0.1,
    max_value=1000.0,
    value=5.0,
    step=0.5
)


# ==================================================
# DISPLAY CONVERTED INPUTS
# ==================================================

st.subheader("Converted input values")

input_col1, input_col2, input_col3 = st.columns(3)

with input_col1:
    st.metric(
        "Wind speed",
        f"{U:.2f} m/s"
    )

with input_col2:
    st.metric(
        "Fetch",
        f"{fetch_m / 1000:.2f} km"
    )

with input_col3:
    st.metric(
        "Fetch",
        f"{fetch_m / NM_TO_M:.2f} NM"
    )


if U <= 0:
    st.error(
        "Wind speed must be greater than zero. "
        "Beaufort 0 represents calm conditions."
    )
    st.stop()


# ==================================================
# FETCH-LIMITED RESULTS
# ==================================================

hs_f = hs_fetch(U, fetch_m)
ts_f = ts_fetch(U, fetch_m)


# ==================================================
# DURATION-LIMITED RESULTS
# ==================================================

dimensionless_fetch_duration = (
    equivalent_fetch_from_duration(
        U,
        duration_hours
    )
)

fetch_duration_m = (
    dimensionless_fetch_duration
    * U**2 / G
)

hs_d = hs_fetch(U, fetch_duration_m)
ts_d = ts_fetch(U, fetch_duration_m)


# ==================================================
# DEPTH-LIMITED RESULTS
# ==================================================

hs_b = hs_depth_limited(depth_m)


# ==================================================
# FINAL SIGNIFICANT WAVE HEIGHT
# ==================================================

hs = min(
    hs_f,
    hs_d,
    hs_b
)


# ==================================================
# FINAL SIGNIFICANT WAVE PERIOD
# ==================================================

# Period is limited by fetch and duration.
# No shallow-water period transformation is applied.

ts = min(
    ts_f,
    ts_d
)


# ==================================================
# LIMITING CONDITION
# ==================================================

if hs_b <= hs_f and hs_b <= hs_d:

    limiting_condition = "Depth-limited"

elif hs_d <= hs_f:

    limiting_condition = "Duration-limited"

else:

    limiting_condition = "Fetch-limited"


# ==================================================
# RESULTS
# ==================================================

st.header("Calculation results")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        "Significant wave height",
        f"{hs:.2f} m"
    )

with col2:
    st.metric(
        "Significant wave period",
        f"{ts:.2f} s"
    )

with col3:
    st.metric(
        "Limiting condition",
        limiting_condition
    )


# ==================================================
# WAVE HEIGHT TABLE
# ==================================================

st.subheader("Wave height limits")

height_results = {
    "Calculation": [
        "Fetch-limited wave height",
        "Duration-limited wave height",
        "Depth-limited wave height",
        "Final significant wave height"
    ],

    "Significant wave height (m)": [
        round(hs_f, 3),
        round(hs_d, 3),
        round(hs_b, 3),
        round(hs, 3)
    ]
}

st.table(height_results)


# ==================================================
# WAVE PERIOD TABLE
# ==================================================

st.subheader("Wave period limits")

period_results = {
    "Calculation": [
        "Fetch-limited wave period",
        "Duration-limited wave period",
        "Final significant wave period"
    ],

    "Wave period (s)": [
        round(ts_f, 3),
        round(ts_d, 3),
        round(ts, 3)
    ]
}

st.table(period_results)


# ==================================================
# DEPTH LIMITATION
# ==================================================

st.subheader("Depth limitation")

st.write(
    f"Fixed significant breaker index: "
    f"**{GAMMA_BR:.2f}**"
)

st.write(
    f"Water depth at breaking location: "
    f"**{depth_m:.2f} m**"
)

st.write(
    f"Depth-limited significant wave height: "
    f"**{GAMMA_BR:.2f} × {depth_m:.2f} "
    f"= {hs_b:.2f} m**"
)


# ==================================================
# FETCH RANGE FOR CHARTS
# ==================================================

max_fetch = max(
    fetch_m * 1.5,
    fetch_duration_m * 1.5,
    100.0
)

fetch_values = np.linspace(
    1.0,
    max_fetch,
    250
)


# ==================================================
# WAVE HEIGHT CHART - ALL LIMITS ENFORCED
# ==================================================

hs_fetch_curve = np.array([
    hs_fetch(U, F)
    for F in fetch_values
])

# Constant duration limitation
hs_duration_limit_curve = np.full(
    len(fetch_values),
    hs_d
)

# Constant depth limitation
hs_depth_limit_curve = np.full(
    len(fetch_values),
    hs_b
)

# Final curve cannot exceed any limitation
hs_final_curve = np.minimum.reduce([
    hs_fetch_curve,
    hs_duration_limit_curve,
    hs_depth_limit_curve
])

# Values at selected fetch
selected_hs_fetch = hs_fetch(U, fetch_m)

selected_hs_final = min(
    selected_hs_fetch,
    hs_d,
    hs_b
)

fig1, ax1 = plt.subplots(figsize=(10, 5))

# Fetch-limited curve
ax1.plot(
    fetch_values / 1000,
    hs_fetch_curve,
    label="Fetch-limited Hs",
    linewidth=2
)

# Duration limit
ax1.axhline(
    hs_d,
    linestyle="--",
    label=f"Duration limit = {hs_d:.2f} m"
)

# Depth limit
ax1.axhline(
    hs_b,
    linestyle="--",
    label=f"Depth limit = {hs_b:.2f} m"
)

# Final significant wave height
ax1.plot(
    fetch_values / 1000,
    hs_final_curve,
    label="Final significant Hs",
    linewidth=3
)

# Selected fetch
ax1.axvline(
    fetch_m / 1000,
    linestyle=":",
    label="Selected fetch"
)

# Selected final wave height
ax1.scatter(
    [fetch_m / 1000],
    [selected_hs_final],
    marker="o",
    s=80,
    zorder=5,
    label=f"Final Hs = {selected_hs_final:.2f} m"
)

ax1.set_xlabel("Fetch (km)")
ax1.set_ylabel("Significant wave height (m)")
ax1.set_title(
    "SMB Significant Wave Height - All Limits Applied"
)

ax1.set_ylim(bottom=0)
ax1.grid(True)
ax1.legend()

st.pyplot(fig1)
plt.close(fig1)


# ==================================================
# WAVE PERIOD CHART
# ==================================================

ts_fetch_curve = np.array([
    ts_fetch(U, F)
    for F in fetch_values
])

ts_final_curve = np.minimum(
    ts_fetch_curve,
    ts_d
)

fig2, ax2 = plt.subplots(figsize=(10, 5))

ax2.plot(
    fetch_values / 1000,
    ts_fetch_curve,
    label="Fetch-limited period",
    linewidth=2
)

ax2.axhline(
    ts_d,
    linestyle="--",
    label=f"Duration period limit = {ts_d:.2f} s"
)

ax2.plot(
    fetch_values / 1000,
    ts_final_curve,
    label="Final significant period",
    linewidth=3
)

ax2.axvline(
    fetch_m / 1000,
    linestyle=":",
    label="Selected fetch"
)

ax2.scatter(
    [fetch_m / 1000],
    [ts],
    zorder=5,
    label=f"Final Ts = {ts:.2f} s"
)

ax2.set_xlabel("Fetch (km)")
ax2.set_ylabel("Significant wave period (s)")
ax2.set_title("Significant Wave Period versus Fetch")

ax2.set_ylim(bottom=0)
ax2.grid(True)
ax2.legend()

st.pyplot(fig2)
plt.close(fig2)


# ==================================================
# CSV DOWNLOAD
# ==================================================

csv_buffer = io.StringIO()

writer = csv.writer(csv_buffer)

writer.writerow([
    "Parameter",
    "Value",
    "Unit"
])

writer.writerow([
    "Wind speed entered",
    wind_input,
    wind_unit
])

writer.writerow([
    "Wind speed converted",
    U,
    "m/s"
])

writer.writerow([
    "Fetch entered",
    fetch_input,
    fetch_unit
])

writer.writerow([
    "Fetch converted",
    fetch_m,
    "m"
])

writer.writerow([
    "Fetch converted",
    fetch_m / 1000,
    "km"
])

writer.writerow([
    "Wind duration",
    duration_hours,
    "hours"
])

writer.writerow([
    "Breaking depth",
    depth_m,
    "m"
])

writer.writerow([
    "Significant breaker index",
    GAMMA_BR,
    "-"
])

writer.writerow([
    "Fetch-limited Hs",
    hs_f,
    "m"
])

writer.writerow([
    "Duration-limited Hs",
    hs_d,
    "m"
])

writer.writerow([
    "Depth-limited Hs",
    hs_b,
    "m"
])

writer.writerow([
    "Final significant Hs",
    hs,
    "m"
])

writer.writerow([
    "Fetch-limited Ts",
    ts_f,
    "s"
])

writer.writerow([
    "Duration-limited Ts",
    ts_d,
    "s"
])

writer.writerow([
    "Final significant Ts",
    ts,
    "s"
])

writer.writerow([
    "Limiting condition",
    limiting_condition,
    ""
])

st.download_button(
    label="Download results as CSV",
    data=csv_buffer.getvalue(),
    file_name="smb_wave_results.csv",
    mime="text/csv"
)


# ==================================================
# CALCULATION METHOD AND ASSUMPTIONS
# ==================================================

with st.expander("Calculation method and assumptions"):

    st.markdown("""
    **Wind speed conversions**

    - 1 knot = 0.514444 m/s.
    - Beaufort values use representative wind speeds
      based on approximate midpoints of standard ranges.

    **Fetch conversions**

    - 1 nautical mile = 1852 metres.
    - 1 kilometre = 1000 metres.

    **Fetch-limited significant wave height**

    \\[
    H_s = 0.283\\frac{U^2}{g}
    \\tanh\\left[
    0.0125\\left(\\frac{gF}{U^2}\\right)^{0.42}
    \\right]
    \\]

    **Fetch-limited significant wave period**

    \\[
    T_s = 7.54\\frac{U}{g}
    \\tanh\\left[
    0.077\\left(\\frac{gF}{U^2}\\right)^{0.25}
    \\right]
    \\]

    **Depth limitation**

    \\[
    H_{s,b}=0.55h_b
    \\]

    **Final significant wave height**

    \\[
    H_s=\\min(H_{s,f},H_{s,d},H_{s,b})
    \\]

    **Assumptions**

    - All internal calculations use m/s and metres.
    - The significant breaker index is fixed at 0.55.
    - The depth cap is an empirical approximation.
    - The model does not calculate the breaking location
      from offshore conditions or seabed profile.
    - Wave period is not transformed for shallow-water effects.
    """)

