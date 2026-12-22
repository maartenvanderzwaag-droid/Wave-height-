import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import csv
import io
import math

# --------------------------------------------------
# CONSTANTS
# --------------------------------------------------

G = 9.81
KNOT_TO_MS = 0.514444
NM_TO_M = 1852.0
KM_TO_M = 1000.0

GAMMA_BR = 0.55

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

# --------------------------------------------------
# SMB FETCH-LIMITED EQUATIONS
# --------------------------------------------------

def hs_fetch(U, F):
    """Fetch-limited significant wave height in metres."""

    if U <= 0 or F <= 0:
        return 0.0

    X = G * F / U**2

    return (
        (U**2 / G)
        * 0.283
        * np.tanh(0.0125 * X**0.42)
    )


def ts_fetch(U, F):
    """Fetch-limited significant wave period in seconds."""

    if U <= 0 or F <= 0:
        return 0.0

    X = G * F / U**2

    return (
        (U / G)
        * 7.54
        * np.tanh(0.077 * X**0.25)
    )


# --------------------------------------------------
# SMB DURATION-LIMITED EQUATIONS
# --------------------------------------------------

def minimum_duration_hours(U, log_X):
    """
    Minimum duration in hours for dimensionless fetch.

    log_X = ln(gF/U²)
    """

    if U <= 0:
        return float("inf")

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


def equivalent_fetch_from_duration(U, duration_hours):
    """
    Invert the SMB duration relationship to calculate
    equivalent dimensionless fetch.
    """

    if U <= 0 or duration_hours <= 0:
        return 0.0

    low = -50.0
    high = 50.0

    for _ in range(200):

        mid = (low + high) / 2.0

        duration_at_mid = minimum_duration_hours(
            U,
            mid
        )

        if duration_at_mid < duration_hours:
            low = mid
        else:
            high = mid

    log_X = (low + high) / 2.0

    return math.exp(log_X)


def duration_limited_values(U, duration_hours):
    """
    Calculate equivalent fetch, duration-limited Hs
    and duration-limited Ts.
    """

    if U <= 0 or duration_hours <= 0:
        return 0.0, 0.0, 0.0

    dimensionless_fetch = equivalent_fetch_from_duration(
        U,
        duration_hours
    )

    equivalent_fetch_m = (
        dimensionless_fetch * U**2 / G
    )

    hs = hs_fetch(U, equivalent_fetch_m)
    ts = ts_fetch(U, equivalent_fetch_m)

    return equivalent_fetch_m, hs, ts


# --------------------------------------------------
# DEPTH LIMIT
# --------------------------------------------------

def hs_depth_limited(depth_m):
    """Depth-limited significant wave height."""

    return GAMMA_BR * max(depth_m, 0.0)


# --------------------------------------------------
# WAVE-CURRENT INTERACTION
# --------------------------------------------------

def projected_current(current_speed_ms, angle_deg):
    """
    Calculate the current component in the direction
    of wave propagation.

    0 degrees   = following current
    90 degrees  = perpendicular current
    180 degrees = opposing current

    Positive Uc = following current.
    Negative Uc = opposing current.
    """

    Uc = (
        current_speed_ms
        * math.cos(math.radians(angle_deg))
    )

    if abs(Uc) < 1e-12:
        return 0.0

    return Uc


def intrinsic_wave_properties(k, depth_m):
    """
    Calculate intrinsic angular frequency and
    intrinsic group velocity.

    sigma² = g k tanh(kh)
    """

    if k <= 0:

        return (
            0.0,
            math.sqrt(G * depth_m)
        )

    kh = k * depth_m

    sigma = math.sqrt(
        G * k * math.tanh(kh)
    )

    phase_velocity = sigma / k

    # Avoid numerical overflow in deep water.

    if kh > 40.0:

        depth_factor = 0.0

    else:

        depth_factor = (
            2.0 * kh
            / math.sinh(2.0 * kh)
        )

    group_velocity = (
        0.5
        * phase_velocity
        * (1.0 + depth_factor)
    )

    return sigma, group_velocity


def bisect_rising(function, low, high):
    """
    Solve a continuous increasing function
    using the bisection method.
    """

    if function(low) > 0 or function(high) < 0:

        raise ValueError(
            "Numerical root is not bracketed."
        )

    for _ in range(90):

        mid = (low + high) / 2.0

        if function(mid) < 0:

            low = mid

        else:

            high = mid

    return (low + high) / 2.0


def wave_current_interaction(
    period_s,
    depth_m,
    current_ms
):
    """
    Finite-depth wave-current interaction.

    Conservation of wave-action flux is used:

    Kc = sqrt[
        (sigma / omega)
        * Cg0 / (Cg + Uc)
    ]

    omega = absolute angular frequency
    sigma = intrinsic angular frequency
    Cg0   = group velocity without current
    Cg    = intrinsic group velocity with current
    Uc    = signed along-wave current velocity

    The model assumes a transformation from a
    zero-current reference at the same water depth.
    """

    result = {
        "factor": None,
        "wavelength_no_current": None,
        "wavelength_current": None,
        "intrinsic_period": None,
        "group_velocity_no_current": None,
        "group_velocity_ground": None,
        "status": "No waves",
        "blocked": False,
        "near_blocking": False
    }

    if period_s <= 0 or depth_m <= 0:

        return result

    omega = 2.0 * math.pi / period_s

    Uc = current_ms

    # ----------------------------------------------
    # Solve dispersion equation without current:
    #
    # omega² = g k tanh(kh)
    # ----------------------------------------------

    k_high = 2.0 * max(
        omega**2 / G,
        omega / math.sqrt(G * depth_m)
    )

    while (
        intrinsic_wave_properties(
            k_high,
            depth_m
        )[0] < omega
    ):

        k_high *= 2.0

    k0 = bisect_rising(
        lambda k: (
            intrinsic_wave_properties(
                k,
                depth_m
            )[0]
            - omega
        ),
        0.0,
        k_high
    )

    _, Cg0 = intrinsic_wave_properties(
        k0,
        depth_m
    )

    L0 = 2.0 * math.pi / k0

    result["wavelength_no_current"] = L0
    result["group_velocity_no_current"] = Cg0

    # ----------------------------------------------
    # Zero-current conditions
    # ----------------------------------------------

    if abs(Uc) < 1e-12:

        result.update({
            "factor": 1.0,
            "wavelength_current": L0,
            "intrinsic_period": period_s,
            "group_velocity_ground": Cg0,
            "status": "No along-wave current"
        })

        return result

    # ----------------------------------------------
    # Dispersion equation with current:
    #
    # omega = sqrt(g k tanh(kh)) + k Uc
    # ----------------------------------------------

    def dispersion_function(k):

        sigma, _ = intrinsic_wave_properties(
            k,
            depth_m
        )

        return sigma + Uc * k - omega

    # ----------------------------------------------
    # Following current
    # ----------------------------------------------

    if Uc > 0:

        k = bisect_rising(
            dispersion_function,
            0.0,
            k0
        )

        status = "Following current"

    # ----------------------------------------------
    # Opposing current
    # ----------------------------------------------

    else:

        # No upstream propagation is possible
        # if opposing current reaches the
        # shallow-water long-wave velocity.

        if -Uc >= math.sqrt(G * depth_m):

            result.update({
                "status": "Wave blocking",
                "blocked": True
            })

            return result

        # Locate turning point where:
        #
        # Cg + Uc = 0

        def negative_ground_group(k):

            _, Cg = intrinsic_wave_properties(
                k,
                depth_m
            )

            return -(Cg + Uc)

        k_high = k0

        while negative_ground_group(k_high) < 0:

            k_high *= 2.0

        k_turn = bisect_rising(
            negative_ground_group,
            0.0,
            k_high
        )

        # Above the maximum absolute frequency,
        # no propagating incident-wave solution exists.

        if dispersion_function(k_turn) <= omega * 1e-10:

            result.update({
                "status": "Wave blocking",
                "blocked": True
            })

            return result

        # Solve only on the incident-wave branch.

        k = bisect_rising(
            dispersion_function,
            0.0,
            k_turn
        )

        status = "Opposing current"

    # ----------------------------------------------
    # Calculate current-modified wave properties
    # ----------------------------------------------

    sigma, Cg = intrinsic_wave_properties(
        k,
        depth_m
    )

    Cg_ground = Cg + Uc

    if Cg_ground <= 0:

        result.update({
            "status": "Wave blocking",
            "blocked": True
        })

        return result

    # ----------------------------------------------
    # Wave height amplification factor
    # ----------------------------------------------

    Kc = math.sqrt(
        (sigma / omega)
        * (Cg0 / Cg_ground)
    )

    wavelength = 2.0 * math.pi / k

    intrinsic_period = 2.0 * math.pi / sigma

    # Screening warning for near-blocking conditions.
    # This is not a physical breaking criterion.

    near_blocking = (
        Uc < 0
        and Cg_ground < 0.20 * Cg0
    )

    if near_blocking:

        status = "Near wave blocking"

    result.update({
        "factor": Kc,
        "wavelength_current": wavelength,
        "intrinsic_period": intrinsic_period,
        "group_velocity_ground": Cg_ground,
        "status": status,
        "near_blocking": near_blocking
    })

    return result


# --------------------------------------------------
# FINAL WAVE CONDITIONS
# --------------------------------------------------

def calculate_wave_conditions(
    U,
    fetch_m,
    duration_hours,
    depth_m,
    current_ms=0.0
):
    """
    Calculate wave conditions including current
    amplification and depth limitation.
    """

    # Fetch-limited conditions

    hs_f = hs_fetch(U, fetch_m)
    ts_f = ts_fetch(U, fetch_m)

    # Duration-limited conditions

    fetch_duration_m, hs_d, ts_d = duration_limited_values(
        U,
        duration_hours
    )

    # Depth-limited height

    hs_b = hs_depth_limited(depth_m)

    # SMB wave potential before current correction
    # and depth limitation.

    hs_potential = min(hs_f, hs_d)

    # Absolute wave period

    ts = min(ts_f, ts_d)

    # Original result without current

    hs_no_current = min(
        hs_potential,
        hs_b
    )

    # Current correction

    current_result = wave_current_interaction(
        ts,
        depth_m,
        current_ms
    )

    Kc = current_result["factor"]

    # ----------------------------------------------
    # Final significant wave height
    # ----------------------------------------------

    if hs_potential <= 0 or ts <= 0:

        hs_current_potential = 0.0

        hs = 0.0

        limiting_condition = "No waves"

    elif current_result["blocked"]:

        # Do not interpret wave blocking as
        # zero actual wave height.

        hs_current_potential = None

        hs = None

        limiting_condition = "Wave blocking"

    else:

        # Apply current correction before
        # depth limitation.

        hs_current_potential = (
            Kc * hs_potential
        )

        hs = min(
            hs_current_potential,
            hs_b
        )

        if hs_b <= hs_current_potential:

            limiting_condition = "Depth limited"

        elif hs_d <= hs_f:

            limiting_condition = "Duration limited"

        else:

            limiting_condition = "Fetch limited"

    # ----------------------------------------------
    # Calculate actual change after depth limitation
    # ----------------------------------------------

    if (
        hs is not None
        and hs_no_current > 0
    ):

        change_percent = (
            (hs / hs_no_current - 1.0)
            * 100.0
        )

    else:

        change_percent = None

    # ----------------------------------------------
    # Wave steepness
    # ----------------------------------------------

    wavelength = current_result[
        "wavelength_current"
    ]

    if (
        wavelength is not None
        and wavelength > 0
        and hs is not None
    ):

        steepness = hs / wavelength

    else:

        steepness = None

    return {
        "hs_f": hs_f,
        "hs_d": hs_d,
        "hs_b": hs_b,
        "ts_f": ts_f,
        "ts_d": ts_d,
        "ts": ts,
        "hs_potential": hs_potential,
        "hs_no_current": hs_no_current,
        "hs_current_potential": hs_current_potential,
        "hs": hs,
        "fetch_duration_m": fetch_duration_m,
        "limiting_condition": limiting_condition,
        "change_percent": change_percent,
        "steepness": steepness,
        "current_result": current_result
    }


def hs_final_at_duration(
    U,
    fetch_m,
    duration_hours,
    depth_m,
    current_ms=0.0
):

    result = calculate_wave_conditions(
        U,
        fetch_m,
        duration_hours,
        depth_m,
        current_ms
    )

    return result["hs"]


def format_value(value, decimals=2, unit=""):
    """Format a result that may be unavailable."""

    if value is None:

        return "Unavailable"

    return f"{value:.{decimals}f}{unit}"


# --------------------------------------------------
# STREAMLIT PAGE
# --------------------------------------------------

st.set_page_config(
    page_title="SMB Wave Calculator",
    page_icon="🌊",
    layout="wide"
)

st.title(
    "SMB Wave Height Calculator"
)

st.write(
    "Calculate fetch-limited, duration-limited "
    "and depth-limited significant wave conditions, "
    "including wave-current interaction."
)

st.caption(
    "Depth limitation uses a fixed significant "
    "breaker index of 0.55. "
    "Current correction uses finite-depth "
    "linear wave-action conservation."
)

# --------------------------------------------------
# WIND AND FETCH INPUTS
# --------------------------------------------------

st.header("Input conditions")

col1, col2 = st.columns(2)

with col1:

    wind_unit = st.selectbox(
        "Wind speed units",
        ["knots", "Beaufort", "m/s"],
        index=0
    )

    if wind_unit == "knots":

        wind_value = st.number_input(
            "Wind speed (knots)",
            min_value=0.0,
            value=10.0,
            step=1.0
        )

        U = wind_value * KNOT_TO_MS

    elif wind_unit == "Beaufort":

        beaufort_value = st.selectbox(
            "Beaufort force",
            list(range(13)),
            index=6
        )

        U = BEAUFORT_MS[beaufort_value]

        wind_value = beaufort_value

        st.caption(
            f"Representative wind speed: {U:.2f} m/s"
        )

    else:

        wind_value = st.number_input(
            "Wind speed (m/s)",
            min_value=0.0,
            value=10.0,
            step=0.5
        )

        U = wind_value


with col2:

    fetch_unit = st.selectbox(
        "Fetch units",
        ["nautical miles", "km"],
        index=0
    )

    if fetch_unit == "nautical miles":

        fetch_value = st.number_input(
            "Fetch (nautical miles)",
            min_value=0.0,
            value=10.0,
            step=1.0
        )

        fetch_m = fetch_value * NM_TO_M

    else:

        fetch_value = st.number_input(
            "Fetch (km)",
            min_value=0.0,
            value=10.0,
            step=1.0
        )

        fetch_m = fetch_value * KM_TO_M


# --------------------------------------------------
# DURATION AND WATER DEPTH
# --------------------------------------------------

col3, col4 = st.columns(2)

with col3:

    duration_hours = st.number_input(
        "Wind duration (hours)",
        min_value=0.01,
        value=4.0,
        step=1.0
    )

with col4:

    depth_m = st.number_input(
        "Water depth at breaking location (m)",
        min_value=0.01,
        value=3.0,
        step=0.5
    )


# --------------------------------------------------
# CURRENT INPUTS
# --------------------------------------------------

st.subheader("Current conditions")

col5, col6 = st.columns(2)

with col5:

    current_unit = st.selectbox(
        "Current speed units",
        ["knots", "m/s"],
        index=0
    )

    if current_unit == "knots":

        current_value = st.number_input(
            "Current speed (knots)",
            min_value=0.0,
            value=0.0,
            step=0.1,
            format="%.2f"
        )

        current_speed_ms = (
            current_value * KNOT_TO_MS
        )

    else:

        current_value = st.number_input(
            "Current speed (m/s)",
            min_value=0.0,
            value=0.0,
            step=0.1,
            format="%.2f"
        )

        current_speed_ms = current_value

with col6:

    current_angle = st.slider(
        "Angle between wave and current direction (°)",
        min_value=0,
        max_value=180,
        value=180,
        step=1,
        help=(
            "0° = following current. "
            "90° = perpendicular current. "
            "180° = opposing current. "
            "Use the direction in which the waves "
            "and current travel."
        )
    )

    st.caption(
        "0° = following | "
        "90° = perpendicular | "
        "180° = opposing"
    )

# Calculate effective current component

current_ms = projected_current(
    current_speed_ms,
    current_angle
)

st.write(
    f"Effective current along wave direction: "
    f"**{current_ms:+.3f} m/s** "
    f"({current_ms / KNOT_TO_MS:+.2f} knots)"
)

if current_ms < 0:

    st.caption(
        "Opposing current: wave height and "
        "steepness may increase."
    )

elif current_ms > 0:

    st.caption(
        "Following current: wave height may decrease."
    )

else:

    st.caption(
        "No along-wave current correction."
    )


# --------------------------------------------------
# METHODOLOGY INFORMATION BUTTON
# --------------------------------------------------

if "show_methodology" not in st.session_state:

    st.session_state.show_methodology = False

if st.button("ℹ️ Methodology & assumptions"):

    st.session_state.show_methodology = (
        not st.session_state.show_methodology
    )

if st.session_state.show_methodology:

    with st.container(border=True):

        st.subheader("Calculation methodology")

        st.markdown(r"""
        The calculator uses the
        **Sverdrup–Munk–Bretschneider (SMB) method**
        to estimate significant wave height (Hs)
        and significant wave period (Ts).

        Four processes are considered:

        1. **Fetch limitation:** wave growth restricted
           by available wind fetch.

        2. **Duration limitation:** wave growth restricted
           by wind duration.

        3. **Wave-current interaction:** wave height,
           wavelength and steepness modified by current.

        4. **Depth limitation:** final wave height
           restricted by water depth.

        ### Fetch-limited wave height

        $$
        H_{s,f}=
        \frac{U^2}{g}
        0.283
        \tanh\left[
        0.0125
        \left(\frac{gF}{U^2}\right)^{0.42}
        \right]
        $$

        ### Fetch-limited wave period

        $$
        T_{s,f}=
        \frac{U}{g}
        7.54
        \tanh\left[
        0.077
        \left(\frac{gF}{U^2}\right)^{0.25}
        \right]
        $$

        ### Duration limitation

        The SMB minimum-duration relationship is inverted
        numerically to determine the equivalent fetch
        corresponding to the entered wind duration.

        ### Initial wave height and period

        $$
        H_{s,0}=\min(H_{s,f},H_{s,d})
        $$

        $$
        T_s=\min(T_{s,f},T_{s,d})
        $$

        ### Effective current component

        $$
        U_c=V_c\cos(\theta)
        $$

        Where:

        - Vc = magnitude of current velocity
        - θ = angle between wave and current direction
        - Uc > 0 represents a following current
        - Uc < 0 represents an opposing current

        ### Finite-depth dispersion relationship

        $$
        \omega=\frac{2\pi}{T_s}
        $$

        $$
        \sigma=\omega-kU_c
        $$

        $$
        \sigma^2=gk\tanh(kh)
        $$

        ### Intrinsic group velocity

        $$
        C_g=
        \frac{1}{2}
        \frac{\sigma}{k}
        \left[
        1+\frac{2kh}{\sinh(2kh)}
        \right]
        $$

        ### Wave height amplification factor

        Conservation of wave-action flux gives:

        $$
        K_c=
        \sqrt{
        \frac{\sigma}{\omega}
        \frac{C_{g,0}}{C_g+U_c}
        }
        $$

        Where Cg,0 is the group velocity without
        current at the same water depth.

        - Opposing current generally gives Kc > 1.
        - Following current generally gives Kc < 1.
        - Zero current gives Kc = 1.

        ### Wave blocking

        Wave blocking occurs when the incident-wave
        branch reaches:

        $$
        C_g+U_c=0
        $$

        If wave blocking is predicted, the linear
        model cannot determine the final wave height.

        Wave blocking does not mean that actual
        wave height is zero.

        ### Current-modified wave height

        $$
        H_{s,c}=K_cH_{s,0}
        $$

        ### Depth limitation

        $$
        H_{s,b}=0.55h
        $$

        ### Final significant wave height

        $$
        \boxed{
        H_s=\min(
        K_c\min(H_{s,f},H_{s,d}),
        0.55h
        )
        }
        $$

        ### Current-modified wavelength

        $$
        L=\frac{2\pi}{k}
        $$

        ### Intrinsic wave period

        $$
        T_{intrinsic}=\frac{2\pi}{\sigma}
        $$

        ### Wave steepness

        $$
        S=\frac{H_s}{L}
        $$

        ---

        ### Key assumptions

        - Wind speed and direction are constant.
        - Fetch is an effective straight-line distance.
        - Wind blows continuously over the specified duration.
        - Current is steady and vertically uniform.
        - Current correction assumes transformation from
          zero current into a gradually varying current
          at the same water depth.
        - The along-wave current component is used.
        - Wave action is conserved before breaking.
        - The breaker index is fixed at 0.55.
        - Wave period is treated as an absolute period
          measured by a stationary observer.
        - Significant waves are represented by a
          single characteristic wave period.
        - No additional shoaling, refraction or diffraction
          calculations are included.
        - The effect of current on wind-wave generation
          is not separately modelled.
        - Near-blocking conditions are flagged when
          ground-relative group velocity falls below 20%
          of the zero-current group velocity.

        ### Engineering limitations

        This is a preliminary wave estimation tool.

        Linear wave-current interaction may overestimate
        wave height close to wave blocking.

        The fixed depth-breaking limit does not explicitly
        model current-induced wave breaking, dissipation
        or reflection.

        Detailed engineering and marine safety assessments
        require validated wave models and site-specific data.
        """)

        st.caption(
            "All internal calculations use SI units: "
            "metres, seconds and metres per second."
        )


# --------------------------------------------------
# CALCULATIONS
# --------------------------------------------------

if U <= 0 or fetch_m <= 0:

    st.warning(
        "Enter a wind speed and fetch greater than zero."
    )

else:

    result = calculate_wave_conditions(
        U,
        fetch_m,
        duration_hours,
        depth_m,
        current_ms
    )

    hs_f = result["hs_f"]
    hs_d = result["hs_d"]
    hs_b = result["hs_b"]

    ts_f = result["ts_f"]
    ts_d = result["ts_d"]

    hs = result["hs"]
    ts = result["ts"]

    hs_potential = result["hs_potential"]

    hs_no_current = result["hs_no_current"]

    hs_current_potential = result[
        "hs_current_potential"
    ]

    fetch_duration_m = result[
        "fetch_duration_m"
    ]

    limiting_condition = result[
        "limiting_condition"
    ]

    change_percent = result[
        "change_percent"
    ]

    steepness = result["steepness"]

    current_result = result[
        "current_result"
    ]

    Kc = current_result["factor"]

    wavelength_no_current = current_result[
        "wavelength_no_current"
    ]

    wavelength_current = current_result[
        "wavelength_current"
    ]

    intrinsic_period = current_result[
        "intrinsic_period"
    ]

    group_velocity_ground = current_result[
        "group_velocity_ground"
    ]

    current_status = current_result[
        "status"
    ]

    # --------------------------------------------------
    # RESULTS
    # --------------------------------------------------

    st.header("Results")

    if current_result["blocked"]:

        st.warning(
            "⚠️ Wave blocking predicted. "
            "No propagating incident-wave solution "
            "exists for the selected representative period. "
            "The actual wave height is not estimated "
            "by this model."
        )

    elif current_result["near_blocking"]:

        st.warning(
            "⚠️ Near wave blocking. "
            "Linear amplification may be unreliable "
            "because of wave breaking and reflection."
        )

    r1, r2, r3 = st.columns(3)

    r1.metric(
        "Final significant wave height",
        format_value(hs, 2, " m"),
        delta=(
            None
            if change_percent is None
            else f"{change_percent:+.1f}% vs no current"
        ),
        delta_color="off"
    )

    r2.metric(
        "Final significant wave period",
        f"{ts:.2f} s"
    )

    r3.metric(
        "Controlling limitation",
        limiting_condition
    )

    r4, r5, r6 = st.columns(3)

    r4.metric(
        "Final Hs without current",
        f"{hs_no_current:.2f} m"
    )

    r5.metric(
        "Current amplification factor",
        format_value(Kc, 3, "×")
    )

    r6.metric(
        "Current interaction",
        current_status
    )

    # --------------------------------------------------
    # AMPLIFICATION RESULTS
    # --------------------------------------------------

    st.subheader("Wave-current amplification")

    if Kc is not None:

        amplification_percent = (
            (Kc - 1.0) * 100.0
        )

        st.write(
            f"Theoretical wave height change "
            f"before depth limitation: "
            f"**{amplification_percent:+.1f}%**"
        )

    else:

        amplification_percent = None

        st.write(
            "Theoretical amplification: "
            "**Unavailable due to wave blocking**"
        )

    if change_percent is not None:

        st.write(
            f"Actual wave height change "
            f"after depth limitation: "
            f"**{change_percent:+.1f}%**"
        )

    # --------------------------------------------------
    # WAVE HEIGHT LIMITATIONS
    # --------------------------------------------------

    st.subheader("Wave height limitations")

    result_data = {
        "Condition": [
            "Fetch limited",
            "Duration limited",
            "SMB potential before depth and current",
            "Current-modified potential",
            "Depth limited",
            "Final Hs without current",
            "Final Hs including current"
        ],

        "Significant wave height (m)": [
            format_value(hs_f, 3),
            format_value(hs_d, 3),
            format_value(hs_potential, 3),
            format_value(hs_current_potential, 3),
            format_value(hs_b, 3),
            format_value(hs_no_current, 3),
            format_value(hs, 3)
        ]
    }

    st.table(result_data)

    # --------------------------------------------------
    # WAVE PERIOD
    # --------------------------------------------------

    st.subheader("Wave period")

    st.write(
        f"Fetch-limited period: "
        f"**{ts_f:.2f} s**"
    )

    st.write(
        f"Duration-limited period: "
        f"**{ts_d:.2f} s**"
    )

    st.write(
        f"Absolute significant wave period: "
        f"**{ts:.2f} s**"
    )

    st.write(
        f"Intrinsic period with current: "
        f"**{format_value(intrinsic_period, 2, ' s')}**"
    )

    st.write(
        f"Equivalent duration fetch: "
        f"**{fetch_duration_m / 1000:.2f} km**"
    )

    # --------------------------------------------------
    # WAVELENGTH AND STEEPNESS
    # --------------------------------------------------

    st.subheader("Wavelength and wave steepness")

    wave_data = {
        "Parameter": [
            "Wavelength without current (m)",
            "Wavelength with current (m)",
            "Ground-relative group velocity (m/s)",
            "Final wave steepness Hs/L"
        ],

        "Value": [
            format_value(wavelength_no_current, 2),
            format_value(wavelength_current, 2),
            format_value(group_velocity_ground, 3),
            format_value(steepness, 4)
        ]
    }

    st.table(wave_data)

    # ----------------------------------------------
    # Additional steepness screening
    # ----------------------------------------------

    if (
        steepness is not None
        and wavelength_current is not None
    ):

        k_current = (
            2.0 * math.pi
            / wavelength_current
        )

        miche_limit = (
            0.142
            * math.tanh(k_current * depth_m)
        )

        if steepness >= miche_limit:

            st.warning(
                "⚠️ Estimated wave steepness meets or "
                "exceeds a Miche-type regular-wave "
                "steepness limit. "
                "The linear wave height estimate may "
                "be physically unreliable. "
                "This check is diagnostic only."
            )

    # --------------------------------------------------
    # CHART: SIGNIFICANT WAVE HEIGHT VS DURATION
    # --------------------------------------------------

    st.header(
        "Significant wave height versus wind duration"
    )

    # X-axis ends exactly one hour after
    # entered duration.

    max_duration = duration_hours + 1.0

    duration_range = np.unique(
        np.append(
            np.linspace(
                0.0,
                max_duration,
                400
            ),
            duration_hours
        )
    )

    # Calculate full wave conditions for
    # every duration.

    curve_results = [

        calculate_wave_conditions(
            U,
            fetch_m,
            t,
            depth_m,
            current_ms
        )

        for t in duration_range
    ]

    # Duration-limited Hs for every duration

    hs_duration_curve = np.array([

        r["hs_d"]

        for r in curve_results
    ])

    # Fetch limit

    hs_fetch_line = np.full(
        len(duration_range),
        hs_f
    )

    # Depth limit

    hs_depth_line = np.full(
        len(duration_range),
        hs_b
    )

    # Final constrained Hs without current

    hs_no_current_curve = np.array([

        r["hs_no_current"]

        for r in curve_results
    ])

    # Final constrained Hs including current.
    # NaN creates gaps where wave blocking occurs.

    hs_final_curve = np.array([

        np.nan
        if r["hs"] is None
        else r["hs"]

        for r in curve_results
    ])

    # Identify wave blocking regions

    blocking_curve = np.array([

        r["current_result"]["blocked"]

        for r in curve_results
    ])

    # Selected-duration marker

    selected_hs = hs_final_at_duration(
        U,
        fetch_m,
        duration_hours,
        depth_m,
        current_ms
    )

    # Ensure marker matches headline result

    if hs is not None:

        assert selected_hs is not None

        assert abs(selected_hs - hs) < 1e-9

    else:

        assert selected_hs is None

    # ----------------------------------------------
    # Create chart
    # ----------------------------------------------

    fig, ax = plt.subplots(
        figsize=(11, 6)
    )

    ax.plot(
        duration_range,
        hs_duration_curve,
        linestyle="--",
        linewidth=1.5,
        color="grey",
        label="Duration-only potential"
    )

    ax.plot(
        duration_range,
        hs_fetch_line,
        linestyle=":",
        linewidth=1.8,
        color="green",
        label="Fetch limit"
    )

    ax.plot(
        duration_range,
        hs_depth_line,
        linestyle="-.",
        linewidth=1.8,
        color="orange",
        label="Depth limit"
    )

    # Avoid duplicate lines when current is zero.

    if abs(current_ms) > 1e-12:

        ax.plot(
            duration_range,
            hs_no_current_curve,
            linestyle="--",
            linewidth=2.2,
            color="slategray",
            label="Final Hs without current"
        )

        final_label = "Final Hs including current"

    else:

        final_label = "Final constrained Hs"

    ax.plot(
        duration_range,
        hs_final_curve,
        linewidth=3,
        color="royalblue",
        label=final_label
    )

    # Selected duration without current

    if abs(current_ms) > 1e-12:

        ax.scatter(
            duration_hours,
            hs_no_current,
            s=65,
            color="slategray",
            zorder=5
        )

    # Selected duration including current

    if selected_hs is not None:

        ax.scatter(
            duration_hours,
            selected_hs,
            s=85,
            color="royalblue",
            zorder=6,
            label="Selected duration: final Hs"
        )

    # Shade wave-blocking regions.

    if np.any(blocking_curve):

        ax.fill_between(
            duration_range,
            0,
            1,
            where=blocking_curve,
            transform=ax.get_xaxis_transform(),
            color="red",
            alpha=0.12,
            label="Wave blocking"
        )

    ax.axvline(
        duration_hours,
        linestyle="--",
        linewidth=1,
        color="black",
        alpha=0.6
    )

    ax.set_xlabel(
        "Wind duration (hours)"
    )

    ax.set_ylabel(
        "Significant wave height Hs (m)"
    )

    ax.set_title(
        "SMB Significant Wave Height "
        "versus Wind Duration"
    )

    ax.set_xlim(
        0,
        duration_hours + 1.0
    )

    ax.set_ylim(
        bottom=0
    )

    ax.grid(
        True,
        alpha=0.3
    )

    ax.legend(
        loc="best"
    )

    fig.tight_layout()

    st.pyplot(fig)

    plt.close(fig)

    st.caption(
        "The x-axis ends one hour after the entered "
        "wind duration. The current amplification factor "
        "is recalculated for each duration using the "
        "corresponding wave period. "
        "Red shaded regions indicate wave blocking. "
        "The current-adjusted curve contains gaps where "
        "the wave height cannot be estimated."
    )


    # --------------------------------------------------
    # CSV DOWNLOAD
    # --------------------------------------------------

    st.header("Export results")

    csv_buffer = io.StringIO()

    writer = csv.writer(csv_buffer)

    writer.writerow([
        "Parameter",
        "Value",
        "Unit"
    ])

    rows = [

        [
            "Wind speed",
            wind_value,
            wind_unit
        ],

        [
            "Wind speed converted",
            U,
            "m/s"
        ],

        [
            "Fetch",
            fetch_value,
            fetch_unit
        ],

        [
            "Fetch converted",
            fetch_m,
            "m"
        ],

        [
            "Wind duration",
            duration_hours,
            "hours"
        ],

        [
            "Breaking depth",
            depth_m,
            "m"
        ],

        [
            "Breaker index",
            GAMMA_BR,
            "-"
        ],

        [
            "Current speed",
            current_value,
            current_unit
        ],

        [
            "Current speed converted",
            current_speed_ms,
            "m/s"
        ],

        [
            "Wave-current angle",
            current_angle,
            "degrees"
        ],

        [
            "Along-wave current",
            current_ms,
            "m/s"
        ],

        [
            "Current status",
            current_status,
            ""
        ],

        [
            "Current amplification factor",
            Kc,
            "-"
        ],

        [
            "Theoretical amplification",
            amplification_percent,
            "%"
        ],

        [
            "Fetch-limited Hs",
            hs_f,
            "m"
        ],

        [
            "Duration-limited Hs",
            hs_d,
            "m"
        ],

        [
            "SMB potential Hs",
            hs_potential,
            "m"
        ],

        [
            "Depth-limited Hs",
            hs_b,
            "m"
        ],

        [
            "Final Hs without current",
            hs_no_current,
            "m"
        ],

        [
            "Current-modified Hs before depth limit",
            hs_current_potential,
            "m"
        ],

        [
            "Final Hs including current",
            hs,
            "m"
        ],

        [
            "Actual wave height change",
            change_percent,
            "%"
        ],

        [
            "Fetch-limited Ts",
            ts_f,
            "s"
        ],

        [
            "Duration-limited Ts",
            ts_d,
            "s"
        ],

        [
            "Final absolute Ts",
            ts,
            "s"
        ],

        [
            "Intrinsic period",
            intrinsic_period,
            "s"
        ],

        [
            "Wavelength without current",
            wavelength_no_current,
            "m"
        ],

        [
            "Wavelength with current",
            wavelength_current,
            "m"
        ],

        [
            "Ground-relative group velocity",
            group_velocity_ground,
            "m/s"
        ],

        [
            "Wave steepness",
            steepness,
            "-"
        ],

        [
            "Equivalent duration fetch",
            fetch_duration_m,
            "m"
        ],

        [
            "Wave blocking",
            current_result["blocked"],
            ""
        ],

        [
            "Controlling limitation",
            limiting_condition,
            ""
        ]
    ]

    for row in rows:

        writer.writerow([

            "" if value is None else value

            for value in row
        ])

    st.download_button(
        label="Download results as CSV",
        data=csv_buffer.getvalue(),
        file_name="smb_wave_results.csv",
        mime="text/csv"
    )
