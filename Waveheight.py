import csv
import io
import math
from dataclasses import dataclass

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

    if U <= 0 or F <= 0:
        return 0.0

    X = G * F / U**2

    return (
        (U**2 / G)
        * 0.283
        * math.tanh(0.0125 * X**0.42)
    )


def ts_fetch(U, F):

    if U <= 0 or F <= 0:
        return 0.0

    X = G * F / U**2

    return (
        (U / G)
        * 7.54
        * math.tanh(0.077 * X**0.25)
    )


# --------------------------------------------------
# SMB DURATION-LIMITED EQUATIONS
# --------------------------------------------------

def minimum_duration_hours(U, log_X):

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


def equivalent_fetch_from_duration(
    U,
    duration_hours
):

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

    return math.exp(
        (low + high) / 2.0
    )


def duration_limited_values(
    U,
    duration_hours
):

    if U <= 0 or duration_hours <= 0:
        return 0.0, 0.0, 0.0

    X = equivalent_fetch_from_duration(
        U,
        duration_hours
    )

    F = X * U**2 / G

    return (
        F,
        hs_fetch(U, F),
        ts_fetch(U, F)
    )


# --------------------------------------------------
# DEPTH LIMIT
# --------------------------------------------------

def hs_depth_limited(depth_m):

    return GAMMA_BR * max(depth_m, 0.0)


# --------------------------------------------------
# WAVE-CURRENT INTERACTION RESULT
# --------------------------------------------------

@dataclass(frozen=True)
class CurrentResult:

    status: str

    factor: float | None = None

    wavelength_0: float | None = None

    wavelength: float | None = None

    intrinsic_period: float | None = None

    group_speed_ground: float | None = None

    group_speed_0: float | None = None


# --------------------------------------------------
# FINITE-DEPTH DISPERSION RELATIONSHIP
# --------------------------------------------------

def intrinsic_wave_properties(k, depth_m):
    """
    Return intrinsic angular frequency and
    intrinsic group velocity.

    sigma² = g k tanh(kh)
    """

    if k == 0:

        return (
            0.0,
            math.sqrt(G * depth_m)
        )

    kh = k * depth_m

    sigma = math.sqrt(
        G * k * math.tanh(kh)
    )

    c_phase = sigma / k

    # Numerically stable evaluation of
    # 2kh / sinh(2kh).

    if kh > 40.0:

        ratio = 0.0

    else:

        ratio = (
            2.0 * kh
            / math.sinh(2.0 * kh)
        )

    c_group = (
        0.5
        * c_phase
        * (1.0 + ratio)
    )

    return sigma, c_group


# --------------------------------------------------
# NUMERICAL ROOT SOLVER
# --------------------------------------------------

def bisect_rising(fn, low, high):
    """
    Root of a continuous increasing function
    with a sign bracket.
    """

    if fn(low) > 0 or fn(high) < 0:

        raise ValueError(
            "Root is not bracketed."
        )

    for _ in range(90):

        mid = (low + high) / 2.0

        if fn(mid) < 0:

            low = mid

        else:

            high = mid

    return (
        (low + high) / 2.0
    )


# --------------------------------------------------
# WAVE-CURRENT AMPLIFICATION FACTOR
# --------------------------------------------------

def wave_current_interaction(
    period_s,
    depth_m,
    current_ms=0.0
):
    """
    Calculate linear wave-action transformation
    at fixed absolute wave period.

    Positive current = following current.
    Negative current = opposing current.

    Amplification factor:

    Kc = sqrt[
        (sigma / omega)
        * Cg0 / (Cg + Uc)
    ]
    """

    if period_s <= 0 or depth_m <= 0:

        return CurrentResult("No waves")

    omega = (
        2.0 * math.pi / period_s
    )

    u = (
        current_ms
        if abs(current_ms) > 1e-12
        else 0.0
    )

    # ----------------------------------------------
    # No-current dispersion solution
    # ----------------------------------------------

    k_hi = 2.0 * max(

        omega**2 / G,

        omega / math.sqrt(G * depth_m)
    )

    while (
        intrinsic_wave_properties(
            k_hi,
            depth_m
        )[0] < omega
    ):

        k_hi *= 2.0

    k0 = bisect_rising(

        lambda k: (
            intrinsic_wave_properties(
                k,
                depth_m
            )[0]
            - omega
        ),

        0.0,

        k_hi
    )

    _, cg0 = intrinsic_wave_properties(
        k0,
        depth_m
    )

    L0 = (
        2.0 * math.pi / k0
    )

    # ----------------------------------------------
    # Zero-current conditions
    # ----------------------------------------------

    if u == 0.0:

        return CurrentResult(
            "No along-wave current",
            1.0,
            L0,
            L0,
            period_s,
            cg0,
            cg0
        )

    # ----------------------------------------------
    # Dispersion equation with current
    # ----------------------------------------------

    def dispersion(k):

        sigma, _ = intrinsic_wave_properties(
            k,
            depth_m
        )

        return (
            sigma
            + u * k
            - omega
        )

    # ----------------------------------------------
    # Following current
    # ----------------------------------------------

    if u > 0.0:

        k = bisect_rising(
            dispersion,
            0.0,
            k0
        )

    # ----------------------------------------------
    # Opposing current
    # ----------------------------------------------

    else:

        # No upstream propagation if opposing
        # current reaches the shallow-water
        # long-wave speed.

        if -u >= math.sqrt(G * depth_m):

            return CurrentResult(
                "Wave blocking",
                wavelength_0=L0,
                group_speed_0=cg0
            )

        # Locate turning point where:
        # Cg + Uc = 0

        def negative_ground_group(k):

            _, cg = intrinsic_wave_properties(
                k,
                depth_m
            )

            return -(cg + u)

        k_hi = k0

        while negative_ground_group(k_hi) < 0:

            k_hi *= 2.0

        k_turn = bisect_rising(
            negative_ground_group,
            0.0,
            k_hi
        )

        # Check whether a propagating incident
        # wave solution exists.

        if (
            dispersion(k_turn)
            <= omega * 1e-10
        ):

            return CurrentResult(
                "Wave blocking",
                wavelength_0=L0,
                group_speed_0=cg0
            )

        k = bisect_rising(
            dispersion,
            0.0,
            k_turn
        )

    # ----------------------------------------------
    # Current-modified wave properties
    # ----------------------------------------------

    sigma, cg = intrinsic_wave_properties(
        k,
        depth_m
    )

    cg_ground = cg + u

    if cg_ground <= 0.0:

        return CurrentResult(
            "Wave blocking",
            wavelength_0=L0,
            group_speed_0=cg0
        )

    # ----------------------------------------------
    # Amplification factor
    # ----------------------------------------------

    Kc = math.sqrt(
        (sigma / omega)
        * (cg0 / cg_ground)
    )

    if u < 0:

        status = "Opposing current"

    else:

        status = "Following current"

    # Near-blocking screening threshold.

    if (
        u < 0
        and cg_ground < 0.20 * cg0
    ):

        status = "Near wave blocking"

    return CurrentResult(

        status,

        Kc,

        L0,

        2.0 * math.pi / k,

        2.0 * math.pi / sigma,

        cg_ground,

        cg0
    )


# --------------------------------------------------
# EFFECTIVE CURRENT COMPONENT
# --------------------------------------------------

def projected_current(
    current_speed_ms,
    angle_deg
):
    """
    0 degrees = following current.
    90 degrees = perpendicular current.
    180 degrees = opposing current.
    """

    u = (
        current_speed_ms
        * math.cos(
            math.radians(angle_deg)
        )
    )

    if abs(u) < 1e-12:

        return 0.0

    return u


# --------------------------------------------------
# REFERENCE AMPLIFICATION FACTOR
# --------------------------------------------------

@dataclass(frozen=True)
class ReferenceFactor:

    period: float

    height: float

    mode: str

    wave: CurrentResult

    factor: float | None

    blocking_period: float | None


# --------------------------------------------------
# CRITICAL WAVE BLOCKING PERIOD
# --------------------------------------------------

def critical_blocking_period(
    depth_m,
    current_ms
):
    """
    Minimum incident absolute wave period
    for linear propagation at this depth.
    """

    if current_ms >= -1e-12:

        return None

    if (
        -current_ms
        >= math.sqrt(G * depth_m)
    ):

        return math.inf

    hi = 1.0 / depth_m

    def f(k):

        return -(
            intrinsic_wave_properties(
                k,
                depth_m
            )[1]
            + current_ms
        )

    while f(hi) < 0:

        hi *= 2.0

    kturn = bisect_rising(
        f,
        0.0,
        hi
    )

    omega_max = (

        intrinsic_wave_properties(
            kturn,
            depth_m
        )[0]

        + current_ms * kturn
    )

    if omega_max > 0:

        return (
            2.0 * math.pi / omega_max
        )

    return math.inf


# --------------------------------------------------
# CALCULATE SINGLE REFERENCE AMPLIFICATION
# --------------------------------------------------

def make_reference(
    U,
    fetch_m,
    duration_hours,
    depth_m,
    current_ms=0.0,
    mode="Entered duration"
):
    """
    Calculate ONE reference amplification factor.

    This factor is reused throughout the
    duration curve.

    Available reference options:

    1. Entered duration:
       Use the minimum of fetch-limited and
       duration-limited reference wave periods.

    2. Fetch-limited maximum:
       Use the maximum attainable fetch-limited
       wave conditions, independent of duration.
    """

    hf = hs_fetch(
        U,
        fetch_m
    )

    tf = ts_fetch(
        U,
        fetch_m
    )

    if mode == "Fetch-limited maximum":

        href = hf

        tref = tf

    else:

        _, hd, td = duration_limited_values(
            U,
            duration_hours
        )

        href = min(hf, hd)

        tref = min(tf, td)

    # Calculate amplification factor ONCE.

    w = wave_current_interaction(
        tref,
        depth_m,
        current_ms
    )

    # Reject unreliable reference conditions.

    if w.status in (
        "Wave blocking",
        "Near wave blocking"
    ):

        factor = None

    else:

        factor = w.factor

    return ReferenceFactor(

        tref,

        href,

        mode,

        w,

        factor,

        critical_blocking_period(
            depth_m,
            current_ms
        )
    )


# --------------------------------------------------
# CALCULATE FINAL WAVE CONDITIONS
# --------------------------------------------------

def calculate_waves(
    U,
    fetch_m,
    duration_hours,
    depth_m,
    current_ms=0.0,
    reference=None,
    local_diagnostics=True
):
    """
    Calculate final wave height using a constant
    reference amplification factor.

    Depth-limited waves are NOT amplified.
    """

    if reference is None:

        reference = make_reference(
            U,
            fetch_m,
            duration_hours,
            depth_m,
            current_ms
        )

    # ----------------------------------------------
    # Fetch-limited conditions
    # ----------------------------------------------

    hs_f = hs_fetch(
        U,
        fetch_m
    )

    ts_f = ts_fetch(
        U,
        fetch_m
    )

    # ----------------------------------------------
    # Duration-limited conditions
    # ----------------------------------------------

    fetch_d, hs_d, ts_d = duration_limited_values(
        U,
        duration_hours
    )

    # ----------------------------------------------
    # Depth-limited conditions
    # ----------------------------------------------

    hs_b = hs_depth_limited(
        depth_m
    )

    # ----------------------------------------------
    # Uncorrected SMB conditions
    # ----------------------------------------------

    hs_potential = min(
        hs_f,
        hs_d
    )

    ts = min(
        ts_f,
        ts_d
    )

    hs_no_current = min(
        hs_potential,
        hs_b
    )

    # ----------------------------------------------
    # Local wave blocking diagnostic
    # ----------------------------------------------

    local_blocked = (

        ts > 0

        and reference.blocking_period is not None

        and ts <= (
            reference.blocking_period
            * (1.0 + 1e-10)
        )
    )

    # Local dispersion is used only for:
    #
    # - Wavelength
    # - Intrinsic wave period
    # - Group velocity
    # - Wave blocking diagnostics
    #
    # The local amplification factor is NOT
    # used in the final Hs calculation.

    if local_diagnostics:

        wc = wave_current_interaction(
            ts,
            depth_m,
            current_ms
        )

    else:

        wc = None

    # ----------------------------------------------
    # Final significant wave height
    # ----------------------------------------------

    if hs_potential <= 0 or ts <= 0:

        hs_current_potential = 0.0

        hs_final = 0.0

        applied_factor = 1.0

        limiting = "No waves"

    # ----------------------------------------------
    # Depth limited: NO current amplification
    # ----------------------------------------------

    elif hs_potential >= hs_b:

        hs_current_potential = hs_b

        hs_final = hs_b

        applied_factor = 1.0

        limiting = (
            "Depth limited (no current factor)"
        )

    # ----------------------------------------------
    # Reference factor unavailable
    # ----------------------------------------------

    elif reference.factor is None:

        hs_current_potential = None

        hs_final = None

        applied_factor = None

        limiting = (
            "Reference factor unavailable"
        )

    # ----------------------------------------------
    # Fetch or duration limited:
    # apply SINGLE reference amplification factor
    # ----------------------------------------------

    else:

        applied_factor = reference.factor

        hs_current_potential = (
            applied_factor
            * hs_potential
        )

        # Apply depth limitation after
        # current amplification.

        hs_final = min(
            hs_current_potential,
            hs_b
        )

        if hs_b <= hs_current_potential:

            limiting = (
                "Depth limited after correction"
            )

        elif hs_d <= hs_f:

            limiting = "Duration limited"

        else:

            limiting = "Fetch limited"

    # ----------------------------------------------
    # Actual change in Hs
    # ----------------------------------------------

    if (
        hs_final is not None
        and hs_no_current > 0
    ):

        change = (

            hs_final / hs_no_current
            - 1.0

        ) * 100.0

    else:

        change = None

    # ----------------------------------------------
    # Wave steepness
    # ----------------------------------------------

    if (

        hs_final is not None

        and wc is not None

        and wc.wavelength is not None

    ):

        steepness = (
            hs_final / wc.wavelength
        )

    else:

        steepness = None

    return {

        "hs_f": hs_f,

        "ts_f": ts_f,

        "fetch_d": fetch_d,

        "hs_d": hs_d,

        "ts_d": ts_d,

        "hs_b": hs_b,

        "hs_potential": hs_potential,

        "ts": ts,

        "hs_no_current": hs_no_current,

        "wc": wc,

        "hs_current_potential": hs_current_potential,

        "hs": hs_final,

        "limiting": limiting,

        "change": change,

        "steepness": steepness,

        "reference": reference,

        "applied_factor": applied_factor,

        "local_blocked": local_blocked
    }


# --------------------------------------------------
# FINAL HS AT A GIVEN DURATION
# --------------------------------------------------

def hs_final_at_duration(
    U,
    fetch_m,
    duration_hours,
    depth_m,
    current_ms=0.0,
    reference=None
):

    return calculate_waves(

        U,

        fetch_m,

        duration_hours,

        depth_m,

        current_ms,

        reference,

        local_diagnostics=False

    )["hs"]


# --------------------------------------------------
# STREAMLIT APPLICATION
# --------------------------------------------------

def main():

    import streamlit as st
    import numpy as np
    import matplotlib.pyplot as plt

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
        "and depth-limited significant waves, "
        "including a fixed wave-current "
        "amplification factor."
    )

    st.caption(
        "Fixed significant breaker index: 0.55. "
        "Preliminary estimates; not a navigation "
        "or engineering design tool."
    )

    # --------------------------------------------------
    # INPUT CONDITIONS
    # --------------------------------------------------

    st.header("Input conditions")

    col1, col2 = st.columns(2)

    with col1:

        wind_unit = st.selectbox(

            "Wind speed units",

            ["knots", "Beaufort", "m/s"]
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

            wind_value = st.selectbox(

                "Beaufort force",

                list(range(13)),

                index=6
            )

            U = BEAUFORT_MS[wind_value]

            st.caption(
                f"Representative wind speed: "
                f"{U:.2f} m/s"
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

            ["nautical miles", "km"]
        )

        if fetch_unit == "nautical miles":

            fetch_value = st.number_input(

                "Fetch (nautical miles)",

                min_value=0.0,

                value=10.0,

                step=1.0
            )

            fetch_m = (
                fetch_value * NM_TO_M
            )

        else:

            fetch_value = st.number_input(

                "Fetch (km)",

                min_value=0.0,

                value=10.0,

                step=1.0
            )

            fetch_m = (
                fetch_value * KM_TO_M
            )

    # --------------------------------------------------
    # WIND DURATION AND WATER DEPTH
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
    # CURRENT CONDITIONS
    # --------------------------------------------------

    st.subheader(
        "Current conditions"
    )

    col5, col6 = st.columns(2)

    with col5:

        current_unit = st.selectbox(

            "Current speed units",

            ["knots", "m/s"]
        )

        current_value = st.number_input(

            f"Current speed ({current_unit})",

            min_value=0.0,

            value=0.0,

            step=0.1,

            format="%.2f"
        )

        if current_unit == "knots":

            current_speed_ms = (
                current_value * KNOT_TO_MS
            )

        else:

            current_speed_ms = current_value

    with col6:

        angle_deg = st.slider(

            "Angle between wave and current direction (°)",

            min_value=0,

            max_value=180,

            value=180,

            step=1,

            help=(

                "0° = following current. "

                "90° = perpendicular current. "

                "180° = opposing current. "

                "Use the direction in which "
                "the waves and current travel."
            )
        )

        st.caption(
            "0° following | "
            "90° perpendicular | "
            "180° opposing"
        )

    current_ms = projected_current(

        current_speed_ms,

        angle_deg
    )

    st.write(

        f"Along-wave current: "

        f"**{current_ms:+.3f} m/s** "

        f"({current_ms / KNOT_TO_MS:+.2f} knots). "

        "Negative = opposing current."
    )

    # --------------------------------------------------
    # AMPLIFICATION REFERENCE OPTION
    # --------------------------------------------------

    reference_mode = st.selectbox(

        "Amplification reference",

        [
            "Entered duration",
            "Fetch-limited maximum"
        ],

        help=(

            "Entered duration uses the maximum "
            "attainable waves at the selected duration. "

            "Fetch-limited maximum uses the period "
            "for the full entered fetch, independent "
            "of wind duration."
        )
    )

    st.caption(

        "A single current amplification factor "
        "is used throughout the duration graph. "

        "No amplification is applied when waves "
        "are already depth limited."
    )

    # --------------------------------------------------
    # METHODOLOGY AND ASSUMPTIONS
    # --------------------------------------------------

    with st.expander(
        "ℹ️ Methodology & assumptions"
    ):

        st.markdown(r"""
        The calculator uses the
        **Sverdrup–Munk–Bretschneider (SMB) method**
        to estimate significant wave conditions.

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

        The SMB minimum-duration formula is inverted
        numerically to determine the equivalent fetch
        corresponding to the entered wind duration.

        ### Initial wave conditions

        $$
        H_{s,0}=\min(H_{s,f},H_{s,d})
        $$

        $$
        T_s=\min(T_{s,f},T_{s,d})
        $$

        ### Reference amplification factor

        Unlike a duration-dependent amplification
        model, this calculator uses one fixed
        amplification factor.

        Two reference methods are available:

        **Entered duration**

        $$
        T_{ref}=\min(T_{s,f},T_{s,d})
        $$

        **Fetch-limited maximum**

        $$
        T_{ref}=T_{s,f}
        $$

        The reference amplification factor is
        calculated once and applied across the
        entire duration curve.

        ### Effective current velocity

        $$
        U_c=V_c\cos(\theta)
        $$

        ### Reference angular frequency

        $$
        \omega=\frac{2\pi}{T_{ref}}
        $$

        ### Finite-depth dispersion relationship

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
        \left(
        1+\frac{2kh}{\sinh(2kh)}
        \right)
        $$

        ### Fixed amplification factor

        $$
        K_{ref}=
        \sqrt{
        \frac{\sigma}{\omega}
        \frac{C_{g,0}}{C_g+U_c}
        }
        $$

        The amplification factor is constant for
        the chosen reference conditions.

        ### Depth limitation

        $$
        H_{s,b}=0.55h
        $$

        ### Final significant wave height

        When the original SMB result is already
        depth limited:

        $$
        H_s=H_{s,b}
        $$

        No current amplification is applied.

        For fetch- or duration-limited waves:

        $$
        H_s=
        \min(
        K_{ref}H_{s,0},
        H_{s,b}
        )
        $$

        ### Combined final equation

        $$
        H_s(t)=
        \begin{cases}
        H_{s,b},&
        H_{s,0}(t)\geq H_{s,b}
        \\
        \min(K_{ref}H_{s,0}(t),H_{s,b}),&
        H_{s,0}(t)<H_{s,b}
        \end{cases}
        $$

        ### Wave blocking

        Linear wave blocking occurs when:

        $$
        C_g+U_c=0
        $$

        Wave blocking is retained as a diagnostic
        and calculated independently of the fixed
        amplification factor.

        If the reference wave conditions themselves
        are blocked or near blocking, the fixed
        amplification factor is unavailable.

        ### Important assumptions

        - Wind speed and direction are constant.

        - Fetch is represented by an effective
          straight-line distance.

        - Wind blows continuously over the
          specified duration.

        - Current speed and direction are constant.

        - The amplification factor is calculated
          once from the selected reference period.

        - Waves are NOT amplified if the original
          SMB wave height is already depth limited.

        - Amplified waves cannot exceed the
          significant depth-breaking limit.

        - The significant breaker index is 0.55.

        - Local wavelength and intrinsic period
          are calculated at the selected duration,
          but local amplification is not applied.

        - The model does not explicitly calculate
          wind generation within a current,
          wave reflection, current-induced breaking,
          dissipation or directional refraction.

        - A fixed amplification factor is a practical
          screening approximation, not a physical
          wave-action solution at all durations.

        - For following currents, bypassing the
          correction when waves become depth limited
          can introduce a discontinuity.

        - The reference factor is rejected when
          ground-relative group velocity falls below
          20% of its zero-current value. This is a
          screening threshold, not a validated
          breaking criterion.

        - Results within a wave-blocking region
          are screening estimates only.

        - Detailed engineering and marine safety
          assessments require a validated wave model
          and site-specific data.
        """)

        st.caption(
            "All internal calculations use SI units."
        )

    # --------------------------------------------------
    # VALIDATE INPUTS
    # --------------------------------------------------

    if U <= 0 or fetch_m <= 0:

        st.warning(
            "Enter a wind speed and fetch "
            "greater than zero."
        )

        return

    # --------------------------------------------------
    # CALCULATE SINGLE REFERENCE FACTOR
    # --------------------------------------------------

    reference = make_reference(

        U,

        fetch_m,

        duration_hours,

        depth_m,

        current_ms,

        reference_mode
    )

    # --------------------------------------------------
    # CALCULATE SELECTED WAVE CONDITIONS
    # --------------------------------------------------

    r = calculate_waves(

        U,

        fetch_m,

        duration_hours,

        depth_m,

        current_ms,

        reference
    )

    wc = r["wc"]

    hs = r["hs"]

    # --------------------------------------------------
    # NUMBER FORMATTING
    # --------------------------------------------------

    def fmt(
        x,
        digits=2,
        unit=""
    ):

        if x is None:

            return "Unavailable"

        return f"{x:.{digits}f}{unit}"

    # --------------------------------------------------
    # RESULTS
    # --------------------------------------------------

    st.header("Results")

    # Reference blocking warning.

    if reference.wave.status in (

        "Wave blocking",

        "Near wave blocking"
    ):

        st.warning(

            "Reference wave conditions are blocked "
            "or near blocking. "

            "No reliable fixed amplification factor "
            "can be calculated. "

            "Original depth-limited values are retained "
            "where the depth-bypass rule applies."
        )

    # Local wave blocking diagnostic.

    if wc.status == "Wave blocking":

        st.warning(

            "The selected wave period is blocked "
            "in the linear propagation model. "

            "Any fixed-factor or depth-bypass wave "
            "height shown is a screening approximation, "
            "not a valid propagating-wave prediction. "

            "Wave blocking does not mean calm water."
        )

    elif wc.status == "Near wave blocking":

        st.warning(

            "Selected wave conditions are close "
            "to wave blocking. "

            "Current-induced breaking and reflection "
            "are not explicitly modelled."
        )

    if (

        reference.factor is not None

        and reference.factor < 1

        and r["hs_potential"] >= r["hs_b"]
    ):

        st.caption(

            "Following-current reduction was bypassed "
            "because the original wave is already "
            "depth limited."
        )

    # --------------------------------------------------
    # MAIN RESULT METRICS
    # --------------------------------------------------

    r1, r2, r3 = st.columns(3)

    r1.metric(

        "Final significant wave height",

        fmt(hs, 2, " m"),

        delta=(

            None

            if r["change"] is None

            else f'{r["change"]:+.1f}% vs no current'
        ),

        delta_color="off"
    )

    r2.metric(

        "Final significant wave period",

        fmt(r["ts"], 2, " s")
    )

    r3.metric(

        "Controlling limitation",

        r["limiting"]
    )

    r4, r5, r6 = st.columns(3)

    r4.metric(

        "Final Hs without current",

        fmt(
            r["hs_no_current"],
            2,
            " m"
        )
    )

    r5.metric(

        "Fixed reference factor",

        fmt(
            reference.factor,
            3,
            "×"
        )
    )

    r6.metric(

        "Applied amplification factor",

        fmt(
            r["applied_factor"],
            3,
            "×"
        )
    )

    # --------------------------------------------------
    # REFERENCE WAVE CONDITIONS
    # --------------------------------------------------

    st.subheader(
        "Reference amplification conditions"
    )

    st.write(

        f"Reference method: "

        f"**{reference.mode}**"
    )

    st.write(

        f"Reference Hs before depth limitation: "

        f"**{reference.height:.2f} m**"
    )

    st.write(

        f"Reference wave period: "

        f"**{reference.period:.2f} s**"
    )

    st.write(

        f"Reference current status: "

        f"**{reference.wave.status}**"
    )

    st.caption(

        f"Selected-period diagnostic: "

        f"{wc.status}"
    )

    # --------------------------------------------------
    # WAVE HEIGHT LIMITATIONS
    # --------------------------------------------------

    st.subheader(
        "Wave height limitations"
    )

    height_rows = [

        (
            "Fetch limited",
            r["hs_f"]
        ),

        (
            "Duration limited",
            r["hs_d"]
        ),

        (
            "SMB potential before depth and current",
            r["hs_potential"]
        ),

        (
            "Potential after fixed correction or depth bypass",
            r["hs_current_potential"]
        ),

        (
            "Depth limit",
            r["hs_b"]
        ),

        (
            "Final Hs without current",
            r["hs_no_current"]
        ),

        (
            "Final Hs including current",
            hs
        )
    ]

    st.table({

        "Condition": [

            item[0]

            for item in height_rows
        ],

        "Significant wave height (m)": [

            fmt(item[1], 3)

            for item in height_rows
        ]
    })

    # --------------------------------------------------
    # WAVE PERIOD, WAVELENGTH AND STEEPNESS
    # --------------------------------------------------

    st.subheader(

        "Wave period, wavelength and steepness"
    )

    st.table({

        "Parameter": [

            "Fetch-limited period (s)",

            "Duration-limited period (s)",

            "Absolute period (s)",

            "Intrinsic period with current (s)",

            "Wavelength without current (m)",

            "Wavelength with current (m)",

            "Ground-relative group velocity (m/s)",

            "Final wave steepness Hs/L",

            "Equivalent duration fetch (km)"
        ],

        "Value": [

            fmt(r["ts_f"]),

            fmt(r["ts_d"]),

            fmt(r["ts"]),

            fmt(wc.intrinsic_period),

            fmt(wc.wavelength_0),

            fmt(wc.wavelength),

            fmt(
                wc.group_speed_ground,
                3
            ),

            fmt(
                r["steepness"],
                4
            ),

            fmt(
                r["fetch_d"] / KM_TO_M
            )
        ]
    })

    # --------------------------------------------------
    # PERCENTAGE AMPLIFICATION
    # --------------------------------------------------

    if reference.factor is not None:

        amplification_percent = (

            reference.factor - 1.0

        ) * 100.0

        st.write(

            f"Fixed reference amplification: "

            f"**{amplification_percent:+.1f}%**"
        )

    if r["change"] is not None:

        st.write(

            f"Actual change after depth limitation: "

            f"**{r['change']:+.1f}%**"
        )

    # --------------------------------------------------
    # WAVE STEEPNESS WARNING
    # --------------------------------------------------

    if r["steepness"] is not None:

        kh = (

            2.0 * math.pi

            * depth_m

            / wc.wavelength
        )

        miche_limit = (

            0.142

            * math.tanh(kh)
        )

        if r["steepness"] >= miche_limit:

            st.warning(

                "Estimated Hs/wavelength reaches "
                "or exceeds a Miche-type regular-wave "
                "steepness limit. "

                "This indicates that the estimate "
                "may be physically questionable. "

                "A separate breaking correction "
                "has not been applied."
            )

    # --------------------------------------------------
    # CHART: SIGNIFICANT WAVE HEIGHT VS DURATION
    # --------------------------------------------------

    st.header(

        "Significant wave height versus wind duration"
    )

    # X-axis ends one hour after entered duration.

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

    # --------------------------------------------------
    # IMPORTANT:
    #
    # The SAME reference amplification factor
    # is passed into every calculation.
    #
    # It is NOT recalculated for each duration.
    # --------------------------------------------------

    results = [

        calculate_waves(

            U,

            fetch_m,

            t,

            depth_m,

            current_ms,

            reference,

            local_diagnostics=False
        )

        for t in duration_range
    ]

    # ----------------------------------------------
    # Duration-limited curve
    # ----------------------------------------------

    hs_duration_curve = np.array([

        a["hs_d"]

        for a in results
    ])

    # ----------------------------------------------
    # Fetch limit
    # ----------------------------------------------

    hs_fetch_line = np.full(

        len(duration_range),

        r["hs_f"]
    )

    # ----------------------------------------------
    # Depth limit
    # ----------------------------------------------

    hs_depth_line = np.full(

        len(duration_range),

        r["hs_b"]
    )

    # ----------------------------------------------
    # Final Hs without current
    # ----------------------------------------------

    hs_without_curve = np.array([

        a["hs_no_current"]

        for a in results
    ])

    # ----------------------------------------------
    # Final Hs including fixed amplification
    # ----------------------------------------------

    hs_final_curve = np.array([

        float("nan")

        if a["hs"] is None

        else a["hs"]

        for a in results
    ])

    # ----------------------------------------------
    # Selected-duration result
    # ----------------------------------------------

    selected_hs = hs_final_at_duration(

        U,

        fetch_m,

        duration_hours,

        depth_m,

        current_ms,

        reference
    )

    # Ensure marker matches headline result.

    assert (

        selected_hs is None

        and hs is None

    ) or (

        selected_hs is not None

        and hs is not None

        and abs(selected_hs - hs) < 1e-9
    )

    # ----------------------------------------------
    # Create chart
    # ----------------------------------------------

    fig, ax = plt.subplots(

        figsize=(11, 5)
    )

    ax.plot(

        duration_range,

        hs_duration_curve,

        "--",

        linewidth=1.4,

        color="#64748b",

        label="SMB duration-only potential"
    )

    ax.plot(

        duration_range,

        hs_fetch_line,

        ":",

        linewidth=1.7,

        color="#0f766e",

        label="SMB fetch limit"
    )

    ax.plot(

        duration_range,

        hs_depth_line,

        "-.",

        linewidth=1.7,

        color="#a16207",

        label="Depth limit"
    )

    # ----------------------------------------------
    # Zero-current conditions
    # ----------------------------------------------

    if current_ms == 0.0:

        ax.plot(

            duration_range,

            hs_final_curve,

            color="#0369a1",

            linewidth=2.8,

            label="Final Hs (with / without current)"
        )

    # ----------------------------------------------
    # Current conditions
    # ----------------------------------------------

    else:

        ax.plot(

            duration_range,

            hs_without_curve,

            "--",

            color="#64748b",

            linewidth=2.0,

            label="Final Hs without current"
        )

        ax.plot(

            duration_range,

            hs_final_curve,

            color="#0369a1",

            linewidth=2.8,

            label="Final Hs with fixed amplification"
        )

    # ----------------------------------------------
    # Selected-duration marker
    # ----------------------------------------------

    if selected_hs is not None:

        ax.scatter(

            duration_hours,

            selected_hs,

            s=70,

            color="#0369a1",

            zorder=5,

            label="Selected duration: final Hs"
        )

    ax.axvline(

        duration_hours,

        linestyle="--",

        linewidth=1,

        color="#64748b"
    )

    # ----------------------------------------------
    # Wave blocking screening regions
    # ----------------------------------------------

    blocked = np.array([

        a["local_blocked"]

        for a in results
    ])

    if blocked.any():

        ax.fill_between(

            duration_range,

            0,

            1,

            where=blocked,

            transform=ax.get_xaxis_transform(),

            alpha=0.12,

            color="#b91c1c",

            label="Local wave blocking (screening flag)"
        )

    # ----------------------------------------------
    # Chart formatting
    # ----------------------------------------------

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

        max_duration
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

        "The amplification factor remains constant "
        "throughout the duration curve, except where "
        "the original wave height is already depth "
        "limited. "

        "Red shaded regions indicate local periods "
        "that would be blocked according to linear "
        "wave propagation theory. "

        "Any wave height shown in these regions "
        "is a screening estimate and not a valid "
        "incident-wave transformation. "

        "Curve gaps indicate an unavailable reference "
        "amplification factor. "

        "The x-axis ends one hour after the entered "
        "wind duration."
    )

    # Following-current discontinuity warning.

    if (

        reference.factor is not None

        and reference.factor < 1

        and any(

            a["hs_potential"] >= a["hs_b"]

            for a in results
        )

        and any(

            0 < a["hs_potential"] < a["hs_b"]

            for a in results
        )

    ):

        st.info(

            "The selected depth-bypass rule may "
            "produce a discontinuity for following "
            "currents as current reduction stops "
            "at the original depth limit."
        )

    # --------------------------------------------------
    # CSV DOWNLOAD
    # --------------------------------------------------

    st.header(

        "Export results"
    )

    rows = [

        (
            "Wind speed",
            wind_value,
            wind_unit
        ),

        (
            "Wind speed converted",
            U,
            "m/s"
        ),

        (
            "Fetch",
            fetch_value,
            fetch_unit
        ),

        (
            "Fetch converted",
            fetch_m,
            "m"
        ),

        (
            "Wind duration",
            duration_hours,
            "hours"
        ),

        (
            "Breaking depth",
            depth_m,
            "m"
        ),

        (
            "Breaker index",
            GAMMA_BR,
            "-"
        ),

        (
            "Current speed",
            current_value,
            current_unit
        ),

        (
            "Current speed converted",
            current_speed_ms,
            "m/s"
        ),

        (
            "Wave-current angle",
            angle_deg,
            "degrees"
        ),

        (
            "Along-wave current (negative opposing)",
            current_ms,
            "m/s"
        ),

        (
            "Selected-period current diagnostic",
            wc.status,
            ""
        ),

        (
            "Reference mode",
            reference.mode,
            ""
        ),

        (
            "Reference period",
            reference.period,
            "s"
        ),

        (
            "Reference uncapped Hs",
            reference.height,
            "m"
        ),

        (
            "Reference status",
            reference.wave.status,
            ""
        ),

        (
            "Reference raw linear factor",
            reference.wave.factor,
            "-"
        ),

        (
            "Local wave blocking",
            r["local_blocked"],
            ""
        ),

        (
            "Critical blocking period",
            reference.blocking_period,
            "s"
        ),

        (
            "Fetch-limited Hs",
            r["hs_f"],
            "m"
        ),

        (
            "Duration-limited Hs",
            r["hs_d"],
            "m"
        ),

        (
            "Uncapped SMB Hs",
            r["hs_potential"],
            "m"
        ),

        (
            "Depth-limited Hs",
            r["hs_b"],
            "m"
        ),

        (
            "Final Hs without current",
            r["hs_no_current"],
            "m"
        ),

        (
            "Fixed reference factor",
            reference.factor,
            "-"
        ),

        (
            "Applied current factor",
            r["applied_factor"],
            "-"
        ),

        (
            "Potential Hs after fixed correction or depth bypass",
            r["hs_current_potential"],
            "m"
        ),

        (
            "Final Hs",
            hs,
            "m"
        ),

        (
            "Final Hs change",
            r["change"],
            "%"
        ),

        (
            "Fetch-limited Ts",
            r["ts_f"],
            "s"
        ),

        (
            "Duration-limited Ts",
            r["ts_d"],
            "s"
        ),

        (
            "Final absolute Ts",
            r["ts"],
            "s"
        ),

        (
            "Intrinsic Ts",
            wc.intrinsic_period,
            "s"
        ),

        (
            "Wavelength without current",
            wc.wavelength_0,
            "m"
        ),

        (
            "Wavelength with current",
            wc.wavelength,
            "m"
        ),

        (
            "Ground-relative group velocity",
            wc.group_speed_ground,
            "m/s"
        ),

        (
            "Final wave steepness Hs/L",
            r["steepness"],
            "-"
        ),

        (
            "Equivalent duration fetch",
            r["fetch_d"],
            "m"
        ),

        (
            "Controlling limitation",
            r["limiting"],
            ""
        )
    ]

    csv_buffer = io.StringIO()

    writer = csv.writer(csv_buffer)

    writer.writerow([

        "Parameter",

        "Value",

        "Unit"
    ])

    for parameter, value, unit in rows:

        writer.writerow([

            parameter,

            "" if value is None else value,

            unit
        ])

    st.download_button(

        label="Download results as CSV",

        data=csv_buffer.getvalue(),

        file_name="smb_wave_fixed_results.csv",

        mime="text/csv"
    )


# --------------------------------------------------
# RUN APPLICATION
# --------------------------------------------------

if __name__ == "__main__":

    main()
