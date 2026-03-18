import streamlit as st
from datetime import datetime

import warnings

import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import OptimizeWarning, curve_fit, differential_evolution
from scipy.signal import lombscargle


# ============================================================
# MODEL
# ============================================================

def unsigned_projected_model(t, A, P, t0, C):
    """
    Model for projected moon distance when only unsigned separation is known.
    t  = time in days
    A  = amplitude
    P  = orbital period in days
    t0 = phase offset in days
    C  = vertical offset
    """
    return C + A * np.abs(np.cos(2 * np.pi * (t - t0) / P))


# ============================================================
# FITTING
# ============================================================

def fit_moon_period(times_days, distances, moon_name):
    """Fit the unsigned projected distance data to estimate the orbital period.

    This function uses a global optimizer (differential evolution) to find a
    robust starting point for the period (P), then refines the solution with
    `curve_fit` to estimate parameter uncertainties.
    """
    moon_name = moon_name.lower().strip()

    if moon_name == "ganymede":
        P_min, P_max = 2.0, 10.0
    elif moon_name == "callisto":
        P_min, P_max = 10.0, 15.0
    elif moon_name == "io":
        P_min, P_max = 0.5, 5.0
    elif moon_name == "europa":
        P_min, P_max = 1.0, 6.0
    else:
        raise ValueError("Must be one of Jupiter's moons")

    # Bounds for the fit parameters
    A_bound = 10 * max(np.max(distances) - np.min(distances), 1.0)
    C_min = np.min(distances)
    C_max = np.max(distances)

    bounds = [
        (0, A_bound),        # amplitude A
        (P_min, P_max),      # period P
        (0, P_max),          # phase offset t0
        (C_min - A_bound, C_max + A_bound),  # vertical offset C
    ]

    def _sse(params):
        y = unsigned_projected_model(times_days, *params)
        return np.sum((distances - y) ** 2)

    def estimate_period_lombscargle(times_days, distances, P_min, P_max):
        """Estimate a period using Lomb-Scargle.

        Data are unsigned distances (|cos|), so the strongest Lomb-Scargle peak
        is often at half the true orbital period. This function returns an
        estimate that is adjusted to fall in [P_min, P_max] when possible.
        """
        y = distances - np.mean(distances)

        # Search over a frequency grid corresponding to periods in [P_min/2, P_max]
        min_period = max(0.1, P_min * 0.5)
        max_period = P_max
        n_periods = 2000
        periods = np.linspace(min_period, max_period, n_periods)
        freqs = 2 * np.pi / periods

        power = lombscargle(times_days, y, freqs, precenter=False)
        best_period = periods[np.argmax(power)]

        # If the best period is below the expected range, it's probably the
        # half-period signature of |cos|; try doubling it if that stays valid.
        if best_period < P_min and best_period * 2 <= P_max:
            best_period = best_period * 2

        return best_period

    P_lomb = estimate_period_lombscargle(times_days, distances, P_min, P_max)

    # Use a global optimizer to reduce dependence on initial guess.
    # Differential evolution can fail on very small/spare data sets; when it does,
    # we fall back to a conservative local guess.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = differential_evolution(
            _sse,
            bounds,
            maxiter=500,
            popsize=20,
            tol=1e-6,
            polish=True,
        )

    global_optimization_failed = False
    if not result.success:
        global_optimization_failed = True
        global_popt = np.array([
            0.5 * A_bound,
            0.5 * (P_min + P_max),
            0.0,
            0.5 * (C_min + C_max),
        ])
    else:
        global_popt = result.x

    # Refine with curve_fit to get covariance (uncertainties)
    best_popt = global_popt
    best_pcov = None

    # Use Lomb-Scargle period as a better initial guess if it is finite
    try:
        p0 = global_popt.copy()
        if np.isfinite(P_lomb):
            p0[1] = np.clip(P_lomb, P_min, P_max)
    except Exception:
        p0 = global_popt

    def _try_curve_fit(p0):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", OptimizeWarning)
                popt, pcov = curve_fit(
                    unsigned_projected_model,
                    times_days,
                    distances,
                    p0=p0,
                    bounds=([b[0] for b in bounds], [b[1] for b in bounds]),
                    maxfev=20000,
                )
            residuals = distances - unsigned_projected_model(times_days, *popt)
            sse = np.sum(residuals ** 2)
            return popt, pcov, sse
        except Exception:
            return None, None, np.inf

    # Try refinement with Lomb-Scargle informed initial guess
    popt, pcov, sse = _try_curve_fit(p0)
    best_popt = popt if popt is not None else best_popt
    best_pcov = pcov if pcov is not None else best_pcov

    # If that didn’t work, try a few phase offsets to improve robustness
    if popt is None:
        best_sse = np.inf
        for t0 in np.linspace(0, P_max, 12):
            p0_try = np.array([p0[0], p0[1], t0, p0[3]])
            popt_try, pcov_try, sse_try = _try_curve_fit(p0_try)
            if sse_try < best_sse and popt_try is not None:
                best_sse = sse_try
                best_popt = popt_try
                best_pcov = pcov_try

    A_fit, P_fit, t0_fit, C_fit = best_popt

    try:
        P_unc = np.sqrt(np.diag(best_pcov))[1]
    except Exception:
        P_unc = np.nan

    return {
        "A": A_fit,
        "P": P_fit,
        "t0": t0_fit,
        "C": C_fit,
        "P_unc": P_unc,
        "P_ls": P_lomb,
        "global_optimization_failed": global_optimization_failed,
    }


# ============================================================
# INPUT PARSING
# ============================================================

def parse_input_lines(raw_text):
    """
    Expected format, one line per measurement:
    YYYY-MM-DD HH:MM, distance

    Example:
    2026-02-24 03:10, 2.30
    2026-02-25 03:08, 1.55
    """
    lines = raw_text.strip().splitlines()
    parsed = []

    for i, line in enumerate(lines, start=1):
        line = line.strip()

        if not line:
            continue

        if "," not in line:
            raise ValueError(
                f"Line {i} is missing a comma.\n\n"
                f"Use this format:\nYYYY-MM-DD HH:MM, distance"
            )

        date_str, dist_str = line.split(",", 1)
        date_str = date_str.strip()
        dist_str = dist_str.strip()

        try:
            dt = datetime.strptime(date_str, "%Y-%m-%d %H:%M")
        except ValueError:
            raise ValueError(
                f"Line {i} has an invalid date/time.\n\n"
                f"Use this format exactly:\nYYYY-MM-DD HH:MM"
            )

        try:
            dist = float(dist_str)
        except ValueError:
            raise ValueError(
                f"Line {i} has an invalid distance value.\n\n"
                f"Distance must be a number."
            )

        parsed.append((dt, dist))

    if len(parsed) < 4:
        raise ValueError("Please enter at least 4 measurements.")

    parsed.sort(key=lambda x: x[0])

    t_ref = parsed[0][0]
    times_days = np.array(
        [(dt - t_ref).total_seconds() / 86400.0 for dt, _ in parsed],
        dtype=float
    )
    distances = np.array([dist for _, dist in parsed], dtype=float)

    return times_days, distances, t_ref


EXAMPLE_TEXT = """2026-02-24 03:10, 2.30
2026-02-25 03:08, 1.55
2026-03-03 03:12, 2.85
2026-03-04 03:09, 2.20
2026-03-10 03:14, 0.95
2026-03-11 03:06, 1.70"""

def main():
    st.title("Jupiter Moon Period Fitter")

    st.markdown("""
    ### Instructions
    1. Select the moon.
    2. Enter one measurement per line in this format:
       ```
       YYYY-MM-DD HH:MM, distance
       ```
    3. Click 'Fit Period'.
    """)

    moon_name = st.selectbox(
        "Select moon:",
        ["Io", "Europa", "Ganymede", "Callisto"],
        index=2  # Default to Ganymede
    )

    raw_text = st.text_area(
        "Paste your measurements below:",
        value=EXAMPLE_TEXT,
        height=200
    )

    if st.button("Fit Period"):
        try:
            times_days, distances, t_ref = parse_input_lines(raw_text)
            fit_result = fit_moon_period(times_days, distances, moon_name)

            period = fit_result["P"]
            period_unc = fit_result["P_unc"]
            P_ls = fit_result.get("P_ls", np.nan)
            global_failed = fit_result.get("global_optimization_failed", False)

            ls_text = (
                f" (Lomb-Scargle estimate: {P_ls:.3f} d)"
                if np.isfinite(P_ls)
                else ""
            )

            fallback_text = (
                "\n\n**Note:** Global optimization failed, used fallback fit."
                if global_failed
                else ""
            )

            if np.isfinite(period_unc):
                st.success(
                    f"Estimated orbital period for {moon_name}: "
                    f"{period:.3f} ± {period_unc:.3f} days" + ls_text + fallback_text
                )
            else:
                st.success(
                    f"Estimated orbital period for {moon_name}: "
                    f"{period:.3f} days" + ls_text + fallback_text
                )

            # Generate and display plots
            P_fit = fit_result["P"]
            A_fit = fit_result["A"]
            t0_fit = fit_result["t0"]
            C_fit = fit_result["C"]

            # Plot 1: data vs time
            t_fine = np.linspace(np.min(times_days), np.max(times_days), 1000)
            y_fine = unsigned_projected_model(t_fine, A_fit, P_fit, t0_fit, C_fit)

            fig1, ax1 = plt.subplots(figsize=(9, 5))
            ax1.scatter(times_days, distances, s=60, label="Measured data")
            ax1.plot(t_fine, y_fine, linewidth=2, label=f"Best fit (P = {P_fit:.3f} d)")
            ax1.set_xlabel("Time since first observation (days)")
            ax1.set_ylabel("Projected distance")
            ax1.set_title(f"{moon_name} projected distance vs time")
            ax1.legend()
            fig1.tight_layout()

            st.pyplot(fig1)

            # Plot 2: phase-folded plot
            phase = ((times_days - t0_fit) % P_fit) / P_fit

            phase_fine = np.linspace(0, 1, 1000)
            y_phase_fine = unsigned_projected_model(
                phase_fine * P_fit + t0_fit, A_fit, P_fit, t0_fit, C_fit
            )

            fig2, ax2 = plt.subplots(figsize=(9, 5))
            ax2.scatter(phase, distances, s=60, label="Measured data")
            ax2.plot(phase_fine, y_phase_fine, linewidth=2, label=f"Best fit (P = {P_fit:.3f} d)")
            ax2.set_xlabel("Orbital phase")
            ax2.set_ylabel("Projected distance")
            ax2.set_title(f"{moon_name} phase-folded projected distance")
            ax2.legend()
            fig2.tight_layout()

            st.pyplot(fig2)

        except Exception as e:
            st.error(f"Input Error: {str(e)}")

if __name__ == "__main__":
    main()