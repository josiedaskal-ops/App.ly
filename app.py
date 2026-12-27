import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# =====================================================
# CAPT - COMPUTATIONAL ACOUSTIC PHANTOM TOMOGRAPHY
# APPLICATION VERSION 1.0
# =====================================================

st.set_page_config(
    page_title="CAPT | Research Platform",
    page_icon="🔬",
    layout="wide"
)

st.markdown("""
<style>
.stApp {
    background-color: #101722;
    color: #E7EDF5;
}
.block-container {
    padding-top: 2rem;
}
[data-testid="stMetric"] {
    background-color: #1B2939;
    padding: 15px;
    border-radius: 10px;
}
</style>
""", unsafe_allow_html=True)

# =====================================================
# MATHEMATICAL ENGINE
# =====================================================

def amplitude_ratio(A0, A1):
    if np.any(np.asarray(A0) <= 0):
        raise ValueError("Baseline amplitude must be positive.")
    if np.any(np.asarray(A1) <= 0):
        raise ValueError("Test amplitude must be positive.")
    return np.asarray(A1) / np.asarray(A0)


def amplitude_change_db(A0, A1):
    return 20 * np.log10(amplitude_ratio(A0, A1))


def phase_difference(phi0, phi1):
    return np.angle(np.exp(1j * (np.asarray(phi1) - np.asarray(phi0))))


def circular_mean(phases):
    return np.angle(np.mean(np.exp(1j * phases), axis=0))


def circular_std(phases):
    resultant = np.abs(np.mean(np.exp(1j * phases), axis=0))
    resultant = np.clip(resultant, 1e-12, 1.0)
    return np.sqrt(-2 * np.log(resultant))


def normalize_amplitude(test, baseline, noise_floor):
    mean = np.mean(baseline, axis=0)
    std = np.std(baseline, axis=0, ddof=1)
    effective_std = np.maximum(std, noise_floor)
    return (test - mean) / effective_std, mean, std


def normalize_phase(test, baseline, noise_floor):
    mean = circular_mean(baseline)
    std = circular_std(baseline)
    effective_std = np.maximum(std, noise_floor)
    residual = phase_difference(mean, test)
    return residual / effective_std, mean, std


# =====================================================
# SIMULATED DATA
# =====================================================

def run_demo(threshold, trials, seed):

    rng = np.random.default_rng(seed)

    receivers = 3
    frequencies = 4

    labels = ["F1", "F2", "F3", "F4"]

    reference_amplitude = np.ones((receivers, frequencies))
    reference_phase = np.zeros((receivers, frequencies))

    baseline_amplitudes = (
        reference_amplitude[None, :, :]
        + rng.normal(0, 0.01, (trials, receivers, frequencies))
    )

    baseline_phases = (
        reference_phase[None, :, :]
        + rng.normal(
            0, np.deg2rad(1),
            (trials, receivers, frequencies)
        )
    )

    baseline_dL = amplitude_change_db(
        reference_amplitude[None, :, :],
        baseline_amplitudes
    )

    baseline_dphi = phase_difference(
        reference_phase[None, :, :],
        baseline_phases
    )

    test_amplitudes = reference_amplitude.copy()
    test_phases = reference_phase.copy()

    # Simulated deviation: Receiver 2, F2
    test_amplitudes[1, 1] = 0.90
    test_phases[1, 1] = np.deg2rad(8)

    test_dL = amplitude_change_db(
        reference_amplitude,
        test_amplitudes
    )

    test_dphi = phase_difference(
        reference_phase,
        test_phases
    )

    z_amp, _, _ = normalize_amplitude(
        test_dL, baseline_dL, 0.001
    )

    z_phase, _, _ = normalize_phase(
        test_dphi, baseline_dphi, np.deg2rad(0.01)
    )

    D = 0.5 * z_amp + 0.5 * z_phase

    flags = (
        (np.abs(z_amp) >= threshold)
        | (np.abs(z_phase) >= threshold)
    )

    rows = []

    for r in range(receivers):
        for f in range(frequencies):

            rows.append({
                "Receiver": f"R{r+1}",
                "Frequency channel": labels[f],
                "Amplitude change (dB)": round(float(test_dL[r, f]), 4),
                "Phase change (°)": round(float(np.rad2deg(test_dphi[r, f])), 3),
                "Amplitude Z": round(float(z_amp[r, f]), 3),
                "Phase Z": round(float(z_phase[r, f]), 3),
                "Combined D": round(float(D[r, f]), 3),
                "Deviation detected": bool(flags[r, f])
            })

    return pd.DataFrame(rows), z_amp, z_phase, flags


# =====================================================
# DASHBOARD NAVIGATION
# =====================================================

st.sidebar.title("CAPT")
st.sidebar.caption("Biomedical Engineering Research")

section = st.sidebar.radio(
    "RESEARCH NAVIGATION",
    [
        "Overview",
        "Change Detection",
        "Spatial Reconstruction",
        "Experimental Data",
        "Documentation"
    ]
)

st.sidebar.divider()
st.sidebar.caption("Research prototype")
st.sidebar.caption("Artificial phantom only")

# =====================================================
# OVERVIEW
# =====================================================

st.title("CAPT")
st.caption("COMPUTATIONAL ACOUSTIC PHANTOM TOMOGRAPHY")
st.divider()

if section == "Overview":

    st.subheader("Research Overview")

    st.write("""
    CAPT investigates whether acoustic signals transmitted
    through an artificial skull-mimicking phantom can
    identify measurable changes associated with simulated
    internal inclusions.
    """)

    st.warning(
        "CAPT is an experimental research prototype. "
        "It is not a medical diagnostic or head-injury "
        "assessment device."
    )

    c1, c2, c3 = st.columns(3)

    c1.metric("Transmitter", "1")
    c2.metric("Receivers", "3")
    c3.metric("Development stage", "1")

    st.subheader("Research objectives")

    st.write("01 — Acoustic signal measurement")
    st.write("02 — Differential acoustic analysis")
    st.write("03 — Change detection")
    st.write("04 — Spatial reconstruction")


# =====================================================
# CHANGE DETECTION
# =====================================================

elif section == "Change Detection":

    st.subheader("Acoustic Change Detection")

    st.info(
        "DEMO MODE: All measurements are simulated, "
        "not obtained from physical hardware."
    )

    threshold = st.sidebar.slider(
        "Detection threshold",
        min_value=1.0,
        max_value=5.0,
        value=3.0,
        step=0.5
    )

    trials = st.sidebar.number_input(
        "Baseline trials",
        min_value=10,
        max_value=500,
        value=50,
        step=10
    )

    seed = st.sidebar.number_input(
        "Simulation seed",
        min_value=0,
        value=42
    )

    report, z_amp, z_phase, flags = run_demo(
        threshold, trials, seed
    )

    detected = bool(np.any(flags))

    if detected:
        st.warning("Notable simulated acoustic deviation detected.")
    else:
        st.success("No simulated deviation exceeded the threshold.")

    a, b, c = st.columns(3)

    a.metric("Receivers", "3")
    b.metric("Frequency channels", "4")
    c.metric("Flagged measurements", int(np.sum(flags)))

    st.subheader("Measurement report")

    st.dataframe(
        report,
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Differential acoustic signature")

    col1, col2 = st.columns(2)

    with col1:

        fig, ax = plt.subplots(figsize=(6, 4))

        im = ax.imshow(
            z_amp,
            cmap="coolwarm",
            vmin=-5,
            vmax=5,
            aspect="auto"
        )

        ax.set_title("Normalized Amplitude")
        ax.set_xlabel("Frequency channel")
        ax.set_ylabel("Receiver")
        ax.set_xticks(range(4), ["F1", "F2", "F3", "F4"])
        ax.set_yticks(range(3), ["R1", "R2", "R3"])

        fig.colorbar(im, ax=ax)
        st.pyplot(fig)
        plt.close(fig)

    with col2:

        fig, ax = plt.subplots(figsize=(6, 4))

        im = ax.imshow(
            z_phase,
            cmap="coolwarm",
            vmin=-5,
            vmax=5,
            aspect="auto"
        )

        ax.set_title("Normalized Phase")
        ax.set_xlabel("Frequency channel")
        ax.set_ylabel("Receiver")
        ax.set_xticks(range(4), ["F1", "F2", "F3", "F4"])
        ax.set_yticks(range(3), ["R1", "R2", "R3"])

        fig.colorbar(im, ax=ax)
        st.pyplot(fig)
        plt.close(fig)

    st.download_button(
        "Download measurement report",
        data=report.to_csv(index=False),
        file_name="capt_demo_report.csv",
        mime="text/csv"
    )


# =====================================================
# SPATIAL RECONSTRUCTION
# =====================================================

elif section == "Spatial Reconstruction":

    st.subheader("Spatial Reconstruction")

    st.info(
        "This module is awaiting validation of the "
        "original CAPT sensitivity matrix and measurement "
        "vector definitions."
    )

    st.write("No spatial localization is currently calculated.")


# =====================================================
# EXPERIMENTAL DATA
# =====================================================

elif section == "Experimental Data":

    st.subheader("Experimental Data Management")

    uploaded = st.file_uploader(
        "Upload a measurement CSV",
        type=["csv"]
    )

    if uploaded is not None:

        data = pd.read_csv(uploaded)

        st.write("Uploaded data preview")

        st.dataframe(data, use_container_width=True)

        st.info(
            "Uploaded data is currently previewed only. "
            "It has not yet been validated or processed "
            "by the CAPT detection engine."
        )


# =====================================================
# DOCUMENTATION
# =====================================================

elif section == "Documentation":

    st.subheader("CAPT Research Documentation")

    st.markdown("""
    ### Original mathematical methodology

    **Relative amplitude**

    R_A = A1 / A0

    **Amplitude change**

    ΔL = 20 log10(A1 / A0)

    **Phase difference**

    Δφ = wrap(φ1 - φ0)

    **Amplitude normalization**

    z_A = (ΔL - μ_A) / σ_A

    **Phase normalization**

    z_φ = (Δφ - μ_φ) / σ_φ

    **Combined feature**

    D = w_A z_A + w_φ z_φ

    ### Research limitations

    - Artificial phantom experiments only.
    - Simulated data in the current demonstration.
    - Detection thresholds are not experimentally validated.
    - Spatial reconstruction is not implemented.
    - No clinical diagnostic capability.
    """)

st.divider()

st.caption(
    "CAPT | Independent Biomedical Engineering Research | "
    "Experimental prototype"
)
