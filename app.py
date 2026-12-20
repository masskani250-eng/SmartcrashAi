import streamlit as st
import pandas as pd
import time
import uuid
import io
import json
import sqlite3
from pathlib import Path

try:
    from streamlit_geolocation import streamlit_geolocation
except ImportError:
    streamlit_geolocation = None

from datetime import datetime, timezone

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, landscape
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle
)
from reportlab.lib.styles import getSampleStyleSheet

from src.crash_detection_v2 import CrashDetectionV2
from src.incident_engine import IncidentEngine


# ==================================================
# 1. APPLICATION CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="SmartCrash AI",
    page_icon="SC",
    layout="wide"
)

# ==================================================
# SMARTCRASH AI - PREMIUM COMMAND CENTER UI
# ==================================================

st.markdown("""
<style>

/* Main application background */
.stApp {
    background: linear-gradient(145deg, #0b1220 0%, #111c2d 55%, #101827 100%);
    color: #f1f5f9;
}

/* Main content width and spacing */
.block-container {
    max-width: 1500px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

/* Main headings */
h1 {
    color: #ffffff !important;
    font-size: 2.8rem !important;
    font-weight: 800 !important;
    letter-spacing: -1px;
}

h2, h3 {
    color: #e5edf7 !important;
    font-weight: 700 !important;
}

/* Paragraphs and captions */
p, label {
    color: #cbd5e1;
}

.stCaption {
    color: #94a3b8 !important;
}

/* Metric cards */
div[data-testid="stMetric"] {
    background: linear-gradient(145deg, #1b2a40, #172235);
    border: 1px solid #30435d;
    border-radius: 14px;
    padding: 18px;
    box-shadow: 0 5px 18px rgba(0,0,0,0.22);
}

div[data-testid="stMetricLabel"] {
    color: #9fb2ca !important;
}

div[data-testid="stMetricValue"] {
    color: #ffffff !important;
    font-weight: 800;
}

/* Buttons */
.stButton > button,
.stDownloadButton > button {
    background: linear-gradient(100deg, #e33d48, #b92335);
    color: white !important;
    border: none;
    border-radius: 10px;
    padding: 0.65rem 1.1rem;
    font-weight: 700;
    transition: all 0.2s ease;
}

.stButton > button:hover,
.stDownloadButton > button:hover {
    background: linear-gradient(100deg, #ff5360, #d92d42);
    border: 1px solid #ff7780;
    transform: translateY(-2px);
}

/* Input fields */
div[data-baseweb="select"] > div,
div[data-baseweb="input"] > div {
    background-color: #1b2a40;
    border-color: #40536c;
    border-radius: 9px;
}

input, textarea {
    color: #ffffff !important;
}

/* Information and status messages */
div[data-testid="stAlert"] {
    border-radius: 12px;
    border-width: 1px;
}

/* Tables */
div[data-testid="stDataFrame"] {
    border: 1px solid #30435d;
    border-radius: 12px;
    overflow: hidden;
}

/* Progress bar */
div[data-testid="stProgressBar"] > div > div {
    background: linear-gradient(90deg, #e33d48, #ff8b45);
}

/* Section separators */
hr {
    border-color: #30435d;
    margin-top: 1.8rem;
    margin-bottom: 1.8rem;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: #0b1422;
    border-right: 1px solid #26374d;
}

/* Expanders */
div[data-testid="stExpander"] {
    background: #172438;
    border: 1px solid #30435d;
    border-radius: 12px;
}

/* Data and JSON panels */
div[data-testid="stJson"] {
    background: #152237;
    border-radius: 10px;
    padding: 10px;
}

/* Footer */
footer {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)

# PREMIUM SMARTCRASH AI HEADER

st.markdown("""
<div style="background:linear-gradient(110deg,#17263c,#202e43);
border:1px solid #344861;border-radius:18px;padding:28px 32px;
margin-bottom:22px;box-shadow:0 12px 35px rgba(0,0,0,.25);">

<div style="display:flex;justify-content:space-between;
align-items:center;flex-wrap:wrap;gap:15px;">

<div>
<div style="color:#f05a62;font-size:12px;font-weight:800;
letter-spacing:3px;margin-bottom:10px;">
INTELLIGENT VEHICLE SAFETY SYSTEM
</div>

<div style="color:#ffffff;font-size:38px;font-weight:850;">
SMARTCRASH <span style="color:#ef515b;">AI</span>
</div>

<div style="color:#aebed1;font-size:15px;margin-top:9px;">
Vehicle Accident Detection &amp; Emergency Response
</div>
</div>

<div style="background:#173d35;border:1px solid #267b60;
color:#6ee7b7;border-radius:12px;padding:13px 19px;
font-weight:750;font-size:13px;">
● SYSTEM ONLINE
</div>

</div>
</div>

<div style="background:#392d1c;border-left:4px solid #e8a63c;
border-radius:9px;padding:13px 17px;color:#f4d8a4;
font-size:13px;margin-bottom:20px;">
DEMONSTRATION MODE | Sensor readings, GPS, occupant observations
and emergency communication are simulated. No real emergency
services are contacted.
</div>
""", unsafe_allow_html=True)

# ==================================================
# 2. LOAD MODEL AND INCIDENT ENGINE
# ==================================================

@st.cache_resource
def load_crash_model():
    return CrashDetectionV2()


try:
    crash_model = load_crash_model()
    st.success("Crash Detection V2 model loaded successfully.")
except Exception as error:
    st.error(f"Crash model loading failed: {error}")
    st.stop()

engine = IncidentEngine()

# Persist acknowledgement metadata in the existing SQLite incident database.
DB_PATH = Path(__file__).resolve().parent / "data" / "incidents" / "smartcrash.db"

def ensure_acknowledgement_columns():
    """Add acknowledgement fields without changing existing incident records."""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(DB_PATH) as connection:
        columns = {row[1] for row in connection.execute("PRAGMA table_info(incidents)")}
        if not columns:
            return
        if "acknowledgement_status" not in columns:
            connection.execute(
                "ALTER TABLE incidents ADD COLUMN acknowledgement_status TEXT DEFAULT 'pending'"
            )
        if "acknowledged_at_utc" not in columns:
            connection.execute(
                "ALTER TABLE incidents ADD COLUMN acknowledged_at_utc TEXT"
            )

def save_acknowledgement(incident_id):
    """Save acknowledgement against the matching incident ID."""
    acknowledged_at = datetime.now(timezone.utc).isoformat()
    with sqlite3.connect(DB_PATH) as connection:
        cursor = connection.execute(
            "UPDATE incidents SET acknowledgement_status = ?, acknowledged_at_utc = ? WHERE incident_id = ?",
            ("acknowledged", acknowledged_at, incident_id),
        )
        if cursor.rowcount != 1:
            raise ValueError("The incident was not found in the SQLite database.")
    return acknowledged_at

try:
    ensure_acknowledgement_columns()
except Exception as error:
    st.warning(f"Acknowledgement database setup issue: {error}")


# ==================================================
# 3. SESSION STATE
# ==================================================

defaults = {
    "prediction": None,
    "scenario": None,
    "countdown": False,
    "deadline": None,
    "incident_id": None,
    "alert": None,
    "alert_acknowledged": False,
    "cancelled": False,
    "database_saved": False,
    "occupant_result": None,
    "impact_result": None
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value

# Browser location request. Coordinates are used only after the user grants permission.
if "browser_location" not in st.session_state:
    st.session_state.browser_location = None

if streamlit_geolocation is not None:
    try:
        browser_location = streamlit_geolocation()
        if isinstance(browser_location, dict):
            lat = browser_location.get("latitude")
            lon = browser_location.get("longitude")
            if lat is not None and lon is not None:
                st.session_state.browser_location = {
                    "latitude": float(lat),
                    "longitude": float(lon),
                    "accuracy": browser_location.get("accuracy")
                }
    except Exception:
        pass


# ==================================================
# 4. SENSOR FEATURE GENERATION
# ==================================================

def make_features(scenario, vehicle_size):
    """
    Build model inputs for the three demonstration scenarios.

    Near Miss uses a real, representative row from the processed VZCrash
    near-miss class when the dataset file is available. This avoids inventing
    an arbitrary sensor profile that may be outside the model's training
    distribution. The model prediction is still used unchanged.
    """

    if scenario == "Near Miss":
        dataset_path = (
            Path(__file__).resolve().parent
            / "data" / "processed" / "crash_features_v2.csv"
        )

        if dataset_path.exists():
            dataset = pd.read_csv(dataset_path)
            if "label" not in dataset.columns:
                raise ValueError(
                    "The processed dataset does not contain the 'label' column."
                )

            near_miss_rows = dataset[dataset["label"] == 1].copy()
            if near_miss_rows.empty:
                raise ValueError(
                    "No near-miss (label 1) examples were found in the dataset."
                )

            numeric_columns = [
                f"{prefix}_{axis}_{stat}"
                for prefix in ("acc", "gyro")
                for axis in ("x", "y", "z")
                for stat in ("mean", "std", "min", "max")
            ] + [
                "speed_mean", "speed_std", "speed_min", "speed_max",
                "acc_magnitude_mean", "gyro_magnitude_mean",
                "acc_variability", "gyro_variability"
            ]
            numeric_columns = [
                column for column in numeric_columns
                if column in near_miss_rows.columns
            ]

            if not numeric_columns:
                raise ValueError(
                    "No expected sensor feature columns were found in the dataset."
                )

            numeric_data = near_miss_rows[numeric_columns].apply(
                pd.to_numeric, errors="coerce"
            )
            medians = numeric_data.median()
            scales = numeric_data.std().replace(0, 1).fillna(1)
            distances = (
                (numeric_data - medians).div(scales)
                .pow(2).sum(axis=1, skipna=True)
            )
            selected_index = distances.idxmin()
            selected_row = near_miss_rows.loc[selected_index]

            features = {
                column: selected_row[column]
                for column in numeric_columns
                if pd.notna(selected_row[column])
            }

            gyro_is_hd_value = selected_row.get("gyro_is_hd", False)
            features["gyro_is_hd"] = (
                bool(gyro_is_hd_value) if pd.notna(gyro_is_hd_value) else False
            )
            features["vehiclesize"] = vehicle_size
            return features

        # Fallback only if the processed dataset is unavailable.
        st.warning(
            "Near-miss dataset not found. Using a fallback demonstration "
            "profile; its classification is not guaranteed."
        )
        acc_std, acc_min, acc_max = 0.8, -2.0, 2.0
        gyro_std, gyro_min, gyro_max = 0.5, -1.2, 1.2
        speed_mean, speed_std, speed_min, speed_max = 35.0, 8.0, 15.0, 50.0

    elif scenario == "Normal Driving":
        acc_std, acc_min, acc_max = 0.10, -0.30, 0.30
        gyro_std, gyro_min, gyro_max = 0.05, -0.15, 0.15
        speed_mean, speed_std, speed_min, speed_max = 40.0, 3.0, 34.0, 46.0

    else:
        acc_std, acc_min, acc_max = 4.0, -12.0, 12.0
        gyro_std, gyro_min, gyro_max = 2.0, -6.0, 6.0
        speed_mean, speed_std, speed_min, speed_max = 30.0, 15.0, 0.0, 60.0

    features = {}

    for axis in ["x", "y", "z"]:
        features[f"acc_{axis}_mean"] = 0.02
        features[f"acc_{axis}_std"] = acc_std
        features[f"acc_{axis}_min"] = acc_min
        features[f"acc_{axis}_max"] = acc_max

        features[f"gyro_{axis}_mean"] = 0.01
        features[f"gyro_{axis}_std"] = gyro_std
        features[f"gyro_{axis}_min"] = gyro_min
        features[f"gyro_{axis}_max"] = gyro_max

    features["speed_mean"] = speed_mean
    features["speed_std"] = speed_std
    features["speed_min"] = speed_min
    features["speed_max"] = speed_max
    features["gyro_is_hd"] = False
    features["vehiclesize"] = vehicle_size

    features["acc_magnitude_mean"] = (
        features["acc_x_mean"] ** 2
        + features["acc_y_mean"] ** 2
        + features["acc_z_mean"] ** 2
    ) ** 0.5

    features["gyro_magnitude_mean"] = (
        features["gyro_x_mean"] ** 2
        + features["gyro_y_mean"] ** 2
        + features["gyro_z_mean"] ** 2
    ) ** 0.5

    features["acc_variability"] = (
        features["acc_x_std"] ** 2
        + features["acc_y_std"] ** 2
        + features["acc_z_std"] ** 2
    ) ** 0.5

    features["gyro_variability"] = (
        features["gyro_x_std"] ** 2
        + features["gyro_y_std"] ** 2
        + features["gyro_z_std"] ** 2
    ) ** 0.5

    return features


# ==================================================
# 5. VEHICLE SENSOR SIMULATION - COMMAND CENTER UI
# ==================================================

st.markdown("""
<div style="margin-top:25px;margin-bottom:18px;">
    <div style="color:#ef5963;font-size:12px;
    font-weight:800;letter-spacing:2px;">
        LIVE SIMULATION ENVIRONMENT
    </div>
    <div style="color:white;font-size:27px;font-weight:800;
    margin-top:5px;">
        Vehicle Monitoring Center
    </div>
    <div style="color:#91a4ba;font-size:14px;margin-top:5px;">
        Configure a demonstration scenario and analyse vehicle behaviour.
    </div>
</div>
""", unsafe_allow_html=True)

# Three visual monitoring cards

card1, card2, card3 = st.columns(3)

with card1:
    st.markdown("""
    <div style="background:#192a40;border:1px solid #344b65;
    border-radius:14px;padding:19px;min-height:125px;">
        <div style="color:#94a9c1;font-size:12px;font-weight:700;">
            ACCELEROMETER
        </div>
        <div style="color:white;font-size:23px;font-weight:800;
        margin-top:12px;">3 AXES</div>
        <div style="color:#efaa63;font-size:12px;margin-top:7px;">
            Impact and motion features
        </div>
    </div>
    """, unsafe_allow_html=True)

with card2:
    st.markdown("""
    <div style="background:#192a40;border:1px solid #344b65;
    border-radius:14px;padding:19px;min-height:125px;">
        <div style="color:#94a9c1;font-size:12px;font-weight:700;">
            GYROSCOPE
        </div>
        <div style="color:white;font-size:23px;font-weight:800;
        margin-top:12px;">3 AXES</div>
        <div style="color:#65b9f1;font-size:12px;margin-top:7px;">
            Rotational movement features
        </div>
    </div>
    """, unsafe_allow_html=True)

with card3:
    st.markdown("""
    <div style="background:#192a40;border:1px solid #344b65;
    border-radius:14px;padding:19px;min-height:125px;">
        <div style="color:#94a9c1;font-size:12px;font-weight:700;">
            GPS SPEED
        </div>
        <div style="color:white;font-size:23px;font-weight:800;
        margin-top:12px;">ENABLED</div>
        <div style="color:#65d6aa;font-size:12px;margin-top:7px;">
            Simulated speed features
        </div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("""
<div style="background:#172438;border:1px solid #344861;
border-radius:14px;padding:20px;margin-top:22px;margin-bottom:15px;">
    <div style="color:white;font-size:17px;font-weight:750;">
        Simulation Configuration
    </div>
    <div style="color:#9aacc1;font-size:13px;margin-top:5px;">
        Select the vehicle conditions for machine-learning analysis.
    </div>
</div>
""", unsafe_allow_html=True)

control1, control2 = st.columns(2)

with control1:
    scenario = st.selectbox(
        "Driving scenario",
        ["Normal Driving", "Near Miss", "Possible Collision"],
        key="command_scenario"
    )

with control2:
    vehicle_size = st.selectbox(
        "Vehicle category",
        ["Heavy", "Light", "Medium", "Unknown"],
        key="command_vehicle_size"
    )

st.markdown("""
<div style="color:#91a4ba;font-size:12px;margin-top:8px;">
    MODEL INPUT: Dataset replay for Near Miss; synthetic profiles for other scenarios | V2 experimental model
</div>
""", unsafe_allow_html=True)

analyse_col, status_col = st.columns([1, 2])

with analyse_col:
    analyse_clicked = st.button(
        "ANALYSE VEHICLE DATA",
        type="primary",
        width="stretch"
    )

with status_col:
    st.caption("Machine-learning analysis is initiated when you press the button.")

if analyse_clicked:

    sensor_features = make_features(scenario, vehicle_size)

    try:
        result = crash_model.predict(sensor_features)

        st.session_state.prediction = result
        st.session_state.scenario = scenario

        st.session_state.countdown = False
        st.session_state.deadline = None
        st.session_state.incident_id = None
        st.session_state.alert = None
        st.session_state.alert_acknowledged = False
        st.session_state.cancelled = False
        st.session_state.database_saved = False

        st.session_state.impact_result = None
        st.session_state.occupant_result = None

        st.rerun()

    except Exception as error:
        st.error(f"Crash prediction failed: {error}")
# ==================================================
# 6. CRASH DETECTION RESULTS
# ==================================================

result = st.session_state.prediction

if result is not None:

    st.divider()
    st.header("2. Crash Detection Results")

    st.write(
        f"Demonstration scenario: **{st.session_state.scenario}**"
    )

    st.metric(
        "ML Model Prediction",
        result["prediction"]
    )

    probability_data = pd.DataFrame({
        "Class": list(result["probabilities"].keys()),
        "Probability": list(result["probabilities"].values())
    })

    st.subheader("Model Probabilities")

    st.dataframe(
        probability_data,
        hide_index=True,
        width="stretch"
    )

    st.caption(
        f"Model version: {result['model_version']} | "
        f"Status: {result['status']}"
    )

    if result["prediction"] == "CRASH":

        st.error("Possible collision detected!")

        if (
            not st.session_state.countdown
            and st.session_state.incident_id is None
            and st.session_state.alert is None
            and not st.session_state.cancelled
        ):
            st.session_state.countdown = True
            st.session_state.deadline = time.time() + 10
            st.session_state.incident_id = str(uuid.uuid4())

            st.rerun()

    elif result["prediction"] == "NEAR MISS":

        st.warning(
            "Near miss predicted. No emergency countdown started."
        )

    else:

        st.success(
            "Normal driving predicted. No emergency countdown started."
        )


# ==================================================
# 7. AUTOMATIC EMERGENCY COUNTDOWN
# ==================================================

if st.session_state.countdown:

    st.divider()
    st.header("3. Emergency Cancellation Countdown")

    @st.fragment(run_every="1s")
    def countdown_panel():

        remaining = max(
            0,
            int(st.session_state.deadline - time.time()) + 1
        )

        if remaining > 0:

            st.error(
                f"Emergency notification in {remaining} seconds"
            )

            st.progress((10 - remaining) / 10)

            if st.button(
                "CANCEL EMERGENCY ALERT",
                type="primary",
                width="stretch"
            ):
                st.session_state.countdown = False
                st.session_state.deadline = None
                st.session_state.incident_id = None
                st.session_state.cancelled = True

                st.rerun()

        else:

            st.session_state.countdown = False

            location = st.session_state.get("browser_location")
            if location:
                latitude = location["latitude"]
                longitude = location["longitude"]
                location_source = "browser-provided location"
            else:
                latitude = 13.0827
                longitude = 80.2708
                location_source = "simulated Chennai coordinates"

            alert = {
                "incident_id": st.session_state.incident_id,
                "timestamp_utc": datetime.now(
                    timezone.utc
                ).isoformat(),
                "status": "SIMULATED ALERT",
                "message": (
                    "Possible vehicle collision detected. "
                    "Emergency assistance requested."
                ),
                "latitude": latitude,
                "longitude": longitude,
                "location_source": location_source
            }

            st.session_state.alert = alert

            try:
                engine.create_incident(
                    crash_prediction="crash",
                    crash_probabilities=result["probabilities"],
                    gps_latitude=latitude,
                    gps_longitude=longitude,
                    acceleration_magnitude_g=7.5,
                    incident_id=st.session_state.incident_id
                )

                st.session_state.database_saved = True

            except Exception as error:
                st.session_state.database_saved = False
                st.session_state.database_error = str(error)

            st.session_state.deadline = None

            st.rerun()

    countdown_panel()


# ==================================================
# 8. CANCELLATION RESULT
# ==================================================

if st.session_state.cancelled:

    st.divider()

    st.success(
        "Emergency countdown cancelled. "
        "No notification was generated."
    )


# ==================================================
# 9. EMERGENCY NOTIFICATION
# ==================================================

if st.session_state.alert is not None:

    st.divider()
    st.header("4. Emergency Notification")

    st.success("SIMULATED EMERGENCY NOTIFICATION GENERATED")

    # Demonstration-only control-room acknowledgement workflow.
    if st.session_state.alert_acknowledged:
        st.success("INCIDENT ACKNOWLEDGED by the demonstration control room.")
        st.caption("Incident workflow: Detected → Alert Generated → Acknowledged")
    else:
        st.warning("Incident status: Awaiting acknowledgement")
        st.caption("Incident workflow: Detected → Alert Generated → Awaiting acknowledgement")
        if st.button("ACKNOWLEDGE INCIDENT", key="acknowledge_incident", type="primary", width="stretch"):
            try:
                acknowledged_at = save_acknowledgement(
                    st.session_state.alert["incident_id"]
                )
                st.session_state.alert_acknowledged = True
                st.session_state.alert["acknowledgement_status"] = "acknowledged"
                st.session_state.alert["acknowledged_at_utc"] = acknowledged_at
                st.rerun()
            except Exception as error:
                st.error(f"Could not save acknowledgement: {error}")

    st.json(st.session_state.alert)

    if st.session_state.database_saved:

        st.success(
            "Incident successfully saved in the SQLite database."
        )

    else:

        st.warning("Incident could not be saved in the database.")

        if "database_error" in st.session_state:
            st.code(st.session_state.database_error)

    st.warning(
        "No real emergency department, phone number or SMS service "
        "was contacted. Location source: "
        + st.session_state.alert.get("location_source", "unknown")
        + ". Browser-provided coordinates are not verified emergency-grade positioning."
    )


# ==================================================
# 10. IMPACT SEVERITY ASSESSMENT
# ==================================================

st.divider()
st.header("5. Impact Severity Assessment")

st.info(
    "Experimental sensor-based impact indicator. "
    "This is not a medical or injury prediction."
)

impact_input = st.number_input(
    "Simulated acceleration magnitude (g)",
    min_value=0.0,
    max_value=30.0,
    value=7.5,
    step=0.5
)

if st.button("Assess Impact Severity"):

    try:
        impact_result = engine.severity_assessor.assess_impact(
            impact_input
        )

        st.session_state.impact_result = impact_result

    except Exception as error:
        st.error(f"Impact assessment failed: {error}")


if st.session_state.impact_result is not None:

    impact = st.session_state.impact_result

    st.metric(
        "Experimental Impact Indicator",
        impact["impact_level"].upper()
    )

    st.write(
        f"Input acceleration: {impact['impact_value_g']} g"
    )

    st.caption(
        "Thresholds are experimental demonstration values and "
        "are not validated crash or injury thresholds."
    )


# ==================================================
# 11. OCCUPANT MONITORING
# ==================================================

st.divider()
st.header("6. Occupant Monitoring")

st.info(
    "Occupant monitoring is simulated using manual inputs. "
    "No live camera detection is performed."
)

person_detected = st.selectbox(
    "Is an occupant detected?",
    ["Yes", "No"],
    key="person_input"
)

movement_detected = st.selectbox(
    "Is occupant movement observed?",
    ["Yes", "No"],
    key="movement_input"
)

motionless_duration = st.slider(
    "Duration without observed movement (seconds)",
    min_value=0,
    max_value=120,
    value=0
)

if st.button("Assess Occupant Status"):

    try:
        occupant_result = engine.occupant_monitor.assess_occupant(
            person_detected=(person_detected == "Yes"),
            movement_detected=(movement_detected == "Yes"),
            motionless_duration_seconds=motionless_duration
        )

        st.session_state.occupant_result = occupant_result

    except Exception as error:
        st.error(f"Occupant assessment failed: {error}")


if st.session_state.occupant_result is not None:

    occupant = st.session_state.occupant_result
    status = occupant["occupant_status"]

    st.subheader("Occupant Assessment Result")

    if status == "person_not_detected":
        st.warning("No occupant detected.")

    elif status == "movement_detected":
        st.success("Occupant movement observed.")

    elif status == "prolonged_motionlessness":
        st.error("Prolonged motionlessness observed.")

    else:
        st.warning("No movement observed for less than 30 seconds.")

    st.json(occupant)

    st.caption(
        "Motionlessness cannot establish unconsciousness or "
        "a medical condition."
    )


# ==================================================
# 12. SAVED INCIDENT HISTORY
# ==================================================

st.divider()
st.header("7. Saved Incident History")

try:

    incidents = engine.get_saved_incidents()

    st.metric(
        "Total Saved Incidents",
        len(incidents)
    )

    if incidents:

        rows = []

        for item in incidents:

            gps = item.get("gps") or {}
            impact = item.get("impact_assessment") or {}
            occupant = item.get("occupant_assessment") or {}

            rows.append({
                "Incident ID": item["incident_id"][:8],
                "Timestamp": item["timestamp_utc"],
                "Crash Prediction": item["crash_prediction"],
                "Impact Indicator": impact.get(
                    "impact_level", "Unknown"
                ),
                "Occupant Status": occupant.get(
                    "occupant_status", "Unknown"
                ),
                "Latitude": gps.get("latitude"),
                "Longitude": gps.get("longitude")
            })

        st.dataframe(
            pd.DataFrame(rows),
            width="stretch",
            hide_index=True
        )

    else:
        st.info("No saved incidents found.")

except Exception as error:
    st.error(f"Incident history error: {error}")


# ==================================================
# 13. ANALYTICS DASHBOARD
# ==================================================

st.divider()
st.header("8. SmartCrash AI Analytics Dashboard")

try:

    analytics_incidents = engine.get_saved_incidents()

    if analytics_incidents:

        analytics_rows = []

        for item in analytics_incidents:

            impact = item.get("impact_assessment") or {}

            analytics_rows.append({
                "Incident ID": item.get("incident_id", ""),
                "Timestamp": item.get("timestamp_utc", ""),
                "Crash Prediction": str(
                    item.get("crash_prediction", "Unknown")
                ).upper(),
                "Impact Level": str(
                    impact.get("impact_level", "Unknown")
                ).upper()
            })

        analytics_df = pd.DataFrame(analytics_rows)

        # SUMMARY METRICS

        total = len(analytics_df)

        crash_count = (
            analytics_df["Crash Prediction"] == "CRASH"
        ).sum()

        near_miss_count = (
            analytics_df["Crash Prediction"] == "NEAR_MISS"
        ).sum()

        normal_count = (
            analytics_df["Crash Prediction"] == "NORMAL_DRIVING"
        ).sum()

        col1, col2, col3, col4 = st.columns(4)

        col1.metric("Total Incidents", total)
        col2.metric("Crash Records", int(crash_count))
        col3.metric("Near Miss Records", int(near_miss_count))
        col4.metric("Normal Driving Records", int(normal_count))

        # CRASH PREDICTION CHART

        st.subheader("Crash Prediction Distribution")

        prediction_chart = (
            analytics_df["Crash Prediction"]
            .value_counts()
            .rename_axis("Prediction")
            .to_frame("Number of Records")
        )

        st.bar_chart(prediction_chart)

        # IMPACT DISTRIBUTION

        st.subheader("Impact Indicator Distribution")

        impact_chart = (
            analytics_df["Impact Level"]
            .value_counts()
            .rename_axis("Impact Level")
            .to_frame("Number of Records")
        )

        st.bar_chart(impact_chart)

        # DAILY INCIDENT TREND

        st.subheader("Daily Incident Trend")

        analytics_df["Date"] = pd.to_datetime(
            analytics_df["Timestamp"],
            errors="coerce",
            utc=True
        ).dt.date

        daily_chart = (
            analytics_df.dropna(subset=["Date"])
            .groupby("Date")
            .size()
            .to_frame("Incidents")
        )

        if not daily_chart.empty:
            st.line_chart(daily_chart)
        else:
            st.info("No valid incident dates are available.")

        st.caption(
            "Charts are generated from saved prototype incident records. "
            "They do not represent real-world accident statistics."
        )

    else:

        st.info(
            "No saved incidents available for analytics yet."
        )

except Exception as error:

    st.error(
        f"Analytics dashboard error: {error}"
    )


# ==================================================
# 14. DOWNLOADABLE INCIDENT REPORTS
# ==================================================

st.divider()
st.header("9. Download Incident Reports")

try:

    report_incidents = engine.get_saved_incidents()

    if report_incidents:

        report_rows = []

        for item in report_incidents:

            gps = item.get("gps") or {}
            impact = item.get("impact_assessment") or {}
            occupant = item.get("occupant_assessment") or {}
            probabilities = item.get("crash_probabilities") or {}

            report_rows.append({
                "Incident ID": item.get("incident_id", ""),
                "Timestamp UTC": item.get("timestamp_utc", ""),
                "Crash Prediction": item.get("crash_prediction", ""),
                "Crash Probabilities": json.dumps(probabilities),
                "Impact Level": impact.get("impact_level", "Unknown"),
                "Impact Value (g)": impact.get("impact_value_g", ""),
                "Occupant Status": occupant.get("occupant_status", "Unknown"),
                "GPS Latitude": gps.get("latitude", ""),
                "GPS Longitude": gps.get("longitude", ""),
                "System Mode": item.get(
                    "system_mode", "Prototype simulation"
                )
            })

        report_df = pd.DataFrame(report_rows)

        # CREATE EXCEL REPORT

        excel_buffer = io.BytesIO()

        with pd.ExcelWriter(
            excel_buffer,
            engine="openpyxl"
        ) as writer:

            report_df.to_excel(
                writer,
                index=False,
                sheet_name="Incident Reports"
            )

        excel_buffer.seek(0)

        # CREATE PDF REPORT

        pdf_buffer = io.BytesIO()

        pdf = SimpleDocTemplate(
            pdf_buffer,
            pagesize=landscape(A4)
        )

        styles = getSampleStyleSheet()
        story = []

        story.append(
            Paragraph(
                "SmartCrash AI - Incident Report",
                styles["Title"]
            )
        )

        story.append(Spacer(1, 15))

        story.append(
            Paragraph(
                "Software-only hackathon prototype. "
                "Sensor data and emergency communication are simulated. GPS may be browser-provided or simulated; see each incident's coordinates.",
                styles["Normal"]
            )
        )

        story.append(Spacer(1, 15))

        story.append(
            Paragraph(
                f"Total incidents: {len(report_rows)}",
                styles["Heading2"]
            )
        )

        story.append(Spacer(1, 10))

        for index, record in enumerate(report_rows, start=1):

            story.append(
                Paragraph(
                    f"Incident {index}: {record['Incident ID']}",
                    styles["Heading2"]
                )
            )

            details = [
                ["Field", "Recorded Information"],
                ["Timestamp UTC", str(record["Timestamp UTC"])],
                ["Crash Prediction", str(record["Crash Prediction"])],
                ["Crash Probabilities", str(record["Crash Probabilities"])],
                ["Impact Level", str(record["Impact Level"])],
                ["Impact Value (g)", str(record["Impact Value (g)"])],
                ["Occupant Status", str(record["Occupant Status"])],
                ["GPS Latitude", str(record["GPS Latitude"])],
                ["GPS Longitude", str(record["GPS Longitude"])],
                ["System Mode", str(record["System Mode"])]
            ]

            table = Table(
                details,
                colWidths=[130, 570]
            )

            table.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.darkblue),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ("PADDING", (0, 0), (-1, -1), 6),
                ("VALIGN", (0, 0), (-1, -1), "TOP")
            ]))

            story.append(table)
            story.append(Spacer(1, 18))

        pdf.build(story)
        pdf_buffer.seek(0)

        st.success(
            f"{len(report_rows)} incident report(s) ready for download."
        )

        pdf_col, excel_col = st.columns(2)

        with pdf_col:

            st.download_button(
                label="Download PDF Report",
                data=pdf_buffer.getvalue(),
                file_name="SmartCrashAI_Incident_Report.pdf",
                mime="application/pdf",
                width="stretch"
            )

        with excel_col:

            st.download_button(
                label="Download Excel Report",
                data=excel_buffer.getvalue(),
                file_name="SmartCrashAI_Incident_Report.xlsx",
                mime=(
                    "application/vnd.openxmlformats-officedocument."
                    "spreadsheetml.sheet"
                ),
                width="stretch"
            )

    else:
        st.info("No saved incidents are available for download.")

except Exception as error:
    st.error(f"Incident report generation failed: {error}")


# ==================================================
# 15. GPS LOCATION
# ==================================================

st.divider()
st.header("10. GPS Incident Location")

st.write(
    "Allow browser location access to try to obtain your laptop's "
    "current location. Browser location may use Wi-Fi, network, or GPS "
    "if the laptop has GPS hardware. It is not guaranteed to be precise."
)

if streamlit_geolocation is None:
    st.warning(
        "The streamlit-geolocation package is not available. "
        "Install it in the active virtual environment and restart the app."
    )

location = st.session_state.get("browser_location")

if location:
    latitude = location["latitude"]
    longitude = location["longitude"]
    st.success("Browser location received.")
    if location.get("accuracy") is not None:
        st.caption(f"Reported location accuracy: approximately {location['accuracy']} metres.")
    location_source = "Browser-provided location"
else:
    latitude = 13.0827
    longitude = 80.2708
    location_source = "Simulated Chennai coordinates"
    st.warning(
        "No browser location has been received yet. The map below is "
        "using simulated Chennai coordinates, not your laptop's actual position."
    )

st.markdown("**Location source:** " + location_source)

maps_url = (
    "https://www.google.com/maps/search/?api=1&query="
    f"{latitude},{longitude}"
)
st.link_button("OPEN LOCATION IN GOOGLE MAPS", maps_url, use_container_width=True)

gps_col1, gps_col2 = st.columns(2)
gps_col1.metric("Latitude", f"{latitude:.6f}")
gps_col2.metric("Longitude", f"{longitude:.6f}")

gps_data = pd.DataFrame({
    "latitude": [latitude],
    "longitude": [longitude]
})
st.map(gps_data, latitude="latitude", longitude="longitude", zoom=12)

st.caption(
    "Browser location is used only when returned by the browser. "
    "Otherwise, these are clearly labelled demonstration coordinates. "
    "This prototype does not provide verified emergency-grade positioning."
)


# ==================================================
# 16. VEHICLE SENSOR MONITORING
# ==================================================

st.divider()
st.header("11. Vehicle Sensor Monitoring")

st.info(
    "Illustrative sensor readings. These are not live vehicle measurements."
)

col1, col2, col3 = st.columns(3)

with col1:

    st.subheader("Acceleration")

    st.metric("X Axis", "0.25 g")
    st.metric("Y Axis", "0.12 g")
    st.metric("Z Axis", "9.78 g")

with col2:

    st.subheader("Gyroscope")

    st.metric("X Rotation", "0.04 rad/s")
    st.metric("Y Rotation", "0.08 rad/s")
    st.metric("Z Rotation", "0.03 rad/s")

with col3:

    st.subheader("Vehicle Information")

    st.metric("Speed", "42 km/h")
    st.metric("Vehicle Category", vehicle_size)
    st.metric("Monitoring Status", "ACTIVE")

st.success(
    "Vehicle sensor monitoring interface active in simulation mode."
)


# ==================================================
# 17. FOOTER
# ==================================================

st.divider()

st.caption(
    "SmartCrash AI | Software-Only Hackathon Prototype | "
    "Experimental ML | Simulated Sensors, GPS and Emergency Communication"
)
