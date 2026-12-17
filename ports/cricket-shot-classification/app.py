import streamlit as st
import tempfile
import os
from pathlib import Path
from html import escape
from predict import load_model, predict_video

st.set_page_config(
    page_title="CricVision | Cricket Intelligence",
    page_icon="🏏",
    layout="wide",
    initial_sidebar_state="collapsed"
)

CLASSES = [
    "cover", "defense", "flick", "hook", "late_cut",
    "lofted", "pull", "square_cut", "straight", "sweep"
]

DISPLAY_NAMES = {
    "cover": "Cover Drive",
    "defense": "Defensive Shot",
    "flick": "Flick",
    "hook": "Hook",
    "late_cut": "Late Cut",
    "lofted": "Lofted Drive",
    "pull": "Pull Shot",
    "square_cut": "Square Cut",
    "straight": "Straight Drive",
    "sweep": "Sweep"
}

@st.cache_resource
def get_model():
    return load_model()


# ---------------- PREMIUM DESIGN SYSTEM ----------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');

:root {
    --sage: #DCE9D5;
    --sage-light: #EAF0E4;
    --sage-mid: #A9BEA1;
    --olive: #82977A;
    --forest: #294B38;
    --forest-dark: #1D392B;
    --beige: #F3EBDD;
    --ivory: #FBF9F3;
    --gold: #C5A76B;
    --ink: #263B2E;
    --muted: #788477;
}

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background:
        radial-gradient(ellipse at 12% 12%, rgba(255,255,255,.48), transparent 34%),
        radial-gradient(ellipse at 88% 48%, rgba(197,167,107,.10), transparent 30%),
        linear-gradient(135deg, #DCE9D5 0%, #E8EDDF 48%, #F3EBDD 100%);
    background-size: 160% 160%;
    animation: atmosphere 18s ease-in-out infinite alternate;
    color: var(--ink);
}

@keyframes atmosphere {
    0% { background-position: 0% 0%; }
    100% { background-position: 100% 100%; }
}

#MainMenu, footer, header { visibility: hidden; }

.block-container {
    max-width: 1120px;
    padding-top: 1.5rem;
    padding-bottom: 3rem;
}

/* NAVIGATION */
.nav {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 12px 3px 22px;
    border-bottom: 1px solid rgba(41,75,56,.13);
    animation: fadeDown .8s ease both;
}

.brand {
    color: var(--forest-dark);
    font-size: 24px;
    font-weight: 800;
    letter-spacing: -1.2px;
}

.brand span { color: var(--olive); }

.nav-tag {
    color: #637765;
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 2px;
    text-transform: uppercase;
}

/* HERO */
.hero {
    position: relative;
    text-align: center;
    padding: 65px 10px 52px;
    animation: fadeUp 1s ease both;
}

.eyebrow {
    display: inline-block;
    padding: 8px 17px;
    background: rgba(255,255,255,.52);
    border: 1px solid rgba(41,75,56,.12);
    border-radius: 40px;
    color: #58745D;
    font-size: 10px;
    font-weight: 800;
    letter-spacing: 2px;
    text-transform: uppercase;
    margin-bottom: 25px;
    backdrop-filter: blur(10px);
}

.hero h1 {
    color: var(--forest-dark);
    font-size: clamp(54px, 8vw, 88px);
    font-weight: 800;
    letter-spacing: -5px;
    line-height: 1.02;
    margin: 0;
}

.hero h1 span {
    background: linear-gradient(100deg, #789477, #294B38, #A3B99A, #294B38);
    background-size: 250% auto;
    color: transparent;
    background-clip: text;
    -webkit-background-clip: text;
    animation: shimmer 7s linear infinite;
}

@keyframes shimmer {
    to { background-position: 250% center; }
}

.hero-subtitle {
    color: #526B57;
    font-size: 16px;
    font-weight: 700;
    margin-top: 23px;
}

.hero-description {
    max-width: 570px;
    margin: 12px auto 0;
    color: #748174;
    font-size: 13px;
    line-height: 1.9;
}

/* SECTION */
.section-title {
    color: var(--forest-dark);
    font-size: 23px;
    font-weight: 800;
    letter-spacing: -.8px;
}

.section-caption {
    color: var(--muted);
    font-size: 12px;
    margin-top: 4px;
    margin-bottom: 18px;
}

/* UPLOAD CARD */
.upload-shell {
    background: rgba(251,249,243,.83);
    border: 1px solid rgba(41,75,56,.13);
    border-radius: 25px;
    padding: 25px 27px 14px;
    box-shadow: 0 15px 50px rgba(52,78,54,.08);
    transition: transform .35s ease, box-shadow .35s ease;
    animation: fadeUp 1s ease both;
    backdrop-filter: blur(14px);
}

.upload-shell:hover {
    transform: translateY(-4px);
    box-shadow: 0 22px 55px rgba(52,78,54,.14);
}

.upload-title {
    color: var(--forest);
    font-size: 18px;
    font-weight: 800;
}

.upload-hint {
    color: #849083;
    font-size: 12px;
    margin-top: 5px;
}

[data-testid="stFileUploader"] {
    background: rgba(238,244,233,.8);
    border: 2px dashed #91A98C;
    border-radius: 19px;
    padding: 17px;
    transition: all .3s ease;
}

[data-testid="stFileUploader"]:hover {
    background: #E8F0E2;
    border-color: #456C4C;
    box-shadow: 0 0 0 5px rgba(129,158,120,.10);
}

[data-testid="stFileUploader"] section {
    border: none;
}

[data-testid="stFileUploader"] button {
    background: var(--forest) !important;
    color: white !important;
    border: none !important;
    border-radius: 11px !important;
    font-weight: 700 !important;
}

/* PRIMARY BUTTON */
.stButton > button {
    width: 100%;
    min-height: 54px;
    background: linear-gradient(110deg, #294B38, #456D4C);
    color: white;
    border: 1px solid rgba(255,255,255,.15);
    border-radius: 14px;
    font-size: 14px;
    font-weight: 800;
    letter-spacing: .3px;
    box-shadow: 0 8px 22px rgba(41,75,56,.18);
    transition: all .25s ease;
}

.stButton > button:hover {
    background: linear-gradient(110deg, #1D392B, #365C40);
    transform: translateY(-3px);
    box-shadow: 0 13px 28px rgba(41,75,56,.24);
    color: white;
}

.stButton > button:active {
    transform: scale(.98);
}

/* VIDEO */
[data-testid="stVideo"] {
    border-radius: 18px;
    overflow: hidden;
    box-shadow: 0 10px 28px rgba(40,65,43,.12);
}

/* ANALYSIS ANIMATION */
.analysis-panel {
    margin: 24px 0;
    padding: 28px;
    border-radius: 22px;
    background: rgba(251,249,243,.88);
    border: 1px solid rgba(41,75,56,.12);
    text-align: center;
    animation: fadeUp .5s ease both;
}

.scan-orbit {
    width: 58px;
    height: 58px;
    margin: 0 auto 16px;
    border: 3px solid #DCE9D5;
    border-top-color: #426B49;
    border-right-color: #91A98C;
    border-radius: 50%;
    animation: spin 1s linear infinite;
    position: relative;
}

.scan-orbit:after {
    content: "";
    position: absolute;
    inset: 10px;
    border: 2px solid #C5A76B;
    border-radius: 50%;
    opacity: .7;
    animation: pulse 1.5s ease-in-out infinite;
}

.analysis-title {
    color: var(--forest);
    font-size: 16px;
    font-weight: 800;
}

.analysis-copy {
    color: var(--muted);
    font-size: 12px;
    margin-top: 6px;
}

@keyframes spin { to { transform: rotate(360deg); } }
@keyframes pulse {
    0%, 100% { transform: scale(.8); opacity: .35; }
    50% { transform: scale(1.15); opacity: .9; }
}

/* RESULT */
.result-card {
    position: relative;
    overflow: hidden;
    background: linear-gradient(125deg, #1D392B, #315B3D 68%, #496D4A);
    color: white;
    border-radius: 26px;
    padding: 34px;
    box-shadow: 0 18px 48px rgba(32,64,43,.19);
    animation: resultReveal .85s cubic-bezier(.2,.8,.2,1) both;
}

.result-card:after {
    content: "✦";
    position: absolute;
    right: 32px;
    top: 8px;
    color: rgba(255,255,255,.10);
    font-size: 130px;
    line-height: 1;
}

.result-label {
    color: #C8DCC2;
    font-size: 10px;
    letter-spacing: 2px;
    font-weight: 800;
    text-transform: uppercase;
}

.result-name {
    color: white;
    font-size: clamp(31px, 5vw, 48px);
    font-weight: 800;
    letter-spacing: -1.5px;
    margin: 12px 0;
}

.result-confidence {
    color: #DCE9D5;
    font-size: 12px;
}

.confidence-number {
    display: inline-block;
    color: #FFFFFF;
    font-size: 43px;
    font-weight: 800;
    letter-spacing: -1.5px;
    margin-top: 6px;
    animation: numberReveal 1s .3s both;
}

.result-note {
    color: #C6D9C1;
    font-size: 11px;
    margin-top: 12px;
}

@keyframes resultReveal {
    from { opacity: 0; transform: translateY(24px) scale(.985); }
    to { opacity: 1; transform: translateY(0) scale(1); }
}

@keyframes numberReveal {
    from { opacity: 0; transform: translateY(10px) scale(.92); }
    to { opacity: 1; transform: translateY(0) scale(1); }
}

/* PROBABILITY */
.probability-card {
    background: rgba(251,249,243,.91);
    border: 1px solid rgba(41,75,56,.10);
    border-radius: 23px;
    padding: 25px;
    margin-top: 18px;
    box-shadow: 0 12px 35px rgba(52,78,54,.06);
    animation: fadeUp .8s .15s both;
}

.prob-title {
    color: var(--forest);
    font-size: 18px;
    font-weight: 800;
    margin-bottom: 22px;
}

.prob-row { margin-bottom: 17px; }

.prob-label {
    display: flex;
    justify-content: space-between;
    color: #405743;
    font-size: 12px;
    font-weight: 700;
    margin-bottom: 7px;
}

.prob-track {
    height: 8px;
    border-radius: 20px;
    background: #E6EBDD;
    overflow: hidden;
}

.prob-fill {
    height: 100%;
    border-radius: 20px;
    background: linear-gradient(90deg, #A9BEA1, #456D4C, #294B38);
    transform-origin: left;
    animation: fillBar 1.25s cubic-bezier(.2,.7,.2,1) both;
}

@keyframes fillBar {
    from { width: 0 !important; }
}

/* FOOTER */
.footer {
    text-align: center;
    color: #839080;
    font-size: 10px;
    letter-spacing: 1px;
    padding: 42px 0 5px;
}

.footer strong { color: #49674E; }

/* GENERAL MOTION */
@keyframes fadeUp {
    from { opacity: 0; transform: translateY(20px); }
    to { opacity: 1; transform: translateY(0); }
}

@keyframes fadeDown {
    from { opacity: 0; transform: translateY(-12px); }
    to { opacity: 1; transform: translateY(0); }
}

@media (prefers-reduced-motion: reduce) {
    *, *:before, *:after {
        animation-duration: .01ms !important;
        animation-iteration-count: 1 !important;
        scroll-behavior: auto !important;
        transition-duration: .01ms !important;
    }
}

@media (max-width: 700px) {
    .block-container {
        padding-left: 1rem;
        padding-right: 1rem;
    }
    .hero { padding: 42px 5px 35px; }
    .hero h1 { letter-spacing: -3px; }
    .upload-shell { padding: 19px 17px 10px; }
    .result-card { padding: 25px; }
    .nav-tag { font-size: 8px; letter-spacing: 1px; }
}
</style>
""", unsafe_allow_html=True)


# ---------------- HEADER ----------------
st.markdown("""
<div class="nav">
    <div class="brand">Cric<span>Vision.</span></div>
    <div class="nav-tag">Intelligent Cricket Analysis</div>
</div>

<div class="hero">
    <div class="eyebrow">✦ AI Powered Cricket Intelligence</div>
    <h1>Every shot.<br><span>One vision.</span></h1>
    <div class="hero-subtitle">
        AI-Powered Cricket Shot Recognition.
    </div>
    <div class="hero-description">
        Every Shot Has a Story. Upload a cricket video and let CricVision
        recognise the batting shot through deep learning.
    </div>
</div>
""", unsafe_allow_html=True)


# ---------------- UPLOAD ----------------
st.markdown("""
<div class="upload-shell">
    <div class="upload-title">Upload your cricket video</div>
    <div class="upload-hint">
        Drop a video below or browse your files to begin the analysis.
    </div>
</div>
""", unsafe_allow_html=True)

uploaded_file = st.file_uploader(
    "Choose a cricket video",
    type=["mp4", "avi", "mov", "mkv"],
    label_visibility="collapsed"
)

if uploaded_file is not None:
    st.markdown(
        "<p style='color:#526B57;font-weight:700;font-size:13px;'>"
        "Your video is ready for analysis</p>",
        unsafe_allow_html=True
    )

    st.video(uploaded_file.getvalue())

    st.markdown(
        f"<p style='color:#788477;font-size:11px;'>"
        f"VIDEO · {escape(uploaded_file.name)} · "
        f"{uploaded_file.size / (1024 * 1024):.2f} MB</p>",
        unsafe_allow_html=True
    )

    analyse = st.button("✦  Analyse Cricket Shot", use_container_width=True)

    if analyse:
        temp_path = None

        st.markdown("""
        <div class="analysis-panel">
            <div class="scan-orbit"></div>
            <div class="analysis-title">CricVision is analysing</div>
            <div class="analysis-copy">
                Processing video frames and recognising the batting action
            </div>
        </div>
        """, unsafe_allow_html=True)

        try:
            with st.spinner("Please wait while the model processes your video..."):
                model = get_model()

                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=Path(uploaded_file.name).suffix
                ) as temp_file:
                    temp_file.write(uploaded_file.getvalue())
                    temp_path = temp_file.name

                result = predict_video(temp_path, model)

            predicted_class = result["prediction"]
            confidence = float(result["confidence"])
            probabilities = result["probabilities"]

            predicted_key = str(predicted_class).lower().replace(" ", "_")
            display_name = DISPLAY_NAMES.get(
                predicted_key,
                str(predicted_class).replace("_", " ").title()
            )

            st.markdown("""
            <div style="text-align:center;margin:35px 0 18px;">
                <div class="section-title">Analysis complete</div>
                <div class="section-caption">
                    Here's what CricVision recognised in your video
                </div>
            </div>
            """, unsafe_allow_html=True)

            st.markdown(f"""
            <div class="result-card">
                <div class="result-label">✦ Predicted cricket shot</div>
                <div class="result-name">{escape(display_name)}</div>
                <div class="result-confidence">Model confidence</div>
                <div class="confidence-number">{confidence:.2f}%</div>
                <div class="result-note">
                    Prediction generated by the CricVision deep learning model.
                </div>
            </div>
            """, unsafe_allow_html=True)

            if isinstance(probabilities, dict) and probabilities:
                st.markdown("""
                <div class="probability-card">
                    <div class="prob-title">Shot probability breakdown</div>
                """, unsafe_allow_html=True)

                sorted_probs = sorted(
                    probabilities.items(),
                    key=lambda item: float(item[1]),
                    reverse=True
                )

                for shot, probability in sorted_probs:
                    key = str(shot).lower().replace(" ", "_")
                    name = DISPLAY_NAMES.get(
                        key, str(shot).replace("_", " ").title()
                    )
                    value = max(0.0, min(100.0, float(probability)))

                    st.markdown(f"""
                    <div class="prob-row">
                        <div class="prob-label">
                            <span>{escape(name)}</span>
                            <span>{value:.2f}%</span>
                        </div>
                        <div class="prob-track">
                            <div class="prob-fill"
                                 style="width:{value:.2f}%;"></div>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

                st.markdown("</div>", unsafe_allow_html=True)

            st.markdown("""
            <div style="
                text-align:center;
                color:#718071;
                font-size:11px;
                margin-top:18px;
            ">
                ✦ Prediction complete · CricVision AI
            </div>
            """, unsafe_allow_html=True)

        except Exception as error:
            st.error(f"Video analysis failed: {error}")
            st.info(
                "Please check your video and try again. "
                "Your trained model files have not been changed."
            )

        finally:
            if temp_path and os.path.exists(temp_path):
                os.remove(temp_path)

else:
    st.markdown("""
    <div style="
        text-align:center;
        margin:22px 0 0;
        padding:25px;
        color:#748472;
        font-size:12px;
    ">
        <div style="font-size:25px;margin-bottom:9px;">✦</div>
        Your next shot analysis starts here.
    </div>
    """, unsafe_allow_html=True)


# ---------------- FOOTER ----------------
st.markdown("""
<div class="footer">
    MADE FOR THE LOVE OF CRICKET · <strong>CRICVISION AI</strong>
</div>
""", unsafe_allow_html=True)
