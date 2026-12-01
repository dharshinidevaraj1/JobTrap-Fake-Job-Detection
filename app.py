
import streamlit as st
from jobtrap.inference import predict_text, MODEL_PATH

st.set_page_config(
    page_title="JobTrap | Recruitment Safety",
    page_icon="🛡️",
    layout="wide"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');

.stApp {
    background: radial-gradient(circle at 75% 4%, #123a78, #0a1d3d 40%, #06142c 85%);
    color: #f4f8ff;
    font-family: 'DM Sans', sans-serif;
}

.block-container {
    max-width: 1180px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

h1, h2, h3 {
    font-family: 'Space Grotesk', sans-serif !important;
    color: #f5f8ff !important;
}

p, label {
    color: #d5e2f5;
}

.hero {
    padding: 2.7rem;
    border: 1px solid #244c83;
    border-radius: 25px;
    background: linear-gradient(115deg, #0d2752, #104b87);
    box-shadow: 0 20px 60px rgba(0,0,0,.25);
}

.eyebrow {
    color: #7de8f4;
    font-size: .75rem;
    font-weight: 700;
    letter-spacing: 3px;
}

.hero h1 {
    font-size: 3.5rem;
    line-height: 1.1;
    margin: 15px 0;
}

.hero h1 span {
    color: #75e5ef;
}

.hero p {
    font-size: 1.05rem;
    color: #c6d9f3;
    max-width: 680px;
    line-height: 1.7;
}

.panel {
    background: linear-gradient(145deg, #10274b, #091c39);
    border: 1px solid #24436e;
    border-radius: 18px;
    padding: 1.5rem;
}

.helper {
    color: #9fb6d5;
    font-size: .9rem;
    line-height: 1.6;
}

.stButton > button {
    background: linear-gradient(100deg, #74e9ef, #55a8ff);
    color: #06162e;
    border: none;
    border-radius: 10px;
    font-weight: 800;
    padding: .75rem;
}

.stButton > button:hover {
    color: #06162e;
    border: none;
    filter: brightness(1.1);
}

div[data-testid="stTextInput"] input,
div[data-testid="stTextArea"] textarea,
div[data-testid="stSelectbox"] div[data-baseweb="select"] {
    background: #091b38 !important;
    color: white !important;
    border: 1px solid #31547e !important;
    border-radius: 10px !important;
}

div[data-testid="stMetric"] {
    background: #0a1d3b;
    border: 1px solid #2a4b76;
    border-radius: 14px;
    padding: 1rem;
}

div[data-testid="stMetricValue"] {
    color: #77e6ef;
}

.notice {
    background: #0b2142;
    border: 1px solid #284b78;
    border-radius: 12px;
    padding: 1rem;
    color: #b6cbe6;
}

.stProgress > div > div > div > div {
    background-color: #63dce9;
}

</style>
""", unsafe_allow_html=True)


# HERO SECTION


# HERO SECTION

st.markdown("""
<div class="hero">
<div class="eyebrow">AI-POWERED RECRUITMENT SCREENING</div>
<h1>Don't let a fake job<br><span>cost you your future.</span></h1>
<p>
Screen suspicious job advertisements with a
BiLSTM-powered Natural Language Processing model.
Make more informed decisions before applying.
</p>
</div>
""", unsafe_allow_html=True)


st.write("")
    
st.markdown("## Check before you apply.")
st.caption(
    "Enter the available details from a job advertisement "
    "to analyse its potential fraud risk."
)

left, right = st.columns([1.6, 1])

with left:

    st.markdown('<div class="panel">', unsafe_allow_html=True)

    st.subheader("🧾 Job Advertisement Analyser")

    with st.form("jobtrap_form"):

        title = st.text_input(
            "Job Title",
            placeholder="Junior Software Engineer"
        )

        company = st.text_input(
            "Company Name",
            placeholder="Company name"
        )

        location = st.text_input(
            "Job Location",
            placeholder="Chennai / Remote"
        )

        employment = st.selectbox(
            "Employment Type",
            [
                "Not specified",
                "Full-time",
                "Part-time",
                "Contract",
                "Internship",
                "Temporary"
            ]
        )

        salary = st.text_input(
            "Salary Range",
            placeholder="e.g. ₹4–6 LPA"
        )

        description = st.text_area(
            "Job Description",
            height=170,
            placeholder="Paste the complete job advertisement here..."
        )

        company_profile = st.text_area(
            "Company Profile",
            height=100,
            placeholder="Enter company information..."
        )

        requirements = st.text_area(
            "Requirements and Benefits",
            height=100,
            placeholder="Skills, qualifications, benefits..."
        )

        submitted = st.form_submit_button(
            "🔎 Analyse Job Advertisement",
            use_container_width=True
        )

    st.markdown('</div>', unsafe_allow_html=True)


with right:

    st.markdown('<div class="panel">', unsafe_allow_html=True)

    st.subheader("How JobTrap Works")

    st.markdown("""
    **01 — Submit Advertisement**

    <p class="helper">
    Enter the job details and advertisement text.
    </p>

    **02 — AI Analysis**

    <p class="helper">
    The BiLSTM model processes the text and
    identifies patterns associated with recruitment fraud.
    </p>

    **03 — Review Results**

    <p class="helper">
    View the estimated fraud probability and
    review the screening result.
    </p>
    """, unsafe_allow_html=True)

    st.divider()

    st.subheader("🧠 Deep Learning Engine")

    st.markdown("""
    <p class="helper">
    JobTrap uses Natural Language Processing and
    a Bidirectional Long Short-Term Memory network
    to classify job advertisements.
    </p>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="notice">
    ⚠️ Always verify employers independently.
    Never pay recruitment fees or share sensitive
    information with unverified recruiters.
    </div>
    """, unsafe_allow_html=True)

    st.markdown('</div>', unsafe_allow_html=True)


# PREDICTION SECTION

if submitted:

    combined_text = " ".join([
        f"Job title: {title}",
        f"Company: {company}",
        f"Location: {location}",
        f"Employment type: {employment}",
        f"Salary: {salary}",
        f"Description: {description}",
        f"Company profile: {company_profile}",
        f"Requirements: {requirements}"
    ])

    if len(description.strip()) < 20:

        st.warning(
            "Please enter a job description containing "
            "at least 20 characters."
        )

    elif not MODEL_PATH.exists():

        st.error(
            "Trained model files are missing. "
            "Please check your artifacts folder."
        )

    else:

        try:

            with st.spinner("Analysing advertisement..."):

                result = predict_text(combined_text)

            probability = float(result["fraud_probability"])

            st.divider()

            st.markdown("## JobTrap Analysis Results")

            col1, col2 = st.columns(2)

            with col1:

                st.metric(
                    "Estimated Fraud Probability",
                    f"{probability:.1%}"
                )

            with col2:

                st.metric(
                    "Model Classification",
                    "Potential Risk"
                    if result["label"]
                    else "Lower Risk"
                )

            st.progress(probability)

            if result["label"]:

                st.error(
                    "⚠️ Potentially Fraudulent Advertisement"
                )

                st.write(
                    "The model detected patterns associated "
                    "with fraudulent job advertisements. "
                    "Verify the employer before proceeding."
                )

            else:

                st.success(
                    "✓ No Strong Fraud Signal Detected"
                )

                st.write(
                    "The model classified this advertisement "
                    "as likely legitimate. This does not "
                    "guarantee that the employer is genuine."
                )

            st.caption(
                "The displayed score is the model's output "
                "and is not necessarily a calibrated real-world probability."
            )

        except Exception as e:

            st.error(f"Prediction failed: {e}")


st.divider()

st.markdown("""
<div style="text-align:center; color:#8fa9ca; padding:15px;">
    <b>🛡️ JobTrap</b><br>
    Deep Learning-Based Fake Job Advertisement Detection<br>
    <small>Academic Prototype | Human Verification Recommended</small>
</div>
""", unsafe_allow_html=True)
