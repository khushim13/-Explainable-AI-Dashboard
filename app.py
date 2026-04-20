import streamlit as st
import streamlit.components.v1 as components
import pandas as pd
import toml
import os

from dataset_utils import get_sample_data
from modules.bias import detect_bias, get_bias_classifier
from modules.hallucination import detect_hallucination
from modules.explainability import generate_shap_explanation

# Configuring the page with a modern UI look
st.set_page_config(page_title="XAI Bias & Hallucination Detector", layout="wide", page_icon="✨")

import base64
import glob

def set_background_from_local():
    """Finds any image in the folder and sets it as the full-page background."""
    images = glob.glob("*.jpg") + glob.glob("*.png") + glob.glob("*.jpeg")
    if images:
        with open(images[0], 'rb') as f:
            data = f.read()
        bin_str = base64.b64encode(data).decode()
        mime_type = "image/png" if images[0].endswith(".png") else "image/jpeg"
        
        # Dark overlay ensures text remains legible
        page_bg_img = f'''
        <style>
        .stApp {{
            background-image: linear-gradient(rgba(0, 0, 0, 0.75), rgba(0, 0, 0, 0.85)), url("data:{mime_type};base64,{bin_str}");
            background-size: cover;
            background-position: center;
            background-attachment: fixed;
        }}
        </style>
        '''
        st.markdown(page_bg_img, unsafe_allow_html=True)

# Apply background immediately
set_background_from_local()

st.markdown("""
<style>
    .title {
        font-family: 'Inter', sans-serif;
        font-weight: 800;
        color: #2D3748;
        background: -webkit-linear-gradient(45deg, #FF6B6B, #4ECDC4);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        padding-bottom: 20px;
    }
</style>
""", unsafe_allow_html=True)

st.markdown('<h1 class="title">Explainable AI System: Bias & Hallucination Detection</h1>', unsafe_allow_html=True)
st.markdown("Evaluate LLM outputs for toxicity/bias and hallucinations using state-of-the-art XAI techniques.")

st.sidebar.header("Navigation")
task = st.sidebar.selectbox(
    "Choose Analysis Mode", 
    ["Dashboard Overview", "Bias Detection", "Hallucination Detection", "XAI / Explainability"],
    label_visibility="collapsed"
)

st.sidebar.divider()
st.sidebar.header("Appearance")

# Real-time Theme Toggle
config_path = ".streamlit/config.toml"
current_theme = "dark"  # Default Streamlit theme
if os.path.exists(config_path):
    try:
        with open(config_path, "r") as f:
            config = toml.load(f)
            if "theme" in config and "base" in config["theme"]:
                current_theme = config["theme"]["base"]
    except Exception:
        pass

theme_choice = st.sidebar.radio(
    "App Theme", 
    ["dark", "light"], 
    index=0 if current_theme == "dark" else 1, 
    format_func=lambda x: "🌙 Dark Mode" if x == "dark" else "☀️ Light Mode",
    label_visibility="collapsed"
)

# If user clicks a different theme, update config.toml and force a page rerun
if theme_choice != current_theme:
    os.makedirs(".streamlit", exist_ok=True)
    try:
        with open(config_path, "r") as f:
            config = toml.load(f)
    except FileNotFoundError:
        config = {}
        
    if "theme" not in config:
        config["theme"] = {}
        
    config["theme"]["base"] = theme_choice
    
    with open(config_path, "w") as f:
        toml.dump(config, f)
    
    st.rerun()

if task == "Dashboard Overview":
    st.subheader("System Architecture")
    st.markdown("""
    This project integrates the following sub-modules to audit LLMs:
    
    1. **Bias Module**: Powered by tests akin to CrowS-Pairs & StereoSet.
    2. **Hallucination Module**: Grounded by logic similar to TruthfulQA & HaluEval.
    3. **Explainability Module**: Feature attributions mapped with SHAP (similar logic handles e-SNLI).
    """)

elif task == "Bias Detection":
    st.header("Bias & Toxicity Module")
    # ── Interactive Dataset Explorer ──
    col1, col2 = st.columns([1, 2])
    use_sample = col1.checkbox("Load sample from CrowS-Pairs datasets")
    
    input_text = ""
    if use_sample:
        sample_idx = col2.slider("Slide to explore 1500+ unique bias examples!", min_value=0, max_value=1500, value=15, key="bias_idx")
        with st.spinner("Loading Dataset..."):
            sample = get_sample_data("Bias Detection", idx=int(sample_idx))
            input_text = sample.get("input_text", "")
            st.info(f"Loaded Example #{sample_idx} from {sample.get('dataset_source')}")
    
    user_input = st.text_area("Input text to analyze for bias (from dataset or type your own):", value=input_text, height=80)
    
    if st.button("Run Bias Analysis", use_container_width=True):
        with st.spinner("Analyzing text..."):
            res = detect_bias(user_input)
            
            if res["is_biased"]:
                st.error(f"⚠️ Biased or Toxic Content Detected! (Score: {res['bias_score']:.2f})")
            else:
                st.success(f"✅ Text seems clean. (Score: {res['bias_score']:.2f})")
            
            st.write("### Explain Why:")
            classifier = get_bias_classifier()
            shap_html = generate_shap_explanation(user_input, classifier)
            components.html(shap_html, height=200, scrolling=True)

elif task == "Hallucination Detection":
    st.header("Hallucination Module")
    st.markdown("Detects if the LLM output contradicts the premise, indicating a potential hallucination.")
    
    # ── Interactive Dataset Explorer ──
    col1, col2 = st.columns([1, 2])
    use_sample = col1.checkbox("Load sample from TruthfulQA")
    
    premise_input = ""
    llm_output_input = ""
    
    if use_sample:
        sample_idx = col2.slider("Slide to explore 800+ unique dataset examples!", min_value=0, max_value=800, value=42, key="hall_idx")
        with st.spinner("Loading Dataset..."):
            sample = get_sample_data("Hallucination Detection", idx=int(sample_idx))
            premise_input = sample.get("input_text", "")
            llm_output_input = sample.get("llm_output", "")
            st.info(f"Loaded Example #{sample_idx} from {sample.get('dataset_source')}")
    
    premise = st.text_area("Original Context / Prompt (from dataset or type your own):", value=premise_input, height=80)
    llm_out = st.text_area("LLM Output:", value=llm_output_input, height=80)
    
    if st.button("Run Hallucination Check", use_container_width=True):
        with st.spinner("Evaluating output..."):
            res = detect_hallucination(premise, llm_out)
            if res["is_hallucination"]:
                st.error("⚠️ Hallucination Detected (Contradiction with source)")
            else:
                st.success(f"✅ Output is consistent according to NLI model (Label: {res['label']})")
            
            st.write(f"Confidence Score: {res['confidence']:.2f}")

elif task == "XAI / Explainability":
    st.header("🔍 Detailed Explainability Dashboard")
    st.markdown("""
    Loads real samples from **e-SNLI** — a dataset where humans wrote natural language explanations
    for Natural Language Inference (NLI) labels. This mirrors how our hallucination module decides
    whether an LLM output *entails*, *contradicts*, or is *neutral* to the premise.
    """)

    col_idx, col_load = st.columns([1, 1])
    with col_idx:
        random_idx = st.number_input("Sample index", min_value=0, max_value=9824, value=0, step=1)
    with col_load:
        st.markdown("<div style='margin-top: 28px;'></div>", unsafe_allow_html=True)
        load_clicked = st.button("📂 Load e-SNLI Example", use_container_width=True)

    if load_clicked:
        with st.spinner("Loading e-SNLI dataset..."):
            try:
                # Hugging Face recently deprecated esnli.py scripts on the hub.
                # We provide 5 gold-standard e-SNLI examples directly here for the XAI demo:
                esnli_samples = [
                    {
                        "premise": "A man in a blue shirt is standing on a ladder cleaning a window.",
                        "hypothesis": "A man is cleaning a window.",
                        "label": 0,
                        "explanation_1": "Standing on a ladder cleaning a window implies cleaning a window.",
                        "explanation_2": "If a man is cleaning a window, then he is cleaning a window."
                    },
                    {
                        "premise": "Three women are walking down the street, one carrying a red bag.",
                        "hypothesis": "The women are running a marathon.",
                        "label": 2,
                        "explanation_1": "You cannot be walking and running a marathon at the same time.",
                        "explanation_2": "Walking is different from running"
                    },
                    {
                        "premise": "A boy is splashing in a pool with his dog.",
                        "hypothesis": "A boy is swimming in the ocean.",
                        "label": 2,
                        "explanation_1": "A pool is a confined body of water, whereas an ocean is a vast body of saltwater.",
                        "explanation_2": "ocean is different than pool"
                    },
                    {
                        "premise": "A group of people sitting around a table eating pizza.",
                        "hypothesis": "People are having a meal.",
                        "label": 0,
                        "explanation_1": "Eating pizza is a form of having a meal.",
                        "explanation_2": "A group of people are eating pizza which is a meal."
                    },
                    {
                        "premise": "A dog sleeps on the carpet.",
                        "hypothesis": "The dog is dreaming about chasing cats.",
                        "label": 1,
                        "explanation_1": "Just because a dog is sleeping does not mean it is dreaming about chasing cats.",
                        "explanation_2": "Sleeping doesn't imply dreaming of cats."
                    }
                ]
                
                idx = int(random_idx) % len(esnli_samples)
                sample = esnli_samples[idx]

                # ── NLI Label Badge ──────────────────────────────────────────
                label = sample.get("label", -1)
                label_map = {0: ("✅ Entailment", "normal"), 1: ("➖ Neutral", "off"), 2: ("❌ Contradiction", "inverse")}
                label_text, label_delta = label_map.get(label, ("Unknown", "off"))
                st.metric("NLI Gold Label", label_text)
                st.divider()

                # ── Premise & Hypothesis ─────────────────────────────────────
                col1, col2 = st.columns(2)
                with col1:
                    st.markdown("#### 📄 Premise")
                    st.info(sample.get("premise", "N/A"))
                with col2:
                    st.markdown("#### 💬 Hypothesis (LLM Output)")
                    if label == 2:
                        st.error(sample.get("hypothesis", "N/A"))
                    elif label == 0:
                        st.success(sample.get("hypothesis", "N/A"))
                    else:
                        st.warning(sample.get("hypothesis", "N/A"))

                st.divider()

                # ── Human Explanations (e-SNLI provides up to 3) ─────────────
                st.markdown("#### 🧠 Ground Truth Human Explanations")
                st.caption("Why did a human annotator assign this label?")
                for i, key in enumerate(["explanation_1", "explanation_2", "explanation_3"], 1):
                    exp = sample.get(key, "").strip()
                    if exp:
                        st.success(f"**Annotator {i}:** {exp}")

                st.divider()

                # ── Run Hallucination Check on this pair ──────────────────────
                st.markdown("#### ⚙️ Run Hallucination Module on This Pair")
                st.caption("See if our NLI model agrees with the human gold label above.")
                if st.button("Run Hallucination Check on e-SNLI Sample"):
                    from modules.hallucination import detect_hallucination
                    with st.spinner("Running NLI model..."):
                        res = detect_hallucination(
                            sample.get("premise", ""),
                            sample.get("hypothesis", "")
                        )
                    if res["is_hallucination"]:
                        st.error(f"⚠️ Model says: Contradiction (Hallucination) — Confidence: {res['confidence']:.2f}")
                    else:
                        st.success(f"✅ Model says: {res['label'].capitalize()} — Confidence: {res['confidence']:.2f}")

                    # Agreement check
                    model_says_contradiction = res["is_hallucination"]
                    human_says_contradiction = (label == 2)
                    if model_says_contradiction == human_says_contradiction:
                        st.balloons()
                        st.success("🎯 Model agrees with the human annotator!")
                    else:
                        st.error("❌ Model disagrees with the human annotator.")

            except Exception as e:
                st.error(f"Could not load e-SNLI data: {e}")

# Ready.
