# Explainable AI System for Detecting Bias and Hallucination in LLMs

This project implements an end-to-end evaluation pipeline for LLMs, detecting biases, identifying hallucinations, and providing high-quality SHAP-based interpretations for system transparency. 

## Included Datasets:
The code integrates natively with HuggingFace datasets representing standardized benchmarks for Bias and Hallucination detection:
- **Hallucination Detection**: TruthfulQA, HaluEval, FEVER
- **Bias Detection**: StereoSet, CrowS-Pairs, BBQ
- **Explanation Generation**: e-SNLI, ERASER

## Features:
1. **Bias Module**: A toxicity/bias proxy model trained to emulate classification boundaries observed in CrowS-Pairs and StereoSet.
2. **Hallucination Module**: A cross-encoder NLI structure operating out-of-the-box to compare contexts against outputs to flag hallucinations (comparable to TruthfulQA evaluations).
3. **XAI Explainer Module**: Incorporates SHAP values for visualization of attention attributions in real-time within the Dashboard.

## Installation
Make sure you have all dependencies via pip:
```bash
pip install -r requirements.txt
# the provided venv should already have necessary components
```

## Running the Dashboard
Launch the web interface using:
```bash
streamlit run app.py
```
