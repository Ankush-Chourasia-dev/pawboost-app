import os
import json
import joblib
import numpy as np
import torch
import timm
import streamlit as st
from PIL import Image

MODELS_DIR = os.path.join(os.path.dirname(__file__), "models")
MODEL_NAME = "mobilenetv3_small_100"


@st.cache_resource
def load_artifacts():
    backbone = timm.create_model(MODEL_NAME, pretrained=True, num_classes=0)
    backbone.eval()

    data_cfg = timm.data.resolve_model_data_config(backbone)
    transform = timm.data.create_transform(**data_cfg, is_training=False)

    paw_model = joblib.load(os.path.join(MODELS_DIR, "pawpularity_model.joblib"))
    flag_models = joblib.load(os.path.join(MODELS_DIR, "flag_classifiers.joblib"))

    with open(os.path.join(MODELS_DIR, "cv_metrics.json"), "r") as f:
        cv_metrics = json.load(f)

    return backbone, transform, paw_model, flag_models, cv_metrics


def analyze_image(pil_img: Image.Image):
    backbone, transform, paw_model, flag_models, _ = load_artifacts()

    img = pil_img.convert("RGB")
    tensor = transform(img).unsqueeze(0)

    with torch.no_grad():
        emb = backbone(tensor).numpy().astype(np.float32)

    score = float(np.clip(paw_model.predict(emb)[0], 1.0, 100.0))

    flag_probs = {}
    for flag_name, clf in flag_models.items():
        flag_probs[flag_name] = float(clf.predict_proba(emb)[0, 1])

    return round(score, 1), flag_probs
