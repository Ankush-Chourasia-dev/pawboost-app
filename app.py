import os
import streamlit as st
import pandas as pd
from PIL import Image
from inference import load_artifacts, analyze_image
from coaching import get_coaching_tips, score_tier

st.set_page_config(
    page_title="PawBoost — AI Photo Coach & Virtual Sponsorship",
    page_icon="🐾",
    layout="wide",
)

# Subtle custom CSS for a cleaner, modern look
st.markdown(
    """
    <style>
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2.5rem;
    }
    .hero-box {
        padding: 1.25rem 1.5rem;
        border-radius: 12px;
        background: linear-gradient(135deg, rgba(255, 107, 107, 0.12), rgba(78, 205, 196, 0.12));
        border: 1px solid rgba(128, 128, 128, 0.2);
        margin-bottom: 1.25rem;
    }
    .hero-title {
        font-size: 2rem;
        font-weight: 700;
        margin: 0;
        line-height: 1.2;
    }
    .hero-sub {
        font-size: 0.98rem;
        opacity: 0.85;
        margin-top: 0.4rem;
        margin-bottom: 0;
    }
    .score-badge {
        display: inline-block;
        padding: 0.25rem 0.7rem;
        border-radius: 999px;
        font-size: 0.85rem;
        font-weight: 600;
        background: rgba(78, 205, 196, 0.18);
        border: 1px solid rgba(78, 205, 196, 0.45);
        margin-bottom: 0.5rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Initialize session state for Tab 2 simulated fundraising
if "raised_usd" not in st.session_state:
    st.session_state.raised_usd = 45
if "donations" not in st.session_state:
    st.session_state.donations = []
if "active_photo" not in st.session_state:
    st.session_state.active_photo = None
if "active_score" not in st.session_state:
    st.session_state.active_score = None

_, _, _, _, cv_metrics = load_artifacts()

# Header
st.markdown(
    """
    <div class="hero-box">
        <p class="hero-title">🐾 PawBoost: AI Photo Coach & Virtual Sponsorship</p>
        <p class="hero-sub">
            Lightweight computer vision (&lt; 425 KB) to help animal shelters capture higher-converting
            fundraising photos and launch instant virtual sponsorship pages on zero-cost CPU hosting.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

tab1, tab2, tab3 = st.tabs([
    "📸 1. Rescuer Photo Coach",
    "❤️ 2. Virtual Sponsorship Page",
    "📊 3. Model & Cost Transparency",
])

# ==========================================
# TAB 1: RESCUER PHOTO COACH
# ==========================================
with tab1:
    st.subheader("Upload or Test a Shelter Pet Photo")

    sample_dir = os.path.join(os.path.dirname(__file__), "sample_photos")
    sample_files = (
        sorted([
            f for f in os.listdir(sample_dir)
            if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))
        ])
        if os.path.isdir(sample_dir)
        else []
    )

    col_up, col_samp = st.columns([2, 1], gap="medium")
    with col_up:
        uploaded = st.file_uploader(
            "Upload a pet photo (JPG, PNG, WebP)",
            type=["jpg", "jpeg", "png", "webp"],
            key="main_upload",
        )
    with col_samp:
        sample_choice = st.selectbox(
            "Or try a one-click sample photo:",
            ["None"] + sample_files,
            help="Quickly test PawBoost without uploading your own image.",
        )

    img = None
    img_caption = "Uploaded Shelter Photo"
    if uploaded is not None:
        img = Image.open(uploaded)
        img_caption = f"Uploaded: {uploaded.name}"
    elif sample_choice != "None":
        img = Image.open(os.path.join(sample_dir, sample_choice))
        img_caption = f"Sample Photo: {sample_choice}"

    if img is not None:
        with st.spinner("Analyzing photo on CPU..."):
            score, flag_probs = analyze_image(img)

        st.session_state.active_photo = img
        st.session_state.active_score = score

        col_img, col_res = st.columns([1, 1.3], gap="large")
        with col_img:
            with st.container(border=True):
                st.image(img, caption=img_caption, use_container_width=True)

        with col_res:
            label, color = score_tier(score)
            with st.container(border=True):
                m1, m2 = st.columns([1, 1.4])
                m1.metric("Predicted Pawpularity", f"{score} / 100")
                with m2:
                    st.markdown("**Engagement Tier**")
                    st.markdown(f":{color}[**{label}**]")
                st.progress(min(max(score / 100.0, 0.0), 1.0))

            tips = get_coaching_tips(flag_probs, max_tips=3)
            st.markdown("#### Top Actionable Fixes")
            if tips:
                for _, flag, prob, title, tip in tips:
                    st.warning(f"**{title}** (`{flag}`: {prob:.0%})\n\n{tip}")
            else:
                st.success("Great shot! No major composition issues detected. Ready to publish.")

            with st.expander("View all detected photo traits (11 reliable flags)"):
                display_flags = {
                    k: f"{v:.0%}" for k, v in flag_probs.items() if k != "Action"
                }
                st.dataframe(
                    pd.DataFrame(display_flags.items(), columns=["Photo Trait", "Predicted Probability"]),
                    hide_index=True,
                    use_container_width=True,
                )

        # Before / After comparison
        st.divider()
        st.subheader("🔄 Before vs. After Retake Check")
        retake = st.file_uploader(
            "Upload a retaken or cropped photo to compare engagement scores",
            type=["jpg", "jpeg", "png", "webp"],
            key="retake_upload",
        )
        if retake is not None:
            img2 = Image.open(retake)
            with st.spinner("Comparing retake..."):
                score2, _ = analyze_image(img2)
            delta = round(score2 - score, 1)

            c1, c2 = st.columns(2, gap="medium")
            with c1:
                with st.container(border=True):
                    st.image(img, caption=f"Before: {score} / 100", use_container_width=True)
            with c2:
                with st.container(border=True):
                    st.image(img2, caption=f"After: {score2} / 100", use_container_width=True)
                    st.metric("Score Improvement", f"{score2} / 100", delta=f"{delta:+.1f}")
                    if score2 > score:
                        st.session_state.active_photo = img2
                        st.session_state.active_score = score2
                        st.success("Updated your Virtual Sponsorship Page with the higher-scoring photo!")
    else:
        st.info("Upload a dog or cat photo above—or pick a sample photo on the right—to get an instant Pawpularity score and coaching tips.")

# ==========================================
# TAB 2: VIRTUAL SPONSORSHIP PAGE (SIMULATED)
# ==========================================
with tab2:
    st.subheader("Shareable Virtual Sponsorship Card")
    st.caption("Simulated sandbox checkout — no real money is charged.")

    left, right = st.columns([1, 1.2], gap="large")
    with left:
        with st.container(border=True):
            st.markdown("#### Campaign Details")
            pet_name = st.text_input("Pet Name", value="Milo")
            shelter_name = st.text_input("Shelter / Rescuer Name", value="Paws & Hope Rescue")
            goal_usd = st.number_input("Monthly Care Goal ($)", min_value=20, max_value=1000, value=150, step=10)
            bio = st.text_area(
                "Short Appeal",
                value="Milo was rescued last week and needs vaccinations, nutritious meals, and a routine vet checkup while waiting for his forever home.",
                height=110,
            )
            if st.button("Reset Demo Donations", use_container_width=True):
                st.session_state.raised_usd = 45
                st.session_state.donations = []
                st.rerun()

    with right:
        with st.container(border=True):
            if st.session_state.active_photo is not None:
                st.image(st.session_state.active_photo, use_container_width=True)
                st.markdown(
                    f'<span class="score-badge">✨ AI Photo Score: {st.session_state.active_score} / 100</span>',
                    unsafe_allow_html=True,
                )
            else:
                st.info("Upload or select a sample photo in Tab 1 to preview it on this sponsorship card.")

            st.markdown(f"### Sponsor {pet_name}")
            st.markdown(f"**Shelter:** {shelter_name}")
            st.write(bio)

            pct = min(st.session_state.raised_usd / goal_usd, 1.0)
            st.progress(pct, text=f"${st.session_state.raised_usd} raised of ${goal_usd} goal ({pct:.0%})")

            st.markdown("**Choose a Virtual Sponsorship Tier (Simulated):**")
            b1, b2, b3 = st.columns(3)
            tiers = [
                (b1, 5, "🥣 $5 Food"),
                (b2, 15, "💉 $15 Vaccine"),
                (b3, 30, "🩺 $30 Vet Check"),
            ]
            for col_btn, amount, btn_label in tiers:
                if col_btn.button(btn_label, use_container_width=True):
                    st.session_state.raised_usd += amount
                    shelter_net = round(amount * 0.95, 2)
                    platform_fee = round(amount * 0.05, 2)
                    st.session_state.donations.append(
                        f"Sponsored **${amount}** ({btn_label}) — **${shelter_net:.2f}** to {shelter_name}, **${platform_fee:.2f}** platform upkeep"
                    )
                    st.rerun()

            if st.session_state.donations:
                st.success(f"Thank you! Latest simulated receipt:\n\n{st.session_state.donations[-1]}")

# ==========================================
# TAB 3: MODEL & COST TRANSPARENCY
# ==========================================
with tab3:
    st.subheader("5-Fold Cross-Validation Results (Kaggle Notebook)")
    st.markdown(f"**Vision Backbone:** `{cv_metrics['backbone']}` *(frozen embeddings, CPU-friendly)*")

    MODEL_LABELS = {
        "dummy_mean_rmse": "Dummy Mean Baseline",
        "metadata_only_rmse": "Metadata-Only Baseline (12 Flags)",
        "embeddings_ridge_rmse": "MobileNetV3 + Ridge (Deployed)",
        "embeddings_lgb_rmse": "MobileNetV3 + LightGBM",
        "ridge_lgb_blend_rmse": "Ridge + LightGBM Blend (Best CV)",
    }

    cv_rows = [
        (MODEL_LABELS.get(k, k), round(v, 4))
        for k, v in cv_metrics["pawpularity_cv"].items()
    ]
    cv_df = pd.DataFrame(cv_rows, columns=["Model / Baseline", "5-Fold OOF RMSE (lower is better)"])
    st.dataframe(cv_df, hide_index=True, use_container_width=True)

    st.subheader("Photo Diagnostic Classifiers (5-Fold OOF ROC-AUC)")
    st.caption("Note: `Action` (0.6089 AUC) is intentionally excluded from live coaching tips to avoid noisy advice.")
    auc_df = pd.DataFrame(
        sorted(cv_metrics["flag_roc_auc"].items(), key=lambda x: x[1], reverse=True),
        columns=["Photo Flag", "5-Fold OOF ROC-AUC"],
    )
    st.dataframe(auc_df, hide_index=True, use_container_width=True)

    st.subheader("Unit Economics (Per 1,000 Active Monthly Users)")
    c1, c2, c3 = st.columns(3)
    with c1:
        with st.container(border=True):
            st.metric("Exported Model Size", "421.7 KB")
    with c2:
        with st.container(border=True):
            st.metric("Hosting + Inference Cost", "$0 / mo (Free Tier)", help="Or ~$7/mo on a dedicated small CPU instance")
    with c3:
        with st.container(border=True):
            st.metric("Per-Image Inference", "< 300 ms on CPU")
