-from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

from calorie_utils import clean_name, parse_class, summarize

MODEL_PATH = Path(__file__).parent / "best.pt"
DEFAULT_CONF = 0.15     # CONF_THRESHOLD chosen on the valid split in notebook section 8b
LOW_CONF_FLAG = 0.30    # detections below this are flagged as uncertain

st.set_page_config(page_title="Food Calorie Estimator", page_icon="🍛", layout="wide")


@st.cache_resource(show_spinner="Loading model...")
def load_model():
    from ultralytics import YOLO
    return YOLO(str(MODEL_PATH))


st.title("🍛 Food Detection & Calorie Estimator")
st.caption("Upload or photograph an Indonesian meal. The model finds each dish, counts it and adds up the calories.")

if not MODEL_PATH.exists():
    st.error("best.pt not found. Put the trained model file in the same folder as app.py.")
    st.stop()

model = load_model()

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Settings")
    conf = st.slider("Confidence threshold", 0.05, 0.90, DEFAULT_CONF, 0.05,
                     help="Lower = finds more items but risks false detections. "
                          "Higher = fewer, more certain detections.")
    iou = st.slider("Overlap filter (NMS IoU)", 0.30, 0.90, 0.70, 0.05,
                    help="Lower values merge overlapping boxes more aggressively.")
    show_labels = st.checkbox("Show labels on image", value=True)
    st.divider()
    st.markdown("**How calories are computed**  \n"
                "Each detected item counts as one portion with the kcal value from the dataset "
                "(per 100 g, or per egg for the egg dishes). Total = sum over all detected items.")
    ref = pd.DataFrame(
        [(clean_name(n), parse_class(n)[1]) for n in model.names.values() if parse_class(n)[1] > 0],
        columns=["Food", "kcal per 100gr/""egg"])
    with st.expander("Calorie reference table"):
        st.dataframe(ref, hide_index=True)

# ------------------------------------------------------------------ input
tab_up, tab_cam = st.tabs(["📁 Upload image", "📷 Camera"])
with tab_up:
    uploaded = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png", "webp"])
with tab_cam:
    captured = st.camera_input("Take a photo")

source = uploaded if uploaded is not None else captured
if source is None:
    st.info("Upload an image or take a photo to start.")
    st.stop()

img = ImageOps.exif_transpose(Image.open(source)).convert("RGB")

# -------------------------------------------------------------- inference
with st.spinner("Detecting food..."):
    result = model.predict(img, conf=conf, iou=iou, imgsz=640, verbose=False)[0]

detections, summary, total = summarize(result)          # uses the original class names
result.names = {i: clean_name(n) for i, n in result.names.items()}   # short labels for drawing
annotated = result.plot(labels=show_labels)[:, :, ::-1]  # BGR -> RGB

# ---------------------------------------------------------------- results
left, right = st.columns([3, 2])
with left:
    st.subheader("Detection result")
    st.image(annotated)

with right:
    st.subheader("Calorie summary")
    if summary.empty:
        st.warning("No food detected. Try lowering the confidence threshold in the sidebar.")
    else:
        m1, m2 = st.columns(2)
        m1.metric("Total calories", f"{total} kcal")
        m2.metric("Items detected", int(summary["count"].sum()))

        table = summary.rename(columns={"food": "Food", "kcal": "kcal per item", "count": "Count",
                                        "avg_conf": "Avg confidence", "subtotal": "Subtotal (kcal)"})
        table["Avg confidence"] = table["Avg confidence"].round(2)
        st.dataframe(table[["Food", "Count", "kcal per item", "Subtotal (kcal)", "Avg confidence"]],
                     hide_index=True)
        st.bar_chart(table.set_index("Food")["Subtotal (kcal)"])

        n_low = int((detections["conf"] < LOW_CONF_FLAG).sum())
        if n_low:
            st.caption(f"⚠️ {n_low} detection(s) have confidence below {LOW_CONF_FLAG:.2f}. "
                       "Check them on the image; the total may be off.")
        st.download_button("Download summary (CSV)", table.to_csv(index=False).encode("utf-8"),
                           file_name="calorie_summary.csv", mime="text/csv")

if not detections.empty:
    with st.expander("All detections"):
        st.dataframe(detections.rename(columns={"food": "Food", "kcal": "kcal per item", "conf": "Confidence"})
                     .round({"Confidence": 3}), hide_index=True)