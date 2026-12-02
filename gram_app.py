import pandas as pd
import streamlit as st

from common import (
    BASE_DIR,
    count_per_class,
    get_model,
    plot_result,
    read_image,
    setup_page,
    show_side_by_side,
)

GRAM_MODEL_PATH = BASE_DIR / "best_gramstain.pt"
LOGO_SCALE = 0.6  # size of the logos compared with the other apps (smaller number = smaller logos)

setup_page("i3L Gram Staining Detection", "i3L AI-based Gram Staining Detection", logo_scale=LOGO_SCALE)


def class_probabilities(result, top_k=5):
    probs = result.probs.data.tolist()
    order = sorted(range(len(probs)), key=lambda i: probs[i], reverse=True)
    rows = []
    for i in order[:top_k]:
        rows.append({"Class": result.names[i], "Probability": f"{probs[i]:.1%}"})
    return pd.DataFrame(rows)


def gram_stain_app():
    model = get_model(GRAM_MODEL_PATH)
    if model is None:
        return

    is_classifier = model.task == "classify"
    conf = 0.25
    if not is_classifier:
        conf = st.slider("Confidence threshold", 0.05, 0.95, 0.25, 0.05, key="gram_conf")
    source_img = st.file_uploader(
        "Choose a Gram-stained image...",
        type=("jpg", "jpeg", "png"),
        key="gram_upload",
    )

    if st.button("Detect", key="gram_detect"):
        if source_img is None:
            st.warning("Please upload an image first.")
            return

        img = read_image(source_img)
        result = model.predict(img, conf=conf)[0]
        show_side_by_side(img, plot_result(result))

        if result.probs is not None:
            top_class = result.names[result.probs.top1]
            top_conf = result.probs.top1conf.item()
            st.success(f"Predicted class: **{top_class}** ({top_conf:.1%})")
            st.dataframe(class_probabilities(result), hide_index=True)
            return

        counts = count_per_class(result)
        if counts.empty:
            st.info("No objects detected. Try lowering the confidence threshold.")
        else:
            st.dataframe(counts, hide_index=True)


gram_stain_app()
