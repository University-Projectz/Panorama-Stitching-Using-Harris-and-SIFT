from pathlib import Path

import cv2
import streamlit as st

from src.pipeline import stitch_pair
from src.preprocessing import decode_image

IMAGE_TYPES = ["jpg", "jpeg", "png", "bmp"]
RAW_DIR = Path(__file__).resolve().parent / "Dataset" / "Raw"
SAMPLES = {
    "Flower": ("Flower/1.jpg", "Flower/2.jpg"),
    "Zijing": ("Zijing/medium07.jpg", "Zijing/medium08.jpg"),
    "NSH": ("NSH/medium00.JPG", "NSH/medium01.JPG"),
}


def choose_sample(name):
    """Use a sample pair, and empty the upload boxes by giving them a new key."""
    st.session_state["sample"] = name
    st.session_state["upload_key"] = st.session_state.get("upload_key", 0) + 1


def clear_sample():
    """Go back to uploaded photos."""
    st.session_state["sample"] = None


st.set_page_config(page_title="Panorama Stitching Using Harris and SIFT", layout="wide")
st.title("Panorama Stitching Using Harris and SIFT")
st.write("Upload two overlapping photos of the same scene, or choose a sample pair, to join them into one panorama.")

sample = st.session_state.get("sample")
with st.container(horizontal=True, vertical_alignment="center"):
    st.markdown("**Sample photos:**", width="content")
    for name in SAMPLES:
        st.button(name, on_click=choose_sample, args=(name,))

photos = []                                      # the bytes of each photo, or None
for i, (column, label) in enumerate(zip(st.columns(2), ("First photo", "Second photo"))):
    with column:
        file = st.file_uploader(label, type=IMAGE_TYPES, on_change=clear_sample,
                                key=f"upload_{i}_{st.session_state.get('upload_key', 0)}")
        if sample:
            photo, caption = (RAW_DIR / SAMPLES[sample][i]).read_bytes(), f"{sample} sample"
        else:
            photo, caption = (file.getvalue(), file.name) if file else (None, None)
        if photo:
            st.image(photo, caption=caption, width="stretch")
        photos.append(photo)

# Forget the old result when a photo changes.
if st.session_state.get("photos") != photos:
    st.session_state["photos"] = photos
    st.session_state.pop("result", None)

if st.button("Create panorama", type="primary", disabled=not all(photos)):
    st.session_state.pop("result", None)
    with st.spinner("Creating the panorama…"):
        try:
            st.session_state["result"] = stitch_pair(*[decode_image(photo) for photo in photos])
        except ValueError as error:
            st.error(str(error))

if "result" in st.session_state:
    result = st.session_state["result"]
    st.header("Panorama")
    crop = st.toggle("Crop black borders", value=True)
    panorama = result["cropped"] if crop else result["panorama"]
    st.image(panorama, channels="BGR")
    _, encoded = cv2.imencode(".jpg", panorama)
    st.download_button("Download panorama", encoded.tobytes(), "Panorama.jpg", "image/jpeg")

    with st.expander("How it was made"):
        st.subheader("1. Harris corners")
        for column, number in zip(st.columns(2), (1, 2)):
            column.image(result[f"corners{number}"], channels="BGR", width="stretch",
                         caption=f"Photo {number}: {result['corner_counts'][number - 1]} corners")
        st.subheader("2. Matching with SIFT descriptors and RANSAC")
        st.image(result["matches"], channels="BGR", width="stretch",
                 caption=f"{result['inlier_count']} of {result['match_count']} matches agree "
                         "with the homography (some are drawn)")
        st.subheader("3. Warping and average blending")
        st.image(result["panorama"], channels="BGR", width="stretch", caption="Panorama before cropping")
