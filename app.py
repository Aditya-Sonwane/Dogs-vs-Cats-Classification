"""Dog or Cat? Add a photo, get the answer.

Run:  streamlit run app.py
"""
import streamlit as st
from PIL import Image, ImageOps

from src.config import GUARD_PATH, MODEL_PATH, SAMPLES_DIR

st.set_page_config(page_title="Dog or Cat?", page_icon="🐾", layout="centered")

st.markdown("""
<style>
#MainMenu, footer {visibility: hidden;}
.block-container {max-width: 820px; padding-top: 2.2rem; padding-bottom: 3rem;}
.hero {text-align: center; margin-bottom: 1.2rem;}
.hero h1 {font-size: 2.6rem; margin: 0 0 .2rem 0; letter-spacing: -.5px;}
.hero p {color: #7a6a5c; font-size: 1.1rem; margin: 0;}
.verdict {border-radius: 16px; padding: 1.3rem 1.5rem; height: 100%; display: flex; flex-direction: column;
          justify-content: center;}
.verdict .big {font-size: 2rem; font-weight: 800; line-height: 1.15;}
.verdict .small {font-size: .98rem; margin-top: .35rem; opacity: .85;}
.bar {height: 12px; background: rgba(0,0,0,.09); border-radius: 999px; margin-top: .9rem; overflow: hidden;}
.bar > div {height: 100%; border-radius: 999px;}
.dog {background: #fff1e0; color: #8a4a00;}  .dog .bar > div {background: #f97316;}
.cat {background: #efeafd; color: #4c2a9e;}  .cat .bar > div {background: #7c3aed;}
.unsure {background: #fff8d6; color: #7a5b00;}  .unsure .bar > div {background: #eab308;}
.neither {background: #eef1f4; color: #3d4a57;}
[data-testid="stImage"] img {max-height: 380px; object-fit: contain; border-radius: 14px;}
.privacy {text-align: center; color: #9a8b7d; font-size: .85rem; margin-top: 2rem;}
</style>
""", unsafe_allow_html=True)

MAX_PHOTOS = 12
SAMPLES = [("🐱", "cat_1.jpg"), ("🐶", "dog_1.jpg"), ("🐱", "cat_2.jpg"), ("🐶", "dog_2.jpg")]


@st.cache_resource(show_spinner="Getting ready…")
def load_classifier():
    from src.predict import PetClassifier
    return PetClassifier()


def sure(confidence: float) -> str:
    return "over 99% sure" if confidence >= 0.995 else f"{confidence:.0%} sure"


def square(path, size=360):
    """Equal-size thumbnails keep the sample row tidy."""
    return ImageOps.fit(Image.open(path).convert("RGB"), (size, size))


def verdict_html(r: dict) -> str:
    pct = f"{r['confidence']:.0%}"
    bar = f'<div class="bar"><div style="width:{r["confidence"] * 100:.0f}%"></div></div>'
    if r["verdict"] == "dog":
        return f'<div class="verdict dog"><div class="big">🐶 It’s a dog!</div><div class="small">{sure(r["confidence"])}</div>{bar}</div>'
    if r["verdict"] == "cat":
        return f'<div class="verdict cat"><div class="big">🐱 It’s a cat!</div><div class="small">{sure(r["confidence"])}</div>{bar}</div>'
    if r["verdict"] == "unsure":
        guess = "dog" if r["label"] == "dog" else "cat"
        return (f'<div class="verdict unsure"><div class="big">🤔 Not sure</div>'
                f'<div class="small">Maybe a {guess} ({pct}). Try a clearer photo with the animal’s face in view.</div></div>')
    return ('<div class="verdict neither"><div class="big">🧐 No cat or dog here</div>'
            '<div class="small">I couldn’t find a cat or a dog in this photo.</div></div>')


st.markdown('<div class="hero"><h1>🐾 Dog or Cat?</h1><p>Add a photo and find out.</p></div>', unsafe_allow_html=True)

if not (MODEL_PATH.exists() and GUARD_PATH.exists()):
    st.error("The model files are missing. Run `python train.py` first (see the README).")
    st.stop()

tab_upload, tab_camera = st.tabs(["📁  Upload photos", "📷  Take a photo"])
with tab_upload:
    uploads = st.file_uploader("Drop photos here", type=["jpg", "jpeg", "png", "webp"],
                               accept_multiple_files=True, label_visibility="collapsed")
with tab_camera:
    shot = st.camera_input("Take a photo", label_visibility="collapsed")

def choose_sample(fname):
    st.session_state["sample"] = fname


photos = [(f.name, f) for f in uploads[:MAX_PHOTOS]]
if shot is not None:
    photos.append(("Camera photo", shot))
if len(uploads) > MAX_PHOTOS:
    st.info(f"Showing the first {MAX_PHOTOS} photos.")
if photos:
    st.session_state.pop("sample", None)                          # a real photo replaces any example
elif st.session_state.get("sample"):
    photos = [(st.session_state["sample"], str(SAMPLES_DIR / st.session_state["sample"]))]

if photos:
    classifier = load_classifier()
    st.write("")
    for name, source in photos:
        try:
            result = classifier.predict(source)
            if hasattr(source, "seek"):
                source.seek(0)
            image = ImageOps.exif_transpose(Image.open(source)).convert("RGB")
        except Exception:
            st.warning(f"Sorry, I couldn’t read “{name}”. Please try a JPG or PNG photo.")
            continue
        left, right = st.columns([1, 1.2], gap="medium", vertical_alignment="center")
        left.image(image, use_container_width=True)
        right.markdown(verdict_html(result), unsafe_allow_html=True)
        st.write("")

if not (uploads or shot is not None):                            # examples for first-time visitors
    st.markdown("**No photo handy? Try one of these:**" if not st.session_state.get("sample")
                else "**Try another:**")
    cols = st.columns(len(SAMPLES))
    for i, (col, (icon, fname)) in enumerate(zip(cols, SAMPLES)):
        col.image(square(SAMPLES_DIR / fname), use_container_width=True)
        col.button(f"{icon} Try this", key=f"sample{i}", use_container_width=True,
                   on_click=choose_sample, args=(fname,))

st.markdown('<div class="privacy">🔒 Your photos are checked on the spot and never saved.</div>',
            unsafe_allow_html=True)
