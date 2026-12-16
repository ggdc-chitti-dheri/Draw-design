import io

import cv2
import numpy as np
import streamlit as st
from PIL import Image
from streamlit_drawable_canvas import st_canvas

SIZE = 500
FABRICS = {"Cotton": "#F2EEE3", "Silk": "#E9D5DA", "Denim": "#3E5C7E", "Velvet": "#4A1630"}


def hex_to_rgb(value):
    return tuple(int(value[i:i + 2], 16) for i in (1, 3, 5))


def make_fabric(name, colour):
    rng = np.random.default_rng(7)
    y, x = np.mgrid[0:SIZE, 0:SIZE]
    if name == "Cotton":      # plain weave
        texture = ((x // 3 + y // 3) % 2) * 12 - 6 + rng.normal(0, 4, (SIZE, SIZE))
    elif name == "Denim":     # diagonal twill
        texture = (((x + y) // 3) % 2) * 22 - 11 + rng.normal(0, 8, (SIZE, SIZE))
    elif name == "Silk":      # soft shine
        texture = 16 * np.sin((x + 2 * y) / 45) + rng.normal(0, 2, (SIZE, SIZE))
    else:                     # velvet pile
        texture = cv2.GaussianBlur(rng.normal(0, 40, (SIZE, SIZE)), (0, 0), 1.5)
    base = np.array(hex_to_rgb(colour), dtype=float)
    return np.clip(base + texture[..., None], 0, 255).astype(np.uint8)


def stitch_pattern(style, spacing):
    """Brightness of each pixel, imitating light on thread."""
    y, x = np.mgrid[0:SIZE, 0:SIZE]
    if style == "Satin":      # long parallel slanted threads
        phase = ((x + y) % spacing) / spacing
        return 0.65 + 0.55 * np.sin(np.pi * phase)
    if style == "Fill":       # short staggered stitches in rows
        phase = (y % spacing) / spacing
        shade = 0.65 + 0.5 * np.sin(np.pi * phase)
        shade[(x + (y // spacing) * 7) % 18 < 2] *= 0.6
        return shade
    # Running: dashes with visible gaps (gaps are marked 0)
    dashes = ((x + y) % (spacing * 4)) < spacing * 3
    return np.where(dashes, 1.0, 0.0)


def embroider(drawing, fabric, style, density):
    mask = drawing[..., 3] > 40
    spacing = 14 - density  # higher density = closer threads
    shade = stitch_pattern(style, spacing)
    if style == "Running":
        mask = mask & (shade > 0)
    result = fabric.astype(float)

    # soft shadow makes the thread look raised
    shadow = np.roll(mask.astype(np.float32), (4, 4), axis=(0, 1))
    shadow = cv2.GaussianBlur(shadow, (0, 0), 2)
    result *= 1 - 0.35 * shadow[..., None]

    thread = drawing[..., :3].astype(float) * shade[..., None]
    result[mask] = thread[mask]
    return np.clip(result, 0, 255).astype(np.uint8)


st.title("Draw your own design")

with st.sidebar:
    fabric_name = st.selectbox("Fabric", list(FABRICS))
    fabric_colour = st.color_picker("Fabric colour", FABRICS[fabric_name], key=f"colour_{fabric_name}")
    thread_colour = st.color_picker("Thread colour", "#D81B60")
    tool = st.selectbox("Tool", ["freedraw", "line", "rect", "circle", "polygon", "transform"])
    width = st.slider("Line thickness", 3, 30, 10)
    filled = st.checkbox("Fill shapes", value=True)
    style = st.radio("Stitch type", ["Satin", "Fill", "Running"])
    density = st.slider("Stitch density", 1, 10, 6)

left, right = st.columns(2)

with left:
    st.subheader("Draw here")
    canvas = st_canvas(
        fill_color=thread_colour if filled else "rgba(0,0,0,0)",
        stroke_color=thread_colour,
        stroke_width=width,
        background_color=fabric_colour,
        drawing_mode=tool,
        height=SIZE,
        width=SIZE,
        key="design_canvas",
    )

with right:
    st.subheader("Embroidery preview")
    data = canvas.image_data
    if data is None or not (data[..., 3] > 40).any():
        st.info("Draw something on the left to see it stitched here.")
    else:
        drawing = cv2.resize(data.astype(np.uint8), (SIZE, SIZE), interpolation=cv2.INTER_NEAREST)
        preview = embroider(drawing, make_fabric(fabric_name, fabric_colour), style, density)
        st.image(preview)
        buffer = io.BytesIO()
        Image.fromarray(preview).save(buffer, format="PNG")
        st.download_button("Download PNG", buffer.getvalue(), "embroidery.png", "image/png")
