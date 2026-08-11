import streamlit as st
import cv2
import numpy as np
import os

from segmentation import segment_room


# ==================================================
# COLOR DISTANCE
# ==================================================

def color_distance(color1, color2):

    return np.sqrt(
        np.sum(
            (np.array(color1) - np.array(color2)) ** 2
        )
    )


# ==================================================
# ROOM-SPECIFIC COLOR RECOMMENDATIONS
# ==================================================

def recommend_colors(average_rgb, room_type):

    # ----------------------------------------------
    # General color palette
    # ----------------------------------------------

    colors = {
        "Warm White": (245, 240, 230),
        "Light Beige": (225, 210, 185),
        "Soft Gray": (210, 210, 205),
        "Cream": (250, 245, 220),
        "Light Taupe": (200, 185, 165),
        "Sage Green": (175, 190, 165),
        "Dusty Blue": (165, 185, 205),
        "Soft Peach": (235, 195, 175),
        "Lavender": (200, 185, 215),
        "Pale Yellow": (245, 235, 175),
        "Terracotta": (200, 130, 100),
        "Sky Blue": (170, 210, 230),
    }


    # ----------------------------------------------
    # Room-specific preferences
    # ----------------------------------------------

    room_preferences = {

        "Bedroom": [
            "Sage Green",
            "Dusty Blue",
            "Lavender",
            "Light Beige",
            "Warm White",
            "Soft Gray",
            "Cream",
            "Light Taupe",
        ],

        "Kitchen": [
            "Warm White",
            "Cream",
            "Soft Gray",
            "Light Beige",
            "Pale Yellow",
            "Sage Green",
            "Sky Blue",
            "Light Taupe",
        ],

        "Bathroom": [
            "Warm White",
            "Soft Gray",
            "Sky Blue",
            "Dusty Blue",
            "Sage Green",
            "Cream",
            "Light Beige",
            "Lavender",
        ],

        "Hall / Living Room": [
            "Light Beige",
            "Warm White",
            "Light Taupe",
            "Soft Gray",
            "Cream",
            "Sage Green",
            "Dusty Blue",
            "Soft Peach",
        ],

        "Dining Room": [
            "Light Beige",
            "Cream",
            "Soft Peach",
            "Terracotta",
            "Warm White",
            "Light Taupe",
            "Sage Green",
            "Pale Yellow",
        ],

        "Kids Room": [
            "Sky Blue",
            "Lavender",
            "Pale Yellow",
            "Soft Peach",
            "Sage Green",
            "Cream",
            "Warm White",
            "Dusty Blue",
        ],

        "Study / Office": [
            "Soft Gray",
            "Sage Green",
            "Dusty Blue",
            "Light Taupe",
            "Warm White",
            "Light Beige",
            "Cream",
        ],
    }


    preferred_colors = room_preferences.get(
        room_type,
        list(colors.keys())
    )


    # ----------------------------------------------
    # Rank colors
    # ----------------------------------------------

    ranked = sorted(
        preferred_colors,
        key=lambda name: color_distance(
            average_rgb,
            colors[name]
        )
    )


    return [
        (name, colors[name])
        for name in ranked
    ]


# ==================================================
# APPLY COLOR TO WALL
# ==================================================

def apply_wall_color(
    original,
    mask,
    selected_rgb,
    strength=0.65
):

    result = original.copy()

    # RGB → BGR
    selected_bgr = np.array(
        selected_rgb[::-1],
        dtype=np.float32
    )

    color_layer = np.zeros_like(
        original,
        dtype=np.float32
    )

    color_layer[:, :] = selected_bgr

    original_float = original.astype(
        np.float32
    )

    blended = (
        original_float * (1 - strength)
        + color_layer * strength
    )

    blended = np.clip(
        blended,
        0,
        255
    ).astype(np.uint8)

    wall = mask > 0

    result[wall] = blended[wall]

    return result


# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="AI Room Color Recommender",
    page_icon="🎨",
    layout="wide"
)


# ==================================================
# HEADER
# ==================================================

st.title(
    "🎨 AI Smart Room Wall Color Recommender"
)

st.write(
    "Upload a room image, select the room type, "
    "and get personalized wall color recommendations."
)

st.divider()


# ==================================================
# INPUTS
# ==================================================

st.subheader("📋 Room Information")


uploaded_file = st.file_uploader(
    "📷 Upload Room Image",
    type=[
        "jpg",
        "jpeg",
        "png"
    ]
)


room_type = st.selectbox(
    "🏠 Select Room Type",
    [
        "Bedroom",
        "Kitchen",
        "Bathroom",
        "Hall / Living Room",
        "Dining Room",
        "Kids Room",
        "Study / Office",
    ]
)


# ==================================================
# ANALYZE BUTTON
# ==================================================

if uploaded_file is not None:

    file_bytes = np.asarray(
        bytearray(
            uploaded_file.getvalue()
        ),
        dtype=np.uint8
    )

    image = cv2.imdecode(
        file_bytes,
        cv2.IMREAD_COLOR
    )

    if image is None:

        st.error(
            "Unable to read the uploaded image."
        )

    else:

        image_rgb = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB
        )

        st.subheader(
            "🏠 Uploaded Room"
        )

        st.image(
            image_rgb,
            use_container_width=True
        )


        if st.button(
            "✨ Analyze Room",
            type="primary"
        ):

            with st.spinner(
                "Analyzing room and generating recommendations..."
            ):

                try:

                    os.makedirs(
                        "temp",
                        exist_ok=True
                    )

                    temp_path = os.path.join(
                        "temp",
                        "uploaded_room.jpg"
                    )

                    cv2.imwrite(
                        temp_path,
                        image
                    )


                    # ------------------------------------------
                    # WALL SEGMENTATION
                    # ------------------------------------------

                    original, mask, segmented = segment_room(
                        temp_path,
                        "outputs/segmentation_result.jpg"
                    )
                    st.subheader("🔍 Wall Segmentation")

                    mask_display = mask.copy()

                    st.image(
                    mask_display,
                    caption="Detected Wall Mask",
                    use_container_width=True
                       )


                    wall_pixels = original[
                        mask > 0
                    ]


                    if len(wall_pixels) == 0:

                        st.error(
                            "No wall region could be detected."
                        )

                        st.stop()


                    # ------------------------------------------
                    # DETECT WALL COLOR
                    # ------------------------------------------

                    average_bgr = np.mean(
                        wall_pixels,
                        axis=0
                    )

                    average_rgb = tuple(
                        int(x)
                        for x in average_bgr[::-1]
                    )


                    # ------------------------------------------
                    # ROOM-SPECIFIC RECOMMENDATIONS
                    # ------------------------------------------

                    recommendations = recommend_colors(
                        average_rgb,
                        room_type
                    )


                    # ------------------------------------------
                    # SAVE RESULTS
                    # ------------------------------------------

                    st.session_state[
                        "original"
                    ] = original

                    st.session_state[
                        "mask"
                    ] = mask

                    st.session_state[
                        "average_rgb"
                    ] = average_rgb

                    st.session_state[
                        "recommendations"
                    ] = recommendations

                    st.session_state[
                        "room_type"
                    ] = room_type


                    st.success(
                        "Room analysis completed successfully!"
                    )


                except Exception as error:

                    st.error(
                        f"Error: {error}"
                    )


# ==================================================
# RESULTS
# ==================================================

if "average_rgb" in st.session_state:

    average_rgb = st.session_state[
        "average_rgb"
    ]

    mask = st.session_state[
        "mask"
    ]

    original = st.session_state[
        "original"
    ]

    recommendations = st.session_state[
        "recommendations"
    ]

    room_type = st.session_state[
        "room_type"
    ]


    # ==================================================
    # ROOM TYPE
    # ==================================================

    st.divider()

    st.subheader(
        f"🏠 {room_type} Color Analysis"
    )


    # ==================================================
    # DETECTED COLOR
    # ==================================================

    st.subheader(
        "🎯 Detected Wall Color"
    )

    color_hex = "#{:02X}{:02X}{:02X}".format(
        *average_rgb
    )

    col1, col2 = st.columns(2)


    with col1:

        st.markdown(
            f"""
            <div style="
                width:220px;
                height:110px;
                background-color:{color_hex};
                border-radius:15px;
                border:1px solid #888;
            "></div>
            """,
            unsafe_allow_html=True
        )


    with col2:

        st.write(
            f"**RGB:** {average_rgb}"
        )

        st.write(
            f"**HEX:** {color_hex}"
        )


    # ==================================================
    # RECOMMENDATIONS
    # ==================================================

    st.divider()

    st.subheader(
        "🎨 Recommended Colors"
    )

    st.write(
        f"Recommendations optimized for: **{room_type}**"
    )


    top_colors = recommendations[:6]


    color_names = [
        name
        for name, rgb in top_colors
    ]


    selected_name = st.selectbox(
        "🎨 Choose a color to preview",
        color_names
    )


    selected_rgb = None


    for name, rgb in top_colors:

        if name == selected_name:

            selected_rgb = rgb

            break


    # ==================================================
    # COLOR SWATCHES
    # ==================================================

    columns = st.columns(3)


    for index, (name, rgb) in enumerate(
        top_colors
    ):

        with columns[index % 3]:

            hex_color = (
                "#{:02X}{:02X}{:02X}"
                .format(*rgb)
            )

            st.markdown(
                f"""
                <div style="
                    background-color:{hex_color};
                    height:80px;
                    border-radius:12px;
                    border:1px solid #777;
                    margin-bottom:8px;
                "></div>
                """,
                unsafe_allow_html=True
            )

            st.markdown(
                f"**{name}**"
            )

            st.caption(
                f"RGB: {rgb}"
            )

            st.caption(
                f"HEX: {hex_color}"
            )


    # ==================================================
    # COLOR INTENSITY
    # ==================================================

    strength = st.slider(
        "🖌️ Color intensity",
        min_value=0.2,
        max_value=1.0,
        value=0.65,
        step=0.05
    )


    # ==================================================
    # PREVIEW
    # ==================================================

    if st.button(
        "👀 Preview Selected Color"
    ):

        preview = apply_wall_color(
            original,
            mask,
            selected_rgb,
            strength
        )


        preview_rgb = cv2.cvtColor(
            preview,
            cv2.COLOR_BGR2RGB
        )


        st.divider()

        st.subheader(
            f"🏠 {selected_name} Room Preview"
        )


        before, after = st.columns(2)


        with before:

            st.write(
                "**Original Room**"
            )

            original_display = cv2.cvtColor(
                original,
                cv2.COLOR_BGR2RGB
            )

            st.image(
                original_display,
                use_container_width=True
            )


        with after:

            st.write(
                f"**{selected_name} Preview**"
            )

            st.image(
                preview_rgb,
                use_container_width=True
            )


        # ==================================================
        # SAVE PREVIEW
        # ==================================================

        os.makedirs(
            "outputs",
            exist_ok=True
        )


        output_path = (
            "outputs/room_color_preview.jpg"
        )


        cv2.imwrite(
            output_path,
            preview
        )


        with open(
            output_path,
            "rb"
        ) as file:

            st.download_button(
                label="⬇️ Download Room Preview",
                data=file,
                file_name="room_color_preview.jpg",
                mime="image/jpeg"
            )


        st.success(
            "🎉 Room color preview generated!"
        )