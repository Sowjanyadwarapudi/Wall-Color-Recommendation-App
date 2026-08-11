import cv2
import numpy as np
import os

from segmentation import segment_room


def color_distance(color1, color2):
    """Calculate RGB color distance."""
    return np.sqrt(np.sum((np.array(color1) - np.array(color2)) ** 2))


def recommend_colors(average_rgb):
    """
    Recommend suitable wall colors based on
    the detected wall color.
    """

    # Candidate wall colors
    colors = {
        "Warm White": (245, 240, 230),
        "Light Beige": (225, 210, 185),
        "Soft Gray": (210, 210, 205),
        "Sage Green": (175, 190, 165),
        "Dusty Blue": (165, 185, 205),
        "Light Taupe": (200, 185, 165),
        "Soft Peach": (235, 195, 175),
        "Cream": (250, 245, 220),
    }

    # Rank colors by distance from the detected wall color
    ranked = sorted(
        colors.items(),
        key=lambda item: color_distance(average_rgb, item[1])
    )

    return ranked


def create_recommendation_image(
    average_rgb,
    recommendations,
    output_path="outputs/color_recommendations.jpg"
):
    """Create a visual color recommendation image."""

    width = 900
    height = 650

    image = np.ones((height, width, 3), dtype=np.uint8) * 255

    # Title
    cv2.putText(
        image,
        "AI Smart Room Wall Color Recommendations",
        (40, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (30, 30, 30),
        2
    )

    # Detected color
    detected_bgr = tuple(int(x) for x in average_rgb[::-1])

    cv2.rectangle(
        image,
        (40, 80),
        (250, 170),
        detected_bgr,
        -1
    )

    cv2.putText(
        image,
        "Detected Wall",
        (40, 200),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (30, 30, 30),
        2
    )

    cv2.putText(
        image,
        f"RGB: {tuple(average_rgb)}",
        (40, 225),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (30, 30, 30),
        1
    )

    # Recommendations
    y = 280

    for index, (name, rgb) in enumerate(recommendations[:6], start=1):

        bgr = tuple(int(x) for x in rgb[::-1])

        # Color swatch
        cv2.rectangle(
            image,
            (40, y),
            (180, y + 50),
            bgr,
            -1
        )

        # Recommendation number and name
        cv2.putText(
            image,
            f"{index}. {name}",
            (210, y + 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (30, 30, 30),
            2
        )

        cv2.putText(
            image,
            f"RGB: {rgb}",
            (500, y + 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (70, 70, 70),
            1
        )

        y += 60

    os.makedirs("outputs", exist_ok=True)

    cv2.imwrite(output_path, image)

    return output_path


def main():

    print("AI Smart Room Wall Color Recommendation")
    print("----------------------------------------")

    image_path = "sample_images/hall.jpg.jpeg"

    try:

        # Step 1: Segment wall
        original, mask, segmented = segment_room(
            image_path,
            "outputs/segmentation_result.jpg"
        )

        # Step 2: Extract wall pixels
        wall_pixels = original[mask > 0]

        if len(wall_pixels) == 0:
            raise ValueError("No wall region was detected.")

        # Step 3: Calculate average wall color
        average_bgr = np.mean(wall_pixels, axis=0)

        # Convert BGR → RGB
        average_rgb = tuple(
            int(x) for x in average_bgr[::-1]
        )

        print("\nDetected wall color:")
        print("RGB:", average_rgb)

        # Step 4: Generate recommendations
        recommendations = recommend_colors(
            average_rgb
        )

        print("\nRecommended colors:")
        print("--------------------")

        for index, (name, rgb) in enumerate(
            recommendations[:6],
            start=1
        ):
            print(
                f"{index}. {name:15} RGB: {rgb}"
            )

        # Step 5: Create visual output
        output = create_recommendation_image(
            average_rgb,
            recommendations
        )

        print("\nRecommendation image created:")
        print(output)

        print("\nSUCCESS!")

    except Exception as error:

        print("\nERROR:")
        print(error)


if __name__ == "__main__":
    main()