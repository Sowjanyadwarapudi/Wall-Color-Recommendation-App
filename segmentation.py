import cv2
import numpy as np
import os


def segment_room(
    image_path,
    output_path="outputs/segmentation_result.jpg"
):
    """
    Improved wall segmentation using OpenCV.

    Returns:
        original   -> original BGR image
        final_mask -> binary wall mask
        segmented  -> image containing detected wall regions
    """

    # ==================================================
    # CHECK IMAGE
    # ==================================================

    if not os.path.exists(image_path):
        raise FileNotFoundError(
            f"Image not found: {image_path}"
        )

    original = cv2.imread(image_path)

    if original is None:
        raise ValueError(
            "Unable to read the image."
        )

    height, width = original.shape[:2]

    # ==================================================
    # RESIZE FOR PROCESSING
    # ==================================================

    max_dimension = 800

    scale = min(
        1.0,
        max_dimension / max(height, width)
    )

    if scale < 1:
        small = cv2.resize(
            original,
            None,
            fx=scale,
            fy=scale,
            interpolation=cv2.INTER_AREA
        )
    else:
        small = original.copy()

    sh, sw = small.shape[:2]

    # ==================================================
    # CONVERT TO LAB
    # ==================================================

    # LAB is more suitable than HSV for comparing
    # perceptual color similarity.

    lab = cv2.cvtColor(
        small,
        cv2.COLOR_BGR2LAB
    )

    blurred = cv2.GaussianBlur(
        lab,
        (9, 9),
        0
    )

    # ==================================================
    # WALL SAMPLE REGIONS
    # ==================================================

    sample_regions = []

    # Upper-middle
    y1 = int(sh * 0.08)
    y2 = int(sh * 0.40)

    x1 = int(sw * 0.20)
    x2 = int(sw * 0.80)

    sample = blurred[y1:y2, x1:x2]

    if sample.size > 0:
        sample_regions.append(
            sample.reshape(-1, 3)
        )

    # Left-middle
    y1 = int(sh * 0.18)
    y2 = int(sh * 0.50)

    x1 = int(sw * 0.03)
    x2 = int(sw * 0.25)

    sample = blurred[y1:y2, x1:x2]

    if sample.size > 0:
        sample_regions.append(
            sample.reshape(-1, 3)
        )

    # Right-middle
    y1 = int(sh * 0.18)
    y2 = int(sh * 0.50)

    x1 = int(sw * 0.75)
    x2 = int(sw * 0.97)

    sample = blurred[y1:y2, x1:x2]

    if sample.size > 0:
        sample_regions.append(
            sample.reshape(-1, 3)
        )

    # ==================================================
    # CHECK SAMPLES
    # ==================================================

    if not sample_regions:
        raise ValueError(
            "Unable to estimate wall color."
        )

    samples = np.vstack(
        sample_regions
    )

    # ==================================================
    # ESTIMATE WALL COLOR
    # ==================================================

    wall_color = np.median(
        samples,
        axis=0
    ).astype(np.float32)

    # ==================================================
    # COLOR DISTANCE
    # ==================================================

    lab_float = blurred.astype(
        np.float32
    )

    difference = np.sqrt(
        np.sum(
            (lab_float - wall_color) ** 2,
            axis=2
        )
    )

    # ==================================================
    # STRICTER COLOR THRESHOLD
    # ==================================================

    # Previous threshold was too permissive.
    # This keeps only pixels reasonably similar
    # to the estimated wall color.

    threshold = np.percentile(
        difference,
        42
    )

    mask = np.zeros(
        (sh, sw),
        dtype=np.uint8
    )

    mask[
        difference <= threshold
    ] = 255

    # ==================================================
    # REMOVE FLOOR
    # ==================================================

    floor_start = int(
        sh * 0.78
    )

    mask[
        floor_start:,
        :
    ] = 0

    # ==================================================
    # REMOVE EXTREME SIDE AREAS
    # ==================================================

    # Prevent small objects near the image borders
    # from becoming large wall regions.

    border = int(sw * 0.02)

    mask[
        :,
        :border
    ] = 0

    mask[
        :,
        sw - border:
    ] = 0

    # ==================================================
    # MORPHOLOGICAL CLEANING
    # ==================================================

    small_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (5, 5)
    )

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_OPEN,
        small_kernel,
        iterations=1
    )

    # ==================================================
    # CLOSE SMALL GAPS
    # ==================================================

    close_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (11, 11)
    )

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        close_kernel,
        iterations=1
    )

    # ==================================================
    # CONNECT WALL AREAS
    # ==================================================

    connect_kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (15, 15)
    )

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        connect_kernel,
        iterations=1
    )

    # ==================================================
    # FIND CONNECTED COMPONENTS
    # ==================================================

    num_labels, labels, stats, centroids = (
        cv2.connectedComponentsWithStats(
            mask,
            connectivity=8
        )
    )

    final_mask_small = np.zeros_like(
        mask
    )

    minimum_area = (
        sh * sw * 0.015
    )

    for label in range(
        1,
        num_labels
    ):

        area = stats[
            label,
            cv2.CC_STAT_AREA
        ]

        if area < minimum_area:
            continue

        x = stats[
            label,
            cv2.CC_STAT_LEFT
        ]

        y = stats[
            label,
            cv2.CC_STAT_TOP
        ]

        w = stats[
            label,
            cv2.CC_STAT_WIDTH
        ]

        h = stats[
            label,
            cv2.CC_STAT_HEIGHT
        ]

        # Keep regions that are reasonably large
        # and located in the upper/middle area.

        if y < sh * 0.65:

            component_mask = (
                labels == label
            ).astype(np.uint8) * 255

            final_mask_small[
                component_mask > 0
            ] = 255

    # ==================================================
    # LIMIT MASK TO WALL AREA
    # ==================================================

    # Keep upper 78% of image only.

    final_mask_small[
        int(sh * 0.80):,
        :
    ] = 0

    # ==================================================
    # SMOOTH MASK
    # ==================================================

    smooth_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (7, 7)
    )

    final_mask_small = cv2.morphologyEx(
        final_mask_small,
        cv2.MORPH_CLOSE,
        smooth_kernel,
        iterations=1
    )

    # ==================================================
    # RESIZE MASK
    # ==================================================

    final_mask = cv2.resize(
        final_mask_small,
        (width, height),
        interpolation=cv2.INTER_NEAREST
    )

    # ==================================================
    # FINAL CLEANUP
    # ==================================================

    final_mask = cv2.GaussianBlur(
        final_mask,
        (5, 5),
        0
    )

    _, final_mask = cv2.threshold(
        final_mask,
        127,
        255,
        cv2.THRESH_BINARY
    )

    # ==================================================
    # CREATE SEGMENTED IMAGE
    # ==================================================

    segmented = cv2.bitwise_and(
        original,
        original,
        mask=final_mask
    )

    # ==================================================
    # SAVE RESULT
    # ==================================================

    os.makedirs(
        "outputs",
        exist_ok=True
    )

    cv2.imwrite(
        output_path,
        segmented
    )

    return (
        original,
        final_mask,
        segmented
    )


# ======================================================
# TEST PROGRAM
# ======================================================

if __name__ == "__main__":

    print(
        "AI Smart Room Wall Color Recommendation"
    )

    print(
        "----------------------------------------"
    )

    image_path = (
        "sample_images/hall.jpg.jpeg"
    )

    output_path = (
        "outputs/segmentation_result.jpg"
    )

    try:

        original, mask, segmented = segment_room(
            image_path,
            output_path
        )

        print(
            "Segmentation completed successfully."
        )

        print(
            "Input image:",
            image_path
        )

        print(
            "Output image:",
            output_path
        )

        cv2.imshow(
            "Original Room",
            original
        )

        cv2.imshow(
            "Wall Mask",
            mask
        )

        cv2.imshow(
            "Wall Segmentation",
            segmented
        )

        print(
            "Press any key to close."
        )

        cv2.waitKey(0)

        cv2.destroyAllWindows()

    except Exception as error:

        print(
            "ERROR:"
        )

        print(error)