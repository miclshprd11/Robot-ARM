import cv2
import numpy as np

# ============================================================
# CAMERA SETTINGS
# ============================================================

# Camera index:
# 0 usually means built-in laptop webcam.
# 1, 2, etc. may be USB cameras.
#
# If it uses the wrong camera, change this to 1, 2, 3...
CAMERA_ID = 0


# ============================================================
# DETECTION PARAMETERS
# ============================================================

# You will only ever have 6 blocks max.
# After detecting possible blocks, the code keeps only the 6 largest.
MAX_BLOCKS = 6

# Minimum contour area allowed.
#
# Increase this if:
# - tiny reflections/noise are being detected as blocks
#
# Decrease this if:
# - real blocks are being missed
MIN_AREA = 125

# Maximum contour area allowed.
#
# Decrease this if:
# - large background objects are being detected as blocks
#
# Increase this if:
# - close-up blocks are being ignored
MAX_AREA = 100000

# How close block centers must be in the x-direction to count as one stack.
#
# Increase this if:
# - blocks in the same stack are being split into separate stacks
#
# Decrease this if:
# - separate stacks are being merged together
X_STACK_TOLERANCE = 50


# ============================================================
# HSV COLOR RANGES
# ============================================================
#
# OpenCV HSV ranges:
# H = Hue        0 to 180
# S = Saturation 0 to 255
# V = Value      0 to 255
#
# Format:
# "ColorLetter": [((H_min, S_min, V_min), (H_max, S_max, V_max))]
#
# Tuning rules:
#
# If a color is missing:
# - widen H range
# - lower S_min
# - lower V_min
#
# If a color detects too much background:
# - narrow H range
# - raise S_min
# - raise V_min
#
# If orange is detected as red:
# - lower red H_max
# - raise orange H_min
# - make sure red and orange hue ranges do not overlap
#
# If green is missing:
# - lower S_min and V_min first
# - then widen H range
#
# Because red wraps around the HSV hue wheel, red usually needs two ranges:
# one near H=0 and one near H=180.

COLOR_RANGES = {
    # Yellow block
    #
    # If yellow is missing:
    # - try lowering S/V: ((22, 80, 80), (34, 255, 255))
    #
    # If orange is detected as yellow:
    # - raise lower H from 22 to 24
    "Y": [((22, 110, 110), (32, 255, 255))],

    # Red block
    #
    # Red is split into two ranges because red wraps around hue 0/180.
    #
    # If orange is detected as red:
    # - reduce first upper hue from 8 to 6
    # - increase S_min/V_min
    #
    # If red is missing:
    # - widen to ((0, 90, 80), (10, 255, 255))
    "R": [
        ((0, 120, 120), (8, 255, 255)),
        ((170, 120, 120), (180, 255, 255))
    ],

    # Blue block
    #
    # If blue is missing:
    # - widen H to 90-130
    # - lower S/V
    #
    # If dark background is detected as blue:
    # - raise S_min and V_min
    "B": [((95, 80, 80), (125, 255, 255))],

    # Orange block
    #
    # Keep this separate from red.
    #
    # If orange is detected as red:
    # - make red end lower, like H=6
    # - make orange start higher, like H=10
    #
    # If orange is missing:
    # - try ((6, 100, 100), (20, 255, 255))
    "O": [((8, 140, 140), (18, 255, 255))],

    # Green block
    #
    # This range is intentionally wide because your green block was
    # being missed in shadow.
    #
    # If green is still missing:
    # - try lowering S/V even more: ((30, 20, 20), (100, 255, 255))
    #
    # If green detects too much background/plant/reflection:
    # - raise S_min/V_min
    # - narrow H, for example: ((45, 70, 50), (85, 255, 255))
    "G": [((30, 30, 30), (95, 255, 255))],

    # Purple block
    #
    # If purple is missing:
    # - lower S/V
    # - widen H to 125-165
    #
    # If blue is detected as purple:
    # - raise lower H from 135 to 140
    "P": [((135, 60, 60), (155, 255, 255))]
}


def detect_blocks(frame):
    """
    Finds colored block candidates in the camera image.

    Returns a list of dictionaries like:
    {
        "color": "R",
        "x": 100,
        "y": 200,
        "w": 50,
        "h": 50,
        "cx": 125,
        "cy": 225,
        "area": 2500
    }
    """

    # Convert camera image from BGR to HSV.
    # HSV is better than RGB/BGR for color detection.
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    detections = []

    # Loop through each color range.
    for color, ranges in COLOR_RANGES.items():

        # Start with a blank mask.
        # White pixels will mean "this pixel matches the color."
        mask = np.zeros(hsv.shape[:2], dtype=np.uint8)

        # Some colors, like red, have multiple HSV ranges.
        for lower, upper in ranges:
            lower = np.array(lower)
            upper = np.array(upper)

            # Create a mask for pixels inside this HSV range.
            mask |= cv2.inRange(hsv, lower, upper)

        # Clean up the mask.
        #
        # MORPH_OPEN removes small specks/noise.
        # MORPH_CLOSE fills small holes inside detected regions.
        #
        # Tuning:
        # - Larger kernel removes more noise but can erase small blocks.
        # - Smaller kernel preserves details but may keep noise.
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        # Save mask image for tuning/debugging.
        #
        # A good mask should show only that color block in white.
        # Everything else should be black.
        cv2.imwrite(f"mask_{color}.jpg", mask)

        # Find connected white regions in the mask.
        contours, _ = cv2.findContours(
            mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        for c in contours:
            area = cv2.contourArea(c)

            # Ignore regions that are too small or too large.
            if area < MIN_AREA or area > MAX_AREA:
                continue

            # Bounding rectangle around the detected region.
            x, y, w, h = cv2.boundingRect(c)

            # Width/height ratio.
            # A cube should look roughly box-like, but perspective and stacking
            # can make it imperfect.
            aspect = w / float(h)

            # Filter out very skinny or very wide shapes.
            #
            # If real blocks are rejected:
            # - loosen this range, e.g. 0.25 to 3.0
            #
            # If non-block objects are accepted:
            # - tighten this range, e.g. 0.6 to 1.6
            if aspect < 0.35 or aspect > 2.5:
                continue

            # Store useful information about the detection.
            detections.append({
                "color": color,
                "x": x,
                "y": y,
                "w": w,
                "h": h,
                "cx": x + w / 2,
                "cy": y + h / 2,
                "area": area,
            })

    # Sort by area, biggest first.
    # This helps remove tiny false detections.
    detections.sort(key=lambda b: b["area"], reverse=True)

    # Only keep the largest MAX_BLOCKS detections.
    return detections[:MAX_BLOCKS]


def group_into_stacks(blocks):
    """
    Groups detected blocks into vertical stacks.

    The output is bottom-to-top for each stack.

    Example:
    If blue is on red and red is on yellow:

    [["Y", "R", "B"]]
    """

    # Sort all detected blocks left-to-right.
    blocks = sorted(blocks, key=lambda b: b["cx"])

    stacks = []

    for block in blocks:
        best_stack = None
        best_dist = 999999

        # Try to place this block into an existing stack.
        for stack in stacks:

            # Average x-position of the current stack.
            avg_x = sum(b["cx"] for b in stack) / len(stack)

            # Distance from this block to that stack's center.
            dist = abs(block["cx"] - avg_x)

            # If close enough in x, treat it as part of that stack.
            if dist < best_dist and dist < X_STACK_TOLERANCE:
                best_stack = stack
                best_dist = dist

        # If no stack matched, create a new stack.
        if best_stack is None:
            stacks.append([block])
        else:
            best_stack.append(block)

    # Sort stacks left-to-right.
    stacks.sort(key=lambda s: sum(b["cx"] for b in s) / len(s))

    state = []

    for stack in stacks:
        # Image y increases downward.
        #
        # Larger cy = lower in the image = lower block.
        # So reverse=True gives bottom-to-top order.
        stack.sort(key=lambda b: b["cy"], reverse=True)

        # Keep only the color letters.
        state.append([b["color"] for b in stack])

    return state


def draw_debug(frame, blocks, state):
    """
    Saves an annotated image showing detected blocks and final state.

    Output file:
    debug_blocks.jpg
    """

    debug = frame.copy()

    for b in blocks:
        x, y, w, h = b["x"], b["y"], b["w"], b["h"]

        # Draw bounding box.
        cv2.rectangle(
            debug,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            2
        )

        # Draw center point.
        cv2.circle(
            debug,
            (int(b["cx"]), int(b["cy"])),
            5,
            (0, 0, 255),
            -1
        )

        # Label with color and contour area.
        label = f'{b["color"]} {int(b["area"])}'

        cv2.putText(
            debug,
            label,
            (x, max(20, y - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 0),
            2,
        )

    # Draw final stack state in top-left corner.
    cv2.putText(
        debug,
        str(state),
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2,
    )

    cv2.imwrite("debug_blocks.jpg", debug)


def get_block_state():
    """
    Captures one camera frame, detects blocks, groups them into stacks,
    saves debug images, and returns:

    state, blocks

    state example:
    [["Y", "R", "B"], ["O", "G", "P"]]
    """

    cap = cv2.VideoCapture(CAMERA_ID)

    if not cap.isOpened():
        raise RuntimeError("Could not open camera")

    # Let camera exposure/white balance settle.
    #
    # Increase this if the first image is too dark or color-shifted.
    for _ in range(20):
        cap.read()

    success, frame = cap.read()
    cap.release()

    if not success:
        raise RuntimeError("Camera read failed")

    # Save raw image before detection.
    cv2.imwrite("raw_camera.jpg", frame)

    blocks = detect_blocks(frame)
    state = group_into_stacks(blocks)

    draw_debug(frame, blocks, state)

    return state, blocks


if __name__ == "__main__":
    state, blocks = get_block_state()

    print("Detected blocks:")
    for b in blocks:
        print(b)

    print()
    print("Detected state:")
    print(state)

    print()
    print("Saved images:")
    print("raw_camera.jpg")
    print("debug_blocks.jpg")
    print("mask_Y.jpg")
    print("mask_R.jpg")
    print("mask_B.jpg")
    print("mask_O.jpg")
    print("mask_G.jpg")
    print("mask_P.jpg")