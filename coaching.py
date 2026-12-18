# Rules: (flag_name, trigger_when_high, threshold, title, tip)
COACHING_RULES = [
    (
        "Blur", True, 0.50,
        "Photo looks blurry",
        "Hold the camera steady in brighter light or tap the pet's face to lock focus before shooting."
    ),
    (
        "Occlusion", True, 0.55,
        "Something is blocking the pet",
        "Remove cage bars, leashes, or clutter in front of the pet so donors see them clearly."
    ),
    (
        "Collage", True, 0.50,
        "Avoid multi-photo collages",
        "Use a single clean hero photo for the main fundraising card—collages shrink the pet's face."
    ),
    (
        "Info", True, 0.50,
        "Text or watermarks detected",
        "Remove text overlays, borders, or phone numbers from the photo; put details in the bio instead."
    ),
    (
        "Eyes", False, 0.50,
        "Eyes aren't clearly visible",
        "Get down to the pet's eye level and hold a treat near the lens to capture direct eye contact."
    ),
    (
        "Face", False, 0.50,
        "Face isn't prominent",
        "Frame the pet facing forward—clear facial expressions drive stronger donor empathy."
    ),
    (
        "Near", False, 0.45,
        "Pet looks too far away",
        "Step closer or crop tighter so the pet fills at least 50% of the frame."
    ),
    (
        "Subject Focus", False, 0.45,
        "Pet blends into the background",
        "Shoot against a simpler, uncluttered background so the pet stands out immediately."
    ),
]


def get_coaching_tips(flag_probs: dict, max_tips: int = 3):
    issues = []
    for flag, trigger_high, thresh, title, tip in COACHING_RULES:
        prob = flag_probs.get(flag, 0.5)
        if trigger_high and prob >= thresh:
            severity = prob - thresh
            issues.append((severity, flag, prob, title, tip))
        elif (not trigger_high) and prob < thresh:
            severity = thresh - prob
            issues.append((severity, flag, prob, title, tip))

    # Sort by strongest signal first
    issues.sort(key=lambda x: x[0], reverse=True)
    return issues[:max_tips]


def score_tier(score: float):
    if score >= 50:
        return "High Engagement Potential", "green"
    if score >= 35:
        return "Solid — Minor Tweaks Can Help", "orange"
    return "Low Engagement Risk — Retake Recommended", "red"
