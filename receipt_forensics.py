"""
Cafe Payment Receipt Forensics Engine (v2)
==========================================
Rule-Based Expert System for detecting tampered payment screenshots.
Uses OpenCV, PyTesseract, Pandas, NumPy, Matplotlib.

Patches applied:
  V1: Spatial bounding-box targeting (replaces sequential indexing)
  V2: Dual-band variance + kurtosis/skew + edge density
  V3: Fuzzy currency anchor matching with OCR substitution map
  V4: Multi-anchor consensus font ratio
  V5: Multi-signal app detection scoring
  V6: Layout topology validation
"""

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import pytesseract
import re
import os

# ============================================================
# APP PROFILES (V4/V5: extended with reference_anchors & ui_keywords)
# ============================================================
APP_PROFILES = {
    "easypaisa": {
        "currency_anchor": "Rs",
        "bottom_anchor": "Receipt",
        "font_min": 0.42,
        "font_max": 0.48,
        "check_decimals": True,
        "baseline_tolerance": 4,
        "reference_anchors": ["Receipt"],
        "ui_keywords": ["transaction", "receipt", "telenor", "easypaisa", "paid"],
        "currency_y_range": (0.10, 0.65),
        "bottom_y_range": (0.30, 0.95),
    },
    "nayapay": {
        "currency_anchor": "Rs.",
        "bottom_anchor": "CLOSE",
        "font_min": 0.33,
        "font_max": 0.39,
        "check_decimals": False,
        "baseline_tolerance": 0,
        "reference_anchors": ["CLOSE"],
        "ui_keywords": ["done!", "close", "sent", "transfer", "nayapay"],
        "currency_y_range": (0.10, 0.65),
        "bottom_y_range": (0.30, 0.95),
    },
    "sadapay": {
        "currency_anchor": "Rs.",
        "bottom_anchor": "PKT",
        "font_min": 0.51,
        "font_max": 0.57,
        "check_decimals": False,
        "baseline_tolerance": 0,
        "reference_anchors": ["PKT"],
        "ui_keywords": ["sadapay", "completed", "transaction", "pkt"],
        "currency_y_range": (0.10, 0.65),
        "bottom_y_range": (0.30, 0.95),
    },
}


# ============================================================
# V3: Fuzzy Currency Anchor Matching
# ============================================================
def find_currency_anchor(layout_df, anchor_pattern):
    """
    Finds the currency anchor using fuzzy matching that accounts
    for common OCR substitution errors (e.g., 's' -> '5').
    Returns list of (index, row) tuples.
    """
    ocr_subs = {
        's': '[s5]', 'S': '[S5]',
        'o': '[0Oo]', 'O': '[0Oo]', '0': '[0Oo]',
        '1': '[1Il|]', 'l': '[1Il|]', 'I': '[1Il|]',
        '.': '[.,]',
    }

    fuzzy = ''
    for ch in anchor_pattern:
        fuzzy += ocr_subs.get(ch, re.escape(ch))

    # Short anchors (<=3 chars) must be the entire word
    if len(anchor_pattern) <= 3:
        fuzzy = f'^{fuzzy}\\.?$'
    else:
        fuzzy = f'^{fuzzy}'

    matches = []
    for idx, row in layout_df.iterrows():
        word = str(row['Word']).strip()
        if re.match(fuzzy, word, re.IGNORECASE):
            matches.append((idx, row))
    return matches


# ============================================================
# V1: Spatial Bounding-Box Proximity Search
# ============================================================
def find_amount_by_spatial_proximity(layout_df, anchor_row,
                                     search_direction='right',
                                     corridor_height_ratio=1.5):
    """
    Finds the amount word spatially adjacent to the currency anchor
    instead of relying on DataFrame row order (iloc[rs_idx + 1]).

    search_direction:
        'right' – same line, to the right of anchor
        'below' – next line below anchor
    """
    ax = int(anchor_row['X_Coordinate'])
    ay = int(anchor_row['Y_Coordinate'])
    aw = int(anchor_row['Width'])
    ah = int(anchor_row['Height'])
    corridor_h = ah * corridor_height_ratio

    candidates = []
    for idx, row in layout_df.iterrows():
        if idx == anchor_row.name:
            continue
        rx = int(row['X_Coordinate'])
        ry = int(row['Y_Coordinate'])
        rw = int(row['Width'])
        rh = int(row['Height'])

        if search_direction == 'right':
            # To the right of anchor, vertically within corridor
            if rx > (ax + aw * 0.5):
                v_center_diff = abs((ry + rh / 2) - (ay + ah / 2))
                if v_center_diff < corridor_h:
                    distance = rx - (ax + aw)
                    if distance >= -5:  # small overlap tolerance
                        candidates.append((max(0, distance), idx, row))

        elif search_direction == 'below':
            # Below anchor, horizontally overlapping
            if ry > ay:
                h_center_diff = abs((rx + rw / 2) - (ax + aw / 2))
                if h_center_diff < aw * 2:
                    distance = ry - (ay + ah)
                    if distance >= -5:
                        candidates.append((max(0, distance), idx, row))

    if not candidates:
        return None
    candidates.sort(key=lambda c: c[0])
    return candidates[0][2]  # return the row Series


def find_decimal_by_spatial_proximity(layout_df, amount_row):
    """Find the decimal portion spatially to the right of the main amount."""
    return find_amount_by_spatial_proximity(
        layout_df, amount_row, search_direction='right', corridor_height_ratio=1.2
    )


# ============================================================
# V5: Multi-Signal App Detection
# ============================================================
def detect_banking_app(layout_df):
    """
    Enhanced app detection using multiple signals beyond just app name.
    Uses a scoring system so cropped screenshots (without the app name
    visible) can still be identified via UI keyword fingerprints.
    """
    text_data = " ".join(layout_df['Word'].astype(str).tolist()).lower()

    scores = {app: 0 for app in APP_PROFILES}

    for app_name, profile in APP_PROFILES.items():
        # Signal 1: App name in text (strong)
        if app_name in text_data:
            scores[app_name] += 5

        # Signal 2: Currency anchor format
        anchor = profile['currency_anchor'].lower()
        if anchor in text_data:
            scores[app_name] += 2

        # Signal 3: Bottom anchor present
        if profile['bottom_anchor'].lower() in text_data:
            scores[app_name] += 3

        # Signal 4: UI keyword fingerprints
        for kw in profile.get('ui_keywords', []):
            if kw.lower() in text_data:
                scores[app_name] += 1

    best_app = max(scores, key=scores.get)
    if scores[best_app] >= 3:
        return best_app
    return "unknown"


# ============================================================
# V2: Dual-Band Background Variance + Edge Density
# ============================================================
def _compute_kurtosis_skew(pixels):
    """Pure-NumPy kurtosis and skewness (no scipy dependency)."""
    n = len(pixels)
    if n < 4:
        return 0.0, 0.0
    mean = np.mean(pixels)
    std = np.std(pixels)
    if std == 0:
        return 0.0, 0.0
    m3 = np.mean(((pixels - mean) / std) ** 3)
    m4 = np.mean(((pixels - mean) / std) ** 4)
    return float(m4), float(m3)  # kurtosis, skewness


def check_edge_consistency(gray_roi, text_mask):
    """
    V2b: Morphological edge density cross-check.
    Genuine rendered text has sharp, consistent edge transitions.
    Tampered text often has softer/double edges.
    """
    edges = cv2.Canny(gray_roi, 50, 150)
    inv_mask = cv2.bitwise_not(text_mask)

    text_edge_px = np.count_nonzero(cv2.bitwise_and(edges, inv_mask))
    bg_edge_px = np.count_nonzero(cv2.bitwise_and(edges, text_mask))

    text_area = max(1, np.count_nonzero(inv_mask))
    bg_area = max(1, np.count_nonzero(text_mask))

    text_edge_density = text_edge_px / text_area
    bg_edge_density = bg_edge_px / bg_area

    edge_ratio = text_edge_density / bg_edge_density if bg_edge_density > 0 else float('inf')
    return edge_ratio, text_edge_density, bg_edge_density


def audit_background_noise(image, layout_df,
                           low_threshold=1.5,
                           high_threshold=80.0):
    """
    V2: Enhanced background integrity audit.
    - Band 1 (< low_threshold): flat digital brush erasure
    - Kurtosis/skew check: detect synthetic Gaussian noise injection
    - Edge consistency: structural cross-check
    Preserves the 3-panel Matplotlib histogram visualization.
    """
    print("--- Starting Background Integrity Audit (v2) ---")

    try:
        # Locate amount using V3 + V1
        anchor_matches = find_currency_anchor(layout_df, "Rs")
        if not anchor_matches:
            anchor_matches = find_currency_anchor(layout_df, "Rs.")
        if not anchor_matches:
            return "INCONCLUSIVE", "Could not locate currency anchor."

        anchor_idx, anchor_row = anchor_matches[0]
        amount_row = find_amount_by_spatial_proximity(layout_df, anchor_row)

        if amount_row is None:
            return "INCONCLUSIVE", "Could not locate amount spatially."

        # Tripwire
        if str(amount_row['Word']).isalpha():
            return "TAMPERED", (
                f"OCR bypassed amount and read '{amount_row['Word']}'. "
                "Font anti-aliasing washed out during binarization."
            )

        x = int(amount_row['X_Coordinate'])
        y = int(amount_row['Y_Coordinate'])
        w = int(amount_row['Width'])
        h = int(amount_row['Height'])

    except Exception as e:
        return "INCONCLUSIVE", f"Amount location error: {e}"

    # ROI extraction
    padding = 15
    y1 = max(0, y - padding)
    y2 = min(image.shape[0], y + h + padding)
    x1 = max(0, x - padding)
    x2 = min(image.shape[1], x + w + padding)

    roi = image[y1:y2, x1:x2]
    if roi.size == 0:
        return "INCONCLUSIVE", "ROI is empty."

    gray_roi = cv2.cvtColor(roi, cv2.COLOR_RGB2GRAY) if len(roi.shape) == 3 else roi.copy()

    # Otsu mask to isolate background
    _, text_mask = cv2.threshold(gray_roi, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    background_pixels = gray_roi[text_mask > 128].astype(np.float64)

    if len(background_pixels) < 10:
        return "INCONCLUSIVE", "Too few background pixels to analyze."

    bg_variance = np.var(background_pixels)
    bg_kurtosis, bg_skew = _compute_kurtosis_skew(background_pixels)

    # Edge consistency
    edge_ratio, _, bg_edge_density = check_edge_consistency(gray_roi, text_mask)

    # ---- Visualization (preserved 3-panel histogram) ----
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))

    if len(roi.shape) == 3:
        axes[0].imshow(cv2.cvtColor(roi, cv2.COLOR_BGR2RGB))
    else:
        axes[0].imshow(roi, cmap='gray')
    axes[0].set_title("1. Padded ROI")
    axes[0].axis('off')

    axes[1].imshow(text_mask, cmap='gray')
    axes[1].set_title("2. Background Mask")
    axes[1].axis('off')

    axes[2].hist(background_pixels, bins=20, color='teal', alpha=0.7, log=True)
    axes[2].set_xlim(0, 256)
    axes[2].set_title(f"3. Var={bg_variance:.2f}  Kurt={bg_kurtosis:.1f}  Skew={bg_skew:.2f}")
    axes[2].set_xlabel("Pixel Intensity")
    axes[2].set_ylabel("Frequency (Log)")

    plt.tight_layout()
    plt.show()

    print(f"  Variance : {bg_variance:.2f}  (threshold: {low_threshold})")
    print(f"  Kurtosis : {bg_kurtosis:.2f}")
    print(f"  Skewness : {bg_skew:.2f}")
    print(f"  Edge Ratio (text/bg): {edge_ratio:.2f}")

    # ---- Verdict Logic ----
    # Check 1: Flat brush erasure
    if bg_variance < low_threshold:
        return "TAMPERED", f"Flat background (var={bg_variance:.2f}). Digital brush erasure."

    # Check 2: Synthetic Gaussian noise (kurtosis ~3, skew ~0)
    if (bg_variance >= low_threshold and bg_variance < high_threshold
            and abs(bg_kurtosis - 3.0) < 0.5 and abs(bg_skew) < 0.3):
        return "SUSPICIOUS", (
            f"Noise resembles synthetic Gaussian "
            f"(var={bg_variance:.2f}, kurt={bg_kurtosis:.2f}, skew={bg_skew:.2f})"
        )

    return "GENUINE", f"Background noise natural (var={bg_variance:.2f})"


# ============================================================
# V4: Multi-Anchor Consensus Font Ratio
# ============================================================
def compute_font_ratio_consensus(layout_df, amount_row, profile):
    """
    Computes font density ratio against multiple stable UI anchors
    and returns the median for robustness.
    Also flags if anchors disagree (possible selective tampering).
    """
    reference_anchors = profile.get('reference_anchors', [profile['bottom_anchor']])
    amount_h = int(amount_row['Height'])
    if amount_h <= 0:
        return None, "Amount height is zero", None

    ratios = []
    for anchor_text in reference_anchors:
        matches = layout_df[
            layout_df['Word'].str.contains(anchor_text, case=False, na=False)
        ]
        for _, arow in matches.iterrows():
            ah = int(arow['Height'])
            if ah > 0:
                ratios.append(ah / amount_h)

    if not ratios:
        return None, "No reference anchors found", None

    median_ratio = float(np.median(ratios))
    std_ratio = float(np.std(ratios)) if len(ratios) > 1 else 0.0

    warning = None
    if std_ratio > 0.05 and len(ratios) >= 3:
        warning = f"Anchor ratios inconsistent (std={std_ratio:.3f})"

    info = f"Consensus from {len(ratios)} anchor(s), std={std_ratio:.3f}"
    return median_ratio, info, warning


# ============================================================
# V6: Layout Topology Validation
# ============================================================
def validate_layout_topology(layout_df, profile):
    """
    Verifies that key UI elements appear in the expected spatial order.
    Currency anchor should be ABOVE the bottom anchor and within
    expected Y-coordinate ratios.
    """
    currency_matches = find_currency_anchor(layout_df, profile['currency_anchor'])
    bottom_rows = layout_df[
        layout_df['Word'].str.contains(profile['bottom_anchor'], case=False, na=False)
    ]

    if not currency_matches:
        return False, "Missing currency anchor"
    if bottom_rows.empty:
        return False, "Missing bottom anchor"

    currency_y = int(currency_matches[0][1]['Y_Coordinate'])
    bottom_y = int(bottom_rows.iloc[0]['Y_Coordinate'])

    if currency_y >= bottom_y:
        return False, "Currency anchor is BELOW bottom anchor (impossible in genuine receipt)"

    # Check relative vertical positioning
    img_height = int(layout_df['Y_Coordinate'].max() + layout_df['Height'].max())
    if img_height <= 0:
        return False, "Cannot determine image height"

    cr = currency_y / img_height
    br = bottom_y / img_height

    exp_cr = profile.get('currency_y_range', (0.15, 0.65))
    exp_br = profile.get('bottom_y_range', (0.50, 0.95))

    if not (exp_cr[0] <= cr <= exp_cr[1]):
        return False, f"Currency anchor at unexpected Y position ({cr:.2f})"

    if not (exp_br[0] <= br <= exp_br[1]):
        return False, f"Bottom anchor at unexpected Y position ({br:.2f})"

    return True, "Layout topology matches template"


# ============================================================
# PREPROCESSING HELPERS
# ============================================================
def preprocess_image(image_path, target_width=800):
    """Load, scale to target_width, convert BGR->RGB."""
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Cannot load image: {image_path}")
    h, w = img.shape[:2]
    scale = target_width / w
    new_h = int(h * scale)
    img = cv2.resize(img, (target_width, new_h), interpolation=cv2.INTER_AREA)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img_rgb


def extract_layout(img_rgb):
    """Run Tesseract OCR and return a cleaned layout DataFrame."""
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    data = pytesseract.image_to_data(binary, config='--psm 6', output_type=pytesseract.Output.DICT)
    rows = []
    for i in range(len(data['text'])):
        word = data['text'][i].strip()
        if word:
            rows.append({
                'Word': word,
                'X_Coordinate': data['left'][i],
                'Y_Coordinate': data['top'][i],
                'Width': data['width'][i],
                'Height': data['height'][i],
            })
    return pd.DataFrame(rows)


# ============================================================
# MASTER FRAUD REPORT (v2)
# ============================================================
def generate_fraud_report(image_path, layout_df, processed_img):
    """
    Master audit engine incorporating all 6 vulnerability patches.
    """
    print("=" * 55)
    print("     CAFE PAYMENT FRAUD AUDIT REPORT  (v2)")
    print("=" * 55)

    # --- ROUTING (V5) ---
    app_name = detect_banking_app(layout_df)
    if app_name == "unknown":
        print(" [ERROR] Unrecognized receipt. Cannot load profile.")
        print("=" * 55)
        return
    profile = APP_PROFILES[app_name]
    print(f" Detected App Profile: [{app_name.upper()}]")
    print("-" * 55)

    score = 0
    flags = []
    total_checks = 3 if profile['check_decimals'] else 2
    total_checks += 1  # V6: topology check

    try:
        # --- V6: LAYOUT TOPOLOGY ---
        topo_ok, topo_msg = validate_layout_topology(layout_df, profile)
        if topo_ok:
            print(f"[PASS] Layout Topology ({topo_msg})")
            score += 1
        else:
            print(f"[FAIL] Layout Topology ({topo_msg})")
            flags.append(topo_msg)

        # --- V3: LOCATE CURRENCY ANCHOR ---
        anchor_matches = find_currency_anchor(layout_df, profile['currency_anchor'])
        if not anchor_matches:
            raise ValueError(f"Currency anchor '{profile['currency_anchor']}' not found")
        anchor_idx, anchor_row = anchor_matches[0]

        # --- V1: LOCATE AMOUNT SPATIALLY ---
        amount_row = find_amount_by_spatial_proximity(layout_df, anchor_row)
        if amount_row is None:
            raise ValueError("Could not find amount near currency anchor")

        # --- TRIPWIRE ---
        if str(amount_row['Word']).isalpha():
            print("[FAIL] Tripwire: Unreadable Amount Geometry")
            flags.append(
                f"OCR bypassed amount, read '{amount_row['Word']}'. "
                "Severe font anti-aliasing mismatch."
            )
            score -= 10

        # --- V3: LOCATE BOTTOM ANCHOR ---
        bottom_matches = layout_df[
            layout_df['Word'].str.contains(profile['bottom_anchor'], case=False, na=False)
        ]
        if bottom_matches.empty:
            raise ValueError(f"Bottom anchor '{profile['bottom_anchor']}' not found")
        bottom_anchor_row = bottom_matches.iloc[0]

        # --- TEST 1: SPATIAL ALIGNMENT (V1 for decimal too) ---
        if profile['check_decimals']:
            decimal_row = find_decimal_by_spatial_proximity(layout_df, amount_row)
            if decimal_row is not None:
                main_bl = int(amount_row['Y_Coordinate']) + int(amount_row['Height'])
                dec_bl = int(decimal_row['Y_Coordinate']) + int(decimal_row['Height'])
                gap = abs(main_bl - dec_bl)
                if gap <= profile['baseline_tolerance']:
                    print(f"[PASS] Spatial Alignment (Gap: {gap}px)")
                    score += 1
                else:
                    print(f"[FAIL] Spatial Alignment (Gap: {gap}px)")
                    flags.append(f"Baselines misaligned by {gap}px.")
            else:
                print("[SKIP] Spatial Alignment (decimal not found spatially)")
        else:
            print("[SKIP] Spatial Alignment (not applicable)")

        # --- TEST 2: BACKGROUND INTEGRITY (V2) ---
        verdict, reason = audit_background_noise(processed_img, layout_df)
        if verdict == "GENUINE":
            print("[PASS] Background Integrity")
            score += 1
        elif verdict == "SUSPICIOUS":
            print(f"[WARN] Background Integrity ({reason})")
            flags.append(reason)
        else:
            print(f"[FAIL] Background Integrity")
            flags.append(reason)

        # --- TEST 3: FONT DENSITY RATIO (V4) ---
        median_ratio, ratio_info, ratio_warning = compute_font_ratio_consensus(
            layout_df, amount_row, profile
        )
        if median_ratio is not None:
            print(f"   --> [CALIBRATION] Font Ratio: {median_ratio:.4f}  ({ratio_info})")
            if ratio_warning:
                print(f"   --> [WARNING] {ratio_warning}")
                flags.append(ratio_warning)

            if profile['font_min'] <= median_ratio <= profile['font_max']:
                print(f"[PASS] Font Density Ratio ({median_ratio:.2f})")
                score += 1
            else:
                print(f"[FAIL] Font Density Ratio ({median_ratio:.2f})")
                flags.append(
                    f"Amount text thickness mismatch (Ratio: {median_ratio:.2f}, "
                    f"expected {profile['font_min']:.2f}-{profile['font_max']:.2f})."
                )
        else:
            print(f"[SKIP] Font Density Ratio ({ratio_info})")

    except Exception as e:
        print(f"\n[ERROR] Audit aborted: {e}")
        return

    # --- FINAL VERDICT ---
    print("-" * 55)
    if score >= total_checks:
        print(" FINAL VERDICT: ✅ GENUINE")
        print(" All geometric, spatial, and variance checks passed.")
    else:
        print(" FINAL VERDICT: 🚨 TAMPERED")
        print(f" Score: {max(0, score)}/{total_checks}")
        print(" REASONS:")
        for f in flags:
            print(f"  - {f}")
    print("=" * 55)
