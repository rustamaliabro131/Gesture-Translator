import json
import os
import itertools
import sys
import warnings
warnings.filterwarnings("ignore")

GESTURE_DB_PATH = os.path.join(os.path.dirname(__file__), "gesture_db.json")

# Lazy-loaded ML classifier
_ml_classifier = None

def _get_ml():
    global _ml_classifier
    if _ml_classifier is None:
        try:
            from ml_classifier import MLClassifier
            _ml_classifier = MLClassifier()
            if _ml_classifier.is_available():
                print(f"  ML classifier: ENABLED ({len(_ml_classifier.id_to_label)} gestures)")
        except ImportError:
            _ml_classifier = None
    return _ml_classifier

QUICK_TEXT = {
    "thumbs_up": "Awesome work!",
    "thumbs_down": "No way!",
    "thumbs_sideways": "Thumb sideways",
    "open_palm_semi": "Hello Everyone!",
    "open_palm": "Hello Everyone!",
    "fist": "Stop right there!",
    "peace": "Peace and love!",
    "pointing": "Look over there!",
    "ok": "All good, no worries!",
    "iloveyou": "I Love You!",
    "wave": "Hey there! Great to see you!",
    "thank_you": "Thanks so much!",
    "please": "Please, I beg you!",
    "sorry": "My sincerest apologies!",
    "middle_finger": "No!",
    "pinky_up": "Promise!",
    "rock_on": "Rock on!",
    "hang_loose": "Take it easy!",
    "spock": "Live long and prosper!",
    "prayer": "Thank you / Namaste",
    "time_out": "Time out! Stop!",
    "come_here": "Come here!",
    "steepling": "Thinking...",
    "deer": "Deer!",
    "spider": "Spider!",
    "three": "Three!",
    "w_shape": "W!",
    "l_shape": "L!",
    "four_fingers": "Four!",
    "call_me": "Call me!",
    "crossed": "Fingers crossed!",
    "gun": "Bang!",
    "shaka": "Shaka! Hang loose!",
    "claw": "Claw!",
    "pinch": "Pinch!",
    "triangle": "Triangle!",
    "diamond": "Diamond!",
    "heart": "Heart! Love!",
    "hand_heart": "I Love You!",
    "asl_a": "A!", "asl_b": "B!", "asl_c": "C!",
    "asl_d": "D!", "asl_e": "E!", "asl_f": "F!",
    "asl_g": "G!", "asl_h": "H!", "asl_i": "I!",
    "asl_k": "K!", "asl_l": "L!", "asl_o": "O!",
    "asl_r": "R!", "asl_s": "S!", "asl_t": "T!",
    "asl_u": "U!", "asl_v": "V!", "asl_w": "W!",
    "asl_x": "X!", "asl_y": "Y!",
    "asl_4": "Four!",
    "asl_6": "Six!",
    "asl_7": "Seven!",
    "asl_8": "Eight!",
    "asl_9": "Nine!",
    "asl_10": "Ten!",
    "asl_i_variant": "I!",
    "asl_k_variant": "K!",
    "thumbs_up_full": "Awesome work!",
    "open_palm_splay": "Hello Everyone!",
    "four_spread": "Four!",
    "four_no_thumb": "Four!",
    "fingers_crossed": "Fingers crossed!",
    "peace_fingers": "Peace and love!",
    "peace_pinky": "Peace!",
    "cup": "Cup shape",
    "cupped": "Cup shape",
    "cupped_loose": "Open cup",
    "surf": "Take it easy!",
    "surf_index": "Take it easy!",
    "surf_pinky": "Take it easy!",
    "middle_pinky": "Rock on!",
    "thumb_up_pinky": "I Love You!",
    "thumb_up_spread": "Awesome work!",
    "spider_semi": "Spider!",
    "spider_small": "Spider!",
    "claw_small": "Claw!",
    "gun_thumb_in": "Bang!",
    "three_middle": "Three!",
    "index_ring": "Index and ring",
    "ring_pointer": "Ring and pointer",
    "ring_up": "Ring up!",
    "ring_pinky": "Ring and pinky",
    "middle_ring": "Middle and ring",
    "middle_ring_pinky": "Three!",
    "thumb_middle": "Thumb and middle",
    "thumb_middle_ring": "Thumb middle ring",
    "thumb_index_ring": "Thumb index ring",
    "thumb_index_ring_pinky": "Thumb index ring pinky",
    "thumb_index_pinky": "I Love You!",
    "thumb_pinky": "Call me!",
    "thumb_ring": "Thumb and ring",
    "thumb_ring_pinky": "Thumb ring pinky",
    "thumb_three": "Three!",
    "thumb_three_fingers": "Three!",
    "thumb_three_fingers_var": "Three!",
    "thumb_three_var": "Three!",
    "thumb_idx_ring_pinky": "Thumb index ring pinky",
    "asl_6_variant": "Six!",
    "thumb_mid_ring": "Thumb middle ring",
}

GESTURE_MAP = {
    "00000": ("fist", "Closed fist"),
    "00001": ("pinky_up", "Pinky finger up"),
    "00010": ("ring_up", "Ring finger up"),
    "00011": ("ring_pinky", "Ring and pinky up"),
    "00100": ("middle_finger", "Middle finger up"),
    "00101": ("middle_pinky", "Middle and pinky up"),
    "00110": ("middle_ring", "Middle and ring up"),
    "00111": ("middle_ring_pinky", "Three middle fingers up"),
    "01000": ("pointing", "Pointing finger"),
    "01001": ("rock_on", "Rock on / Horns"),
    "01010": ("spock", "Live long and prosper"),
    "01011": ("deer", "Deer ears"),
    "01100": ("peace", "Peace sign"),
    "01101": ("peace_pinky", "Peace sign with pinky"),
    "01110": ("w_shape", "W hand shape"),
    "01111": ("four_fingers", "Four fingers up"),
    "10000": None,
    "10001": ("hang_loose", "Hang loose / Shaka"),
    "10010": ("thumb_ring", "Thumb and ring"),
    "10011": ("thumb_ring_pinky", "Thumb ring and pinky"),
    "10100": ("thumb_middle", "Thumb and middle"),
    "10101": ("spider", "Spider shape"),
    "10110": ("thumb_middle_ring", "Thumb middle and ring"),
    "10111": ("thumb_three_fingers", "Thumb with three fingers"),
    "11000": ("l_shape", "L hand shape / ASL L"),
    "11001": ("iloveyou", "I love you / ASL Y"),
    "11010": ("thumb_index_ring", "Thumb index and ring"),
    "11011": ("thumb_index_ring_pinky", "Thumb index ring and pinky"),
    "11100": ("three", "Three fingers / ASL W / Number 3"),
    "11101": ("thumb_three_fingers_var", "Thumb with three variant"),
    "11110": ("four_no_thumb", "Four fingers no thumb / ASL B"),
    "11111": ("open_palm", "Open hand / ASL 5 / Hello"),
}


# ---------------------------------------------------------------------------
#  Ternary (3-level) finger curl classification system
# ---------------------------------------------------------------------------
# Each finger gets a state: 0 = curled, 1 = semi, 2 = extended
# 5 fingers => 3^5 = 243 base patterns
# Combined with palm orientation => 486 patterns
# Two-hand combos + AI => 1000+ gestures

FINGER_LABELS = ["Thumb", "Index", "Middle", "Ring", "Pinky"]
CURL_NAMES = ["curled", "semi", "extended"]

# Map MediaPipe landmark indices for each finger
# (tip, pip, mcp) — thumb uses different logic
FINGER_INDICES = [
    None,                     # thumb (special)
    (8, 6, 5),   # index
    (12, 10, 9), # middle
    (16, 14, 13),# ring
    (20, 18, 17),# pinky
]


def _dist(a, b):
    return ((a[0] - b[0])**2 + (a[1] - b[1])**2) ** 0.5


def _thumb_binary(lm):
    hand_sz = _hand_size(lm)
    if hand_sz < 1:
        hand_sz = 1
    v1x = lm[3][0] - lm[2][0]
    v1y = lm[3][1] - lm[2][1]
    v2x = lm[4][0] - lm[3][0]
    v2y = lm[4][1] - lm[3][1]
    dot = v1x * v2x + v1y * v2y
    n1 = (v1x*v1x + v1y*v1y) ** 0.5
    n2 = (v2x*v2x + v2y*v2y) ** 0.5
    cos_a = dot / (n1 * n2 + 1e-6)

    d_tip_w = _dist(lm[4], lm[0])
    d_ip_w = _dist(lm[3], lm[0])
    d_tip_idx = _dist(lm[4], lm[5])

    votes = sum([
        1 if cos_a > 0.3 else 0,
        1 if d_tip_w > d_ip_w else 0,
        1 if d_tip_idx / hand_sz > 0.25 else 0,
    ])
    return 1 if votes >= 2 else 0


def get_finger_state(lm):
    fingers = [int(_thumb_binary(lm))]
    for tip, pip, mcp in [(8, 6, 5), (12, 10, 9), (16, 14, 13), (20, 18, 17)]:
        d_tip = _dist(lm[tip], lm[mcp])
        d_pip = _dist(lm[pip], lm[mcp])
        fingers.append(1 if d_tip > d_pip else 0)
    return fingers


def _finger_curl(lm, tip, pip, mcp):
    d_tip = _dist(lm[tip], lm[mcp])
    d_pip = _dist(lm[pip], lm[mcp])
    ratio = d_tip / (d_pip + 1e-6)
    if ratio > 1.15:
        return 2
    elif ratio > 0.65:
        return 1
    return 0


def _thumb_curl(lm):
    hand_sz = _hand_size(lm)
    if hand_sz < 1:
        hand_sz = 1

    # Method 1: Angle between MCP→IP and IP→Tip
    v1x = lm[3][0] - lm[2][0]
    v1y = lm[3][1] - lm[2][1]
    v2x = lm[4][0] - lm[3][0]
    v2y = lm[4][1] - lm[3][1]
    dot = v1x * v2x + v1y * v2y
    n1 = (v1x*v1x + v1y*v1y) ** 0.5
    n2 = (v2x*v2x + v2y*v2y) ** 0.5
    cos_a = dot / (n1 * n2 + 1e-6)
    m1_ext = cos_a > 0.5
    m1_curled = cos_a < 0.0

    # Method 2: Tip distance from wrist vs IP distance from wrist
    d_tip_w = _dist(lm[4], lm[0])
    d_ip_w = _dist(lm[3], lm[0])
    wr_ratio = d_tip_w / (d_ip_w + 1e-6)
    m2_ext = wr_ratio > 1.15
    m2_curled = wr_ratio < 0.85

    # Method 3: Tip distance from index MCP (normalized by hand size)
    d_tip_idx = _dist(lm[4], lm[5])
    idx_ratio = d_tip_idx / hand_sz
    m3_ext = idx_ratio > 0.35
    m3_curled = idx_ratio < 0.20

    ext_votes = sum([m1_ext, m2_ext, m3_ext])
    curled_votes = sum([m1_curled, m2_curled, m3_curled])

    if ext_votes >= 2:
        return 2
    if curled_votes >= 2:
        return 0
    return 1


def get_ternary_state(lm):
    """Return 5-element list with values 0/1/2 for each finger."""
    thumb = _thumb_curl(lm)
    index = _finger_curl(lm, 8, 6, 5)
    middle = _finger_curl(lm, 12, 10, 9)
    ring = _finger_curl(lm, 16, 14, 13)
    pinky = _finger_curl(lm, 20, 18, 17)
    return [thumb, index, middle, ring, pinky]


def _palm_facing_camera(lm):
    """Returns True if palm is facing the camera (vs back of hand)."""
    index_mcp_x = lm[5][0]
    pinky_mcp_x = lm[17][0]
    thumb_tip_x = lm[4][0]
    wrist_x = lm[0][0]
    thumb_side = thumb_tip_x < wrist_x
    index_side = index_mcp_x < pinky_mcp_x
    return thumb_side == index_side


# ---------------------------------------------------------------------------
# Comprehensive ternary gesture map — all 243 patterns named
# ---------------------------------------------------------------------------

def _descriptive_ternary_name(pattern):
    parts = []
    for i, ch in enumerate(pattern):
        val = int(ch)
        if val == 2:
            parts.append(FINGER_LABELS[i])
        elif val == 1:
            parts.append(f"{FINGER_LABELS[i]}(half)")
    if not parts:
        return "Closed Fist"
    if len(parts) == 1:
        return f"{parts[0]} Extended"
    if len(parts) == 2:
        return f"{parts[0]} + {parts[1]}"
    return ", ".join(parts[:-1]) + " + " + parts[-1]


# Named ternary patterns — specific gestures recognized by name
# Keys use 3-level encoding: 0=curled, 1=semi, 2=extended
TERNARY_NAMED = {
    # Commonly extended fingers — binary "1" mapped to ternary "2"
    "00000": ("fist", "Closed fist"),
    "00002": ("pinky_up", "Pinky finger up"),
    "00020": ("ring_up", "Ring finger up"),
    "00022": ("ring_pinky", "Ring and pinky up / ASL I"),
    "00200": ("middle_finger", "Middle finger up"),
    "00202": ("middle_pinky", "Middle and pinky"),
    "00220": ("middle_ring", "Middle and ring up"),
    "00222": ("three_middle", "Three middle fingers"),
    "02000": ("pointing", "Pointing / ASL D / Number 1"),
    "02002": ("rock_on", "Rock on / Horns"),
    "02020": ("spock", "Spock / Live long"),
    "02022": ("deer", "Deer ears"),
    "02200": ("peace", "Peace / Victory / ASL V"),
    "02202": ("peace_pinky", "Peace with pinky"),
    "02220": ("w_shape", "W shape / ASL W / Number 6"),
    "02222": ("four_fingers", "Four fingers / Number 4"),
    "20002": ("hang_loose", "Hang loose / Shaka"),
    "20020": ("thumb_ring", "Thumb and ring"),
    "20022": ("thumb_ring_pinky", "Thumb ring pinky"),
    "20200": ("thumb_middle", "Thumb and middle"),
    "20202": ("spider", "Spider shape"),
    "20220": ("thumb_mid_ring", "Thumb middle ring"),
    "20222": ("thumb_three", "Thumb with three fingers"),
    "22000": ("l_shape", "L shape / ASL L / Number 7"),
    "22002": ("iloveyou", "I love you / ILY sign"),
    "22020": ("thumb_index_ring", "Thumb index and ring"),
    "22022": ("thumb_idx_ring_pinky", "Thumb index ring pinky"),
    "22200": ("three", "Three fingers / ASL 3 / Number 3"),
    "22202": ("thumb_three_var", "Thumb three variant"),
    "22220": ("four_spread", "Four spread"),
    "22222": ("open_palm", "Open hand / ASL 5 / Hello"),
    # Semi-extended and mixed state gestures
    "10020": ("call_me", "Call me / Phone"),
    "11200": ("asl_k", "ASL K"),
    "11102": ("asl_g", "ASL G / Point"),
    "12200": ("asl_r", "ASL R"),
    "11002": ("asl_h", "ASL H"),
    "00100": ("asl_x", "ASL X / Hook"),
    "10002": ("asl_s", "ASL S"),
    "11112": ("asl_o", "ASL O"),
    "10012": ("asl_e", "ASL E"),
    "10200": ("asl_t", "ASL T"),
    "21000": ("thumbs_up", "Thumbs up / Like / Good"),
    "20000": ("thumbs_up_full", "Thumbs up / Like / Yes"),
    "11012": ("asl_u", "ASL U / Number 2"),
    "10120": ("spider_semi", "Spider semi"),
    "22122": ("open_palm_splay", "Open hand splayed"),
    "21122": ("claw", "Claw / Eagle"),
    "20112": ("pinch", "Pinch / ASL F"),
    "11120": ("asl_b", "ASL B accent"),
    "22110": ("asl_4", "Number 4 / ASL 4"),
    "01112": ("peace_fingers", "Peace fingers"),
    "10102": ("spider_small", "Small spider"),
    "20102": ("claw_small", "Small claw"),
    "11210": ("asl_k_variant", "ASL K variant"),
    "11101": ("thumb_pinky", "Thumb and pinky / Shaka"),
    "11222": ("surf", "Surf's up"),
    "01200": ("crossed", "Crossed fingers"),
    "12210": ("fingers_crossed", "Fingers crossed"),
    "20001": ("thumb_up_pinky", "Thumb up pinky out"),
    "21001": ("thumb_index_pinky", "Thumb index pinky"),
    "21110": ("asl_6", "ASL 6"),
    "21210": ("asl_7", "ASL 7"),
    "20110": ("asl_8", "ASL 8"),
    "20010": ("asl_9", "ASL 9"),
    "22001": ("thumb_up_spread", "Thumb up spread"),
    "22201": ("surf_pinky", "Surf with pinky"),
    "22210": ("surf_index", "Surf index"),
    "12222": ("gun", "Gun finger / Bang"),
    "01222": ("gun_thumb_in", "Gun thumb in"),
    "00120": ("ring_pointer", "Ring pointer"),
    "00210": ("index_ring", "Index and ring"),
    "21022": ("asl_10", "ASL 10"),
    "20122": ("asl_6_variant", "ASL 6 variant"),
    "12011": ("cupped", "Cupped hand"),
    "11011": ("cupped_loose", "Cupped loose"),
    "11111": ("cup", "Cup hand"),
    "00112": ("asl_i_variant", "ASL I variant"),
}

# Generate descriptive names for any unlisted ternary pattern
TERNARY_ALL = {}
for t, i, m, r, p in itertools.product(range(3), repeat=5):
    pat = f"{t}{i}{m}{r}{p}"
    if pat in TERNARY_NAMED:
        TERNARY_ALL[pat] = TERNARY_NAMED[pat]
    else:
        desc = _descriptive_ternary_name(pat)
        TERNARY_ALL[pat] = (pat, desc)


# ---------------------------------------------------------------------------
# Built-in matching
# ---------------------------------------------------------------------------

def _load_custom():
    if not os.path.exists(GESTURE_DB_PATH):
        return {}
    with open(GESTURE_DB_PATH) as f:
        data = json.load(f)
        return data.get("patterns", {})


def _hand_size(lm):
    return _dist(lm[0], lm[9])


def _match_builtin(pattern, lm):
    idx_mcp, thumb_tip = lm[5], lm[4]
    hand_sz = _hand_size(lm)
    if hand_sz < 1:
        hand_sz = 1

    d_ti = _dist(lm[4], lm[8])
    if d_ti < 0.25 * hand_sz and _dist(lm[8], lm[5]) < _dist(lm[6], lm[5]) and pattern not in ("00000", "10000"):
        return "ok", "OK / ASL F / Perfect"

    if pattern == "10000":
        if thumb_tip[1] < idx_mcp[1]:
            return "thumbs_up", "Thumbs up / Like / Yes / Good"
        return "thumbs_down", "Thumbs down / Dislike / No"

    entry = GESTURE_MAP.get(pattern)
    if entry:
        return entry
    return None, None


def _thumbs_orientation(landmarks):
    """Given ternary thumbs-up pattern, check actual orientation (up vs down vs sideways)."""
    lm = landmarks
    thumb_tip = lm[4]
    thumb_ip = lm[3]
    hand_sz = _hand_size(lm)
    if hand_sz < 1:
        hand_sz = 1
    dy = thumb_tip[1] - thumb_ip[1]
    if abs(dy) < hand_sz * 0.05:
        return "thumbs_sideways"
    return "thumbs_up" if dy < 0 else "thumbs_down"


def classify(landmarks):
    if not landmarks:
        return None, None, None
    state = get_finger_state(landmarks)
    pattern = "".join(str(b) for b in state)

    custom = _load_custom()
    if pattern in custom:
        return custom[pattern]["name"], custom[pattern]["text"], state

    name, text = _match_builtin(pattern, landmarks)
    return name, text, state


# ---------------------------------------------------------------------------
# Advanced classification (ternary + orientation + AI)
# ---------------------------------------------------------------------------

def _ternary_details(lm):
    """Return detailed hand shape features."""
    state = get_ternary_state(lm)
    pattern = "".join(str(b) for b in state)
    facing = _palm_facing_camera(lm)
    hand_sz = _hand_size(lm)
    curl_values = []
    for tip, pip, mcp in [(8, 6, 5), (12, 10, 9), (16, 14, 13), (20, 18, 17)]:
        d_tip = _dist(lm[tip], lm[mcp])
        d_pip = _dist(lm[pip], lm[mcp])
        curl_values.append(d_tip / (d_pip + 1e-6))

    features = {
        "pattern": pattern,
        "facing_camera": facing,
        "hand_size_px": hand_sz,
        "curl_ratios": curl_values,
    }
    return features


def classify_advanced(landmarks, ai_translator=None):
    """Classify using rule-based + Gemini validation. Returns (name, display_text)."""
    if not landmarks:
        return None, None

    details = _ternary_details(landmarks)
    pattern = details["pattern"]
    facing = details["facing_camera"]
    binary_pat = "".join(str(b) for b in get_finger_state(landmarks))

    # 1. Custom gestures (trainer.py) — always highest priority
    custom = _load_custom()
    if pattern in custom:
        return custom[pattern]["name"], custom[pattern]["text"]
    if binary_pat in custom:
        return custom[binary_pat]["name"], custom[binary_pat]["text"]

    # 2. Ternary rule-based system — reliable for known hand shapes
    ternary_name = None
    if pattern in TERNARY_NAMED:
        ternary_name = TERNARY_NAMED[pattern][0]
        # Thumbs up/down/sideways: ternary can't differentiate orientation
        if ternary_name in ("thumbs_up", "thumbs_up_full"):
            orient = _thumbs_orientation(landmarks)
            if orient == "thumbs_down":
                ternary_name = "thumbs_down"
            elif orient == "thumbs_sideways":
                ternary_name = "thumbs_sideways"
            else:
                ternary_name = "thumbs_up"
    # Catch quasi-open-palm: at least 3 non-thumb fingers extended, none curled
    non_thumb = [int(c) for c in pattern[1:]]
    if sum(v == 2 for v in non_thumb) >= 3 and all(v > 0 for v in non_thumb):
        t = int(pattern[0])
        if t == 2:
            ternary_name = "open_palm"
        elif t >= 1:
            ternary_name = "open_palm_semi"
    # Binary catch: if binary shows 3+ extended non-thumb fingers, force open_palm/four_fingers
    binary_non_thumb = [int(c) for c in binary_pat[1:]]
    if sum(binary_non_thumb) >= 3 and not ternary_name:
        ternary_name = "open_palm" if binary_pat[0] == '1' else "four_fingers"

    # 3. Gemini AI — used when rules are confident OR for unknown shapes
    g_name = None
    if ai_translator and ai_translator.is_available():
        g_name, g_text = ai_translator.classify_and_translate(landmarks)
        if ternary_name and g_name and g_name != ternary_name:
            # Gemini disagrees with a clear ternary match — trust ternary
            g_name = None

    if ternary_name:
        return ternary_name, QUICK_TEXT.get(ternary_name,
                                            TERNARY_NAMED[pattern][1] if pattern in TERNARY_NAMED else f"{ternary_name}!")
    if g_name:
        return g_name, QUICK_TEXT.get(g_name, g_name.replace("_", " ").title())

    # 4. Binary built-in — catches known binary patterns (thumbs up/down, L, etc.)
    #    before falling to generic ternary descriptions
    bin_name, bin_text = _match_builtin(binary_pat, landmarks)
    if bin_name:
        return bin_name, QUICK_TEXT.get(bin_name, bin_text)

    # 5. ML classifier
    ml = _get_ml()
    if ml and ml.is_available():
        ml_name, ml_conf = ml.predict(landmarks)
        if ml_name and ml_conf >= 0.4:
            return ml_name, QUICK_TEXT.get(ml_name, ml.get_gesture_text(ml_name))

    # 6. Generated ternary name (descriptive fallback for unknown patterns)
    if pattern in TERNARY_ALL:
        name, text = TERNARY_ALL[pattern]
        return name, QUICK_TEXT.get(name, text)

    # 7. Descriptive fallback
    desc = _descriptive_ternary_name(pattern)
    return desc, desc + "!"


def classify_two_hands(hands):
    if len(hands) < 2:
        return None, None

    lm1, hand1 = hands[0]
    lm2, hand2 = hands[1]
    state1 = get_finger_state(lm1)
    state2 = get_finger_state(lm2)
    p1 = "".join(str(b) for b in state1)
    p2 = "".join(str(b) for b in state2)

    name1, _ = _match_builtin(p1, lm1)
    name2, _ = _match_builtin(p2, lm2)

    h1 = _hand_size(lm1)
    h2 = _hand_size(lm2)
    avg_h = (h1 + h2) / 2
    if avg_h < 1:
        avg_h = 1

    ix1, ix2 = lm1[8], lm2[8]
    th1, th2 = lm1[4], lm2[4]
    wr1, wr2 = lm1[0], lm2[0]
    d_ix = _dist(ix1, ix2)
    d_th = _dist(th1, th2)
    d_wr = _dist(wr1, wr2)

    ix_ratio = d_ix / avg_h
    wr_ratio = d_wr / avg_h

    if name1 in ("open_palm", "four_fingers") and name2 in ("open_palm", "four_fingers"):
        if ix_ratio < 0.3 and wr_ratio < 0.7:
            return ("prayer", "Thank you / Namaste")

    if ix_ratio < 0.45 and wr_ratio > 0.85 and name1 and name2:
        return ("steepling", "Thinking... Strategic")

    if (name1 == "l_shape" and name2 == "open_palm") or (name1 == "open_palm" and name2 == "l_shape"):
        if wr_ratio < 1.0:
            return ("time_out", "Time out! Stop! / ASL T")

    # Heart shape: both hands in L-shape with thumb tips & index tips touching
    if name1 == "l_shape" and name2 == "l_shape":
        th_ratio = d_th / avg_h
        if ix_ratio < 0.35 and th_ratio < 0.4:
            return ("hand_heart", "I Love You!")

    return None, None
