"""Black-and-white stick-figure family: the four characters of Img/Four Generations, One Friendly Lineup.png.

Line art only (black ink on white paper, a soft grey floor shadow). The speaker's mouth follows
Rhubarb mouth shapes, so the lip-sync matches the words, not just the loudness.
"""
import json
import math
from pathlib import Path

import cairo
import numpy as np

INK = (0.0, 0.0, 0.0)
PAPER = (1.0, 1.0, 1.0)

CAST = [
    {"id": "c1", "name": "Rohan", "kind": "human",
     "description": "cheerful young man with spiky hair, a stick body, often gives a thumbs up",
     "look": {"stickman": "young_man", "height": 1.0}},
    {"id": "c2", "name": "Priya", "kind": "human",
     "description": "friendly young woman with her hair in a bun, earrings and an A-line dress, often waves",
     "look": {"stickman": "young_woman", "height": 0.97}},
    {"id": "c3", "name": "Dadaji", "kind": "human",
     "description": "kind grandfather, bald with white side hair, round glasses, a moustache, a collar and a walking cane",
     "look": {"stickman": "old_man", "height": 0.98}},
    {"id": "c4", "name": "Dadiji", "kind": "human",
     "description": "warm grandmother with a bun, round glasses, a bindi, earrings and a saree",
     "look": {"stickman": "old_woman", "height": 0.94}},
]

# (voice gender, speaking rate, pitch) so each of the four sounds like who they are
VOICE = {"c1": ("male", "+0%", "+0Hz"), "c2": ("female", "+0%", "+0Hz"),
         "c3": ("male", "-12%", "-14Hz"), "c4": ("female", "-10%", "-12Hz")}


def script_notes(user_notes=""):
    cast = "; ".join(f'{c["id"]} = {c["name"]}: {c["description"]}' for c in CAST)
    rule = ("Choose ONLY the characters needed by the story from this fixed cast (no host, crowd or animals): "
            f"{cast}. Use as few as make sense, and do not invent or add any other character. Each used character "
            "must keep its same id. A scene may have an off-screen narrator: set speaker to null and do not add "
            "that narrator as a character. The narration is the exact words spoken by the named speaker. In dialogue "
            "scenes, characters talk to each other and take turns. Settings are simple everyday places (a home living "
            "room, kitchen, classroom, office, park, garden, street, market) that suit black-and-white line art; "
            "change place when the story moves.")
    return f"{user_notes}\n{rule}" if user_notes else rule


ACTING = ("These are expressive black-and-white stick figures, so act BIG: a new pose or mood every 1-1.5 seconds, "
          "matching the meaning of the words. Good news -> happy or laughing with thumbs_up, cheer or open_arms; a "
          "question or idea -> think; a surprise -> surprised with open_arms; a complaint -> angry with hips or fist; "
          "bad news -> sad with bow or shrug; greeting -> wave. Listeners react with their own moods (laughing at a "
          "joke, surprised at a fact). Use every mood, not only neutral and happy.")


def enforce(script, log=print):
    """Keep only characters actually used by the scenes."""
    ids = [c["id"] for c in CAST]
    counts = {cid: 0 for cid in ids}
    for sc in script["scenes"]:
        seen = set()
        chars = []
        for c in sc.get("characters") or []:
            cid = c.get("id") if isinstance(c, dict) else None
            if cid in ids and cid not in seen:
                seen.add(cid)
                chars.append(dict(c))
                counts[cid] += 1
        speaker = sc.get("speaker")
        if speaker not in ids:
            speaker = None
        if speaker is not None and speaker not in seen:
            speaker = None
        sc["characters"] = chars
        sc["speaker"] = speaker

    used_ids = [cid for cid in ids if counts[cid] > 0]
    if not used_ids:
        used_ids = ["c1"]
        for sc in script["scenes"]:
            sc["characters"] = [{"id": "c1", "x": 0.5, "pose": "stand", "action": "presents the story"}]

    script["cast"] = [dict(c, look=dict(c["look"])) for c in CAST if c["id"] in used_ids]
    names = ", ".join(c["name"] for c in script["cast"])
    log(f"Stickman mode: using {len(script['cast'])} characters: {names}")
    return script


def voice_for(cid, lang, voices):
    g, rate, pitch = VOICE.get(cid, VOICE["c1"])
    return voices.get((lang, g), voices[("en", g)]), rate, pitch


LETTER = {**dict.fromkeys("mbp", "A"), **dict.fromkeys("fv", "G"), **dict.fromkeys("ouw", "F"), "a": "D",
          **dict.fromkeys("eiy", "C"), "l": "H", "r": "E"}


def words_to_frames(words, fps, m, energy):
    """Without Rhubarb: mouth shapes from the spelling of each word, timed by the TTS word
    boundaries and closed wherever the voice is silent."""
    from .lipsync import VISEMES
    out = np.zeros((m, 3), np.float32)
    for w in words:
        letters = [ch for ch in str(w["w"]).lower() if ch.isalpha()] or ["a"]
        a, b = w["s"], max(w["e"], w["s"] + 0.08)
        step = (b - a) / len(letters)
        for j, ch in enumerate(letters):
            shape = LETTER.get(ch, "BCD"[j % 3] if not ch.isascii() else "B")
            f0, f1 = int((a + j * step) * fps), int((a + (j + 1) * step) * fps) + 1
            out[max(f0, 0):min(f1, m)] = VISEMES[shape]
    out[energy[:m] <= 0] = 0
    return out


def mouth_track(voiced, scenes, starts, fps, n, energy, log):
    """Per-frame (open, width, round) for the whole timeline, from Rhubarb per scene."""
    from . import design, lipsync
    from .config import rhubarb_exe
    exe = rhubarb_exe()
    if exe is None:
        log("Lip-sync: Rhubarb is not downloaded (Settings > Downloads > Lip-sync), so mouth shapes come from "
            "the words and their timing.")

    def one(i):
        if exe is None:
            return None
        wav = Path(voiced[i]["wav"])
        js = wav.with_suffix(".mouth.json")
        try:
            if js.exists():
                return json.loads(js.read_text(encoding="utf-8"))["mouthCues"]
            return lipsync.run_rhubarb(exe, wav, js, scenes[i]["narration"])
        except Exception as e:
            log(f"Scene {i + 1}: Rhubarb failed ({e}); this scene's mouth follows the words.")
            return None

    out = np.zeros((n, 3), np.float32)
    for i, cues in enumerate(design.run_parallel(one, list(range(len(voiced))), workers=4)):
        a = int(round(starts[i] * fps))
        m = min(int(voiced[i]["dur"] * fps) + 1, n - a)
        if m <= 0:
            continue
        if cues is None:
            out[a:a + m] = words_to_frames(voiced[i]["words"], fps, m, energy[a:a + m])
        else:
            out[a:a + m] = lipsync.cues_to_frames(cues, fps, m)
    for k in range(1, n):  # a touch of easing so shapes blend instead of snapping
        out[k] = out[k] * 0.72 + out[k - 1] * 0.28
    if exe is not None:
        log("Lip-sync: Rhubarb mouth shapes for every scene")
    return out


# ----------------------------------------------------------------- drawing helpers
def _dir(deg):
    a = math.radians(deg)
    return math.sin(a), math.cos(a)


def _stroke(c, w):
    c.set_line_cap(cairo.LINE_CAP_ROUND)
    c.set_line_join(cairo.LINE_JOIN_ROUND)
    c.set_source_rgb(*INK)
    c.set_line_width(w)
    c.stroke()


def _fill_stroke(c, w):
    c.set_source_rgb(*PAPER)
    c.fill_preserve()
    _stroke(c, w)


def _line(c, pts, w):
    c.new_path()
    c.move_to(*pts[0])
    for p in pts[1:]:
        c.line_to(*p)
    _stroke(c, w)


def _ellipse(c, x, y, rx, ry):
    c.save()
    c.translate(x, y)
    c.scale(max(rx, 0.01), max(ry, 0.01))
    c.new_path()
    c.arc(0, 0, 1, 0, 2 * math.pi)
    c.restore()


def _mouth(c, cx, cy, r, mouth, smile, lw, mood="neutral", t=0.0):
    """mouth = (open 0..1, width -1..1, round 0..1) from the lip-sync, or None when silent."""
    if mouth is None or mouth[0] < 0.06:
        if mood == "laughing":
            mouth, smile = (0.5 + 0.12 * math.sin(t * 15), 0.4, 0.0), max(smile, 0.6)
        elif mood == "surprised" and mouth is None:
            mouth = (0.3, -0.5, 1.0)
        elif mood == "scared":
            w = r * 0.3
            c.new_path()
            c.move_to(cx - w, cy)
            for k in range(1, 7):
                c.line_to(cx - w + 2 * w * k / 6, cy + (r * 0.05 if k % 2 else -r * 0.05))
            _stroke(c, lw)
            return
        elif mood == "smug":
            w = r * 0.3
            c.new_path()
            c.move_to(cx - w, cy + r * 0.04)
            c.curve_to(cx, cy + r * 0.08, cx + w * 0.6, cy + r * 0.02, cx + w, cy - r * 0.1)
            _stroke(c, lw)
            return
        else:  # closed: a smile, a frown or a tight angry line
            sm = smile if mouth is None or smile < 0 else max(smile, 0.25)
            w = r * (0.24 if mood == "angry" else 0.34)
            c.new_path()
            c.move_to(cx - w, cy)
            c.curve_to(cx - w * 0.4, cy + r * 0.22 * sm, cx + w * 0.4, cy + r * 0.22 * sm, cx + w, cy)
            _stroke(c, lw)
            return
    o, wd, rd = mouth
    w = r * 0.34 * (1 + 0.3 * wd) * (1 - 0.45 * rd)
    h = r * 0.46 * o
    c.new_path()
    if rd > 0.5:  # O / OO
        _ellipse(c, cx, cy + h * 0.45, w * 0.95, h * 0.6 + r * 0.04)
    else:
        lift = r * 0.06 * max(smile, 0)
        droop = r * 0.1 * max(-smile, 0)  # sad talk: the corners pull down
        c.move_to(cx - w, cy + droop)
        c.curve_to(cx - w * 0.4, cy + lift, cx + w * 0.4, cy + lift, cx + w, cy + droop)
        c.curve_to(cx + w * 0.95, cy + droop + h * 1.3, cx - w * 0.95, cy + droop + h * 1.3, cx - w, cy + droop)
        c.close_path()
    path = c.copy_path()
    c.set_source_rgb(*PAPER)
    c.fill_preserve()
    if o > 0.3:  # tongue, like the reference drawing
        c.save()
        c.clip()
        _ellipse(c, cx, cy + h * 1.15, w * 0.55, h * 0.45)
        _stroke(c, lw * 0.75)
        c.restore()
    c.new_path()
    c.append_path(path)
    _stroke(c, lw)


# ----------------------------------------------------------------- the four characters
def draw(c, look, s):
    """Same state keys as explainer.StickCharacter.draw, plus mouth=(open, width, round) or None."""
    kind = look.get("stickman", "young_man")
    H = s["size"] * look.get("height", 1.0)
    u = H / 100.0
    x, y = s["x"], s["y"]
    t = s.get("t", 0.0)
    lw = max(1.45 * u, 1.2)
    leg_len, hr = 36 * u, 14 * u
    body_len = 25 * u * (1 + 0.015 * math.sin(t * 2.4 + x * 0.013))  # breathing
    lean = s.get("lean", 0)
    ux, uy = _dir(lean + 180)  # up along the body
    px, py = -uy, ux           # body's right

    legs = []
    for side, sign in (("l", -1), ("r", 1)):
        h_ang, k_ang = s.get(f"leg_{side}", (0, 0))
        dx, dy = _dir(h_ang)
        kn = (sign * 2.5 * u + dx * leg_len * 0.5, dy * leg_len * 0.5)
        dx, dy = _dir(h_ang + k_ang)
        legs.append((sign, kn, (kn[0] + sign * 1.5 * u + dx * leg_len * 0.5, kn[1] + dy * leg_len * 0.5)))
    hip = (x, y - 2 * u - max(l_[2][1] for l_ in legs))
    neck = (hip[0] + ux * body_len, hip[1] + uy * body_len)

    # soft grey floor shadow
    _ellipse(c, x, s.get("ground", y) + 0.5 * u, 19 * u, 2.6 * u)
    c.set_source_rgb(0.84, 0.84, 0.84)
    c.fill()

    if s.get("seat"):  # an outlined stool
        top = hip[1] + 1.5 * u
        for k in (-1, 1):
            _line(c, [(hip[0] + k * 7 * u, top + 2 * u), (hip[0] + k * 8 * u, y)], lw)
        c.new_path()
        c.rectangle(hip[0] - 9 * u, top, 18 * u, 2.6 * u)
        _fill_stroke(c, lw)

    # legs and feet
    f = s.get("facing", 1)
    for sign, kn, ft in legs:
        knee = (hip[0] + kn[0], hip[1] + kn[1])
        foot = (hip[0] + ft[0], hip[1] + ft[1])
        _line(c, [(hip[0] + sign * 0.6 * u, hip[1]), knee, foot], lw)
        _ellipse(c, foot[0] + (f * 1.2 + sign * 1.5) * u, foot[1] + 0.2 * u, 4.6 * u, 2.2 * u)
        _fill_stroke(c, lw)

    # body
    c.save()
    c.translate(*hip)
    c.rotate(math.radians(-lean))
    if kind == "young_woman":  # torso line, then an A-line dress to the knees
        _line(c, [(0, -body_len), (0, -body_len * 0.7)], lw)
        c.new_path()
        c.move_to(-1.2 * u, -body_len * 0.72)
        c.line_to(1.2 * u, -body_len * 0.72)
        c.line_to(13 * u, 15 * u)
        c.curve_to(5 * u, 16.5 * u, -5 * u, 16.5 * u, -13 * u, 15 * u)
        c.close_path()
        _fill_stroke(c, lw)
    elif kind == "old_woman":  # saree: blouse, pleats, the pallu across the chest, a border at the hem
        hem = leg_len - 5 * u
        c.new_path()
        c.move_to(-6.5 * u, -body_len + 1.5 * u)
        c.line_to(6.5 * u, -body_len + 1.5 * u)
        c.curve_to(9 * u, -body_len * 0.5, 8.5 * u, -2 * u, 10 * u, 0)
        c.line_to(11.5 * u, hem)
        c.line_to(-11.5 * u, hem)
        c.line_to(-10 * u, 0)
        c.curve_to(-8.5 * u, -2 * u, -9 * u, -body_len * 0.5, -6.5 * u, -body_len + 1.5 * u)
        c.close_path()
        _fill_stroke(c, lw)
        thin = lw * 0.8
        _line(c, [(-11.2 * u, hem - 3 * u), (11.2 * u, hem - 3 * u)], thin)
        for k in (-3, 1.5, 6):
            _line(c, [(k * u, 1 * u), (k * u * 1.2, hem - 3 * u)], thin)
        _line(c, [(-5.5 * u, -body_len + 1.5 * u), (10 * u, -1 * u)], thin)
        _line(c, [(-2 * u, -body_len + 1.5 * u), (10.5 * u, -6.5 * u)], thin)
        _line(c, [(-8.5 * u, -body_len * 0.42), (8.8 * u, -body_len * 0.42)], thin)  # blouse edge
    else:
        _line(c, [(0, -body_len), (0, 0)], lw)
        if kind == "old_man":  # shirt collar
            for k in (-1, 1):
                c.new_path()
                c.move_to(0, -body_len + 0.5 * u)
                c.line_to(k * 3.6 * u, -body_len - 0.3 * u)
                c.line_to(k * 2.8 * u, -body_len + 3 * u)
                c.close_path()
                _fill_stroke(c, lw * 0.85)
    c.restore()

    # arms (computed first so the cane can sit in a hand)
    pose = s.get("pose", "stand")
    arms = []
    off = 5.5 * u if kind == "old_woman" else 0.6 * u
    for side, sign in (("l", -1), ("r", 1)):
        a_sh, a_el = s.get(f"arm_{side}", (sign * 20, 0))
        if 110 < abs(a_sh) < 250:  # the big head would swallow an arm raised straight up
            total = a_sh + a_el
            a_sh = math.copysign(110, a_sh)
            a_el = math.copysign(min(abs(total), 150), total) - a_sh
        sh = (neck[0] - ux * 4 * u + px * sign * off, neck[1] - uy * 4 * u + py * sign * off)
        if pose == "hips":  # hands on the hips, elbows out
            tgt = (hip[0] + px * sign * 6.5 * u + ux * 3 * u, hip[1] + py * sign * 6.5 * u + uy * 3 * u)
            arms.append((sh, _elbow(sh, tgt, 14 * u, 13 * u, (px * sign, py * sign)), tgt))
            continue
        dx, dy = _dir(a_sh)
        el = (sh[0] + dx * 14 * u, sh[1] + dy * 14 * u)
        dx, dy = _dir(a_sh + a_el)
        wr = (el[0] + dx * 13 * u, el[1] + dy * 13 * u)
        arms.append((sh, el, wr))
    if kind == "old_man":  # the cane stands in whichever hand is low enough
        hand = next((a[2] for a in (arms[1], arms[0]) if a[2][1] > neck[1] + 12 * u), None)
        if hand is not None:
            floor = s.get("ground", y)
            _line(c, [(hand[0], hand[1]), (hand[0], floor - 0.5 * u)], lw * 1.5)
            c.new_path()
            c.arc(hand[0] - f * 2.2 * u, hand[1], 2.2 * u, math.pi, 2 * math.pi)
            _stroke(c, lw * 1.5)

    fwd = 1 if f > 0 else 0
    hands = ["mitten", "mitten"]
    if pose in ("wave", "salute"):
        hands[fwd] = "open"
    elif pose == "point":
        hands[fwd] = "point"
    elif pose == "thumbs_up":
        hands[fwd] = "thumb"
    elif pose == "fist":
        hands[fwd] = "fist"
    elif pose == "cheer":
        hands = ["fist", "fist"]
    elif pose in ("open_arms", "shrug"):
        hands = ["open", "open"]
    raised = [a[2][1] < neck[1] for a in arms]  # raised arms pass behind the head, not across the face
    for (sh, el, wr), hand, up in zip(arms, hands, raised):
        if up:
            _line(c, [sh, el, wr], lw)
            _hand(c, el, wr, hand, u, lw)

    # head
    tilt = math.radians(-(lean + s.get("head", 0)))
    hx, hy = neck[0] + ux * hr * 0.95, neck[1] + uy * hr * 0.95
    c.save()
    c.translate(hx, hy)
    c.rotate(tilt)
    _head(c, kind, hr, lw, s)
    c.restore()

    for (sh, el, wr), hand, up in zip(arms, hands, raised):
        if not up:
            _line(c, [sh, el, wr], lw)
            _hand(c, el, wr, hand, u, lw)


def _elbow(sh, tgt, a, b, out):
    """Two-bone reach: the elbow that puts the wrist on tgt, bending towards `out`."""
    dx, dy = tgt[0] - sh[0], tgt[1] - sh[1]
    d = min(max(math.hypot(dx, dy), 1e-3), a + b - 1e-3)
    nx, ny = dx / d, dy / d
    along = (a * a - b * b + d * d) / (2 * d)
    h = math.sqrt(max(a * a - along * along, 0.0))
    qx, qy = -ny, nx
    if qx * out[0] + qy * out[1] < 0:
        qx, qy = -qx, -qy
    return sh[0] + nx * along + qx * h, sh[1] + ny * along + qy * h


def _hand(c, el, wr, kind, u, lw):
    dx, dy = wr[0] - el[0], wr[1] - el[1]
    n = math.hypot(dx, dy) or 1.0
    dx, dy = dx / n, dy / n
    if kind == "open":
        cx, cy = wr[0] + dx * 1.2 * u, wr[1] + dy * 1.2 * u
        for a in (-40, -14, 12, 38):
            ca, sa = math.cos(math.radians(a)), math.sin(math.radians(a))
            fx, fy = dx * ca - dy * sa, dx * sa + dy * ca
            _line(c, [(cx + fx * 1.5 * u, cy + fy * 1.5 * u), (cx + fx * 4.4 * u, cy + fy * 4.4 * u)], lw * 0.9)
        _ellipse(c, cx, cy, 2.4 * u, 2.4 * u)
        _fill_stroke(c, lw)
        return
    if kind == "point":
        _line(c, [wr, (wr[0] + dx * 6.5 * u, wr[1] + dy * 6.5 * u)], lw)
    elif kind == "thumb":
        _line(c, [wr, (wr[0], wr[1] - 5.5 * u)], lw * 1.5)
    if kind in ("point", "thumb", "fist"):
        _ellipse(c, wr[0], wr[1], 2.6 * u, 2.6 * u)
        _fill_stroke(c, lw)
        _line(c, [(wr[0] - dy * 1.4 * u, wr[1] + dx * 1.4 * u), (wr[0] + dy * 1.4 * u, wr[1] - dx * 1.4 * u)], lw * 0.6)
        return
    _ellipse(c, wr[0], wr[1], 2.3 * u, 2.3 * u)
    _fill_stroke(c, lw)


def _eyes(c, ex, eye_y, r, ry, s, mood, thin):
    blink, eyes = s.get("blink", 0), s.get("eyes", "open")
    px = s.get("look_x", 0) * r * 0.06
    for k in (-1, 1):
        cx = ex + k * r * 0.33
        if blink > 0.5 or eyes == "closed":
            c.new_path()
            c.arc(cx, eye_y - r * 0.04, r * 0.11, 0.35, math.pi - 0.35)
            _stroke(c, thin)
        elif mood == "laughing" or s.get("eye_smile", 0) > 0.55:
            c.new_path()
            c.arc(cx, eye_y + r * 0.06, r * 0.11, math.pi + 0.35, -0.35)
            _stroke(c, thin * 1.15)
        elif mood in ("surprised", "scared") or eyes == "wide":
            _ellipse(c, cx, eye_y, r * 0.15, r * 0.18)
            _fill_stroke(c, thin)
            pr = r * (0.045 if mood == "scared" else 0.075)
            _ellipse(c, cx + px, eye_y + r * 0.02, pr, pr)
            c.set_source_rgb(*INK)
            c.fill()
        else:
            lid = 0.55 if (mood == "smug" or eyes == "squint") else 0.8 if mood == "sad" else 1.0
            _ellipse(c, cx + px, eye_y + ry * (1 - lid) * 0.5, r * 0.1, ry * lid)
            c.set_source_rgb(*INK)
            c.fill()
            _ellipse(c, cx + px + r * 0.03, eye_y - ry * 0.35 * lid, r * 0.03, r * 0.03)
            c.set_source_rgb(*PAPER)
            c.fill()
            if lid < 1 and mood != "sad":
                top = eye_y - ry * lid * 0.45
                _line(c, [(cx - r * 0.15, top), (cx + r * 0.15, top)], thin)
            if mood == "sad":  # drooping lids: inner corner high, outer low
                _line(c, [(cx - k * r * 0.15, eye_y - ry * 1.2), (cx + k * r * 0.16, eye_y - ry * 0.55)], thin)


def _brows(c, ex, by, r, s, mood, thin, lw):
    down = s.get("brow_down", 0)
    for k in (-1, 1):
        o, i_ = ex + k * r * 0.48, ex + k * r * 0.16
        if mood == "angry" or down > 0.5:
            _line(c, [(o, by - r * 0.08), (i_, by + r * 0.09)], lw)
        elif mood in ("sad", "scared"):
            _line(c, [(o, by + r * 0.06), (i_, by - r * 0.08)], thin)
        elif mood == "surprised":
            c.new_path()
            c.arc(ex + k * r * 0.33, by + r * 0.06, r * 0.16, math.pi + 0.6, 2 * math.pi - 0.6)
            _stroke(c, thin)
        else:
            c.new_path()
            c.move_to(o, by + r * 0.06)
            c.curve_to(ex + k * r * 0.38, by - r * 0.06, ex + k * r * 0.24, by - r * 0.06,
                       i_ + k * r * 0.02, by + r * 0.04 + r * 0.12 * down)
            _stroke(c, thin)


def _drop(c, x, y, size, lw):
    c.new_path()
    c.move_to(x, y - size)
    c.curve_to(x + size * 0.7, y, x + size * 0.7, y + size * 0.6, x, y + size * 0.6)
    c.curve_to(x - size * 0.7, y + size * 0.6, x - size * 0.7, y, x, y - size)
    c.close_path()
    _fill_stroke(c, lw)


def _emote(c, r, mood, pose, t, lw):
    """Comic marks around the head: ! ? sweat, tears, an anger mark, laugh lines."""
    bob = math.sin(t * 4) * r * 0.05
    if mood == "surprised":
        x0, y0 = r * 1.2, -r * 1.1 + bob
        _line(c, [(x0 + r * 0.04, y0 - r * 0.38), (x0, y0)], lw * 1.4)
        _ellipse(c, x0 - r * 0.01, y0 + r * 0.15, r * 0.055, r * 0.055)
        c.set_source_rgb(*INK)
        c.fill()
    elif pose == "think":
        x0, y0, rr = r * 1.2, -r * 1.25 + bob, r * 0.14
        c.new_path()
        c.arc(x0, y0, rr, math.pi, math.pi * 2.5)
        c.line_to(x0, y0 + rr * 1.7)
        _stroke(c, lw * 1.1)
        _ellipse(c, x0, y0 + rr * 2.4, r * 0.05, r * 0.05)
        c.set_source_rgb(*INK)
        c.fill()
    if mood == "scared":
        _drop(c, r * 0.98, -r * 0.5 + ((t * 0.6) % 1) * r * 0.4, r * 0.14, lw * 0.8)
    elif mood == "sad":
        _drop(c, r * 0.36, r * 0.15 + ((t * 0.7) % 1) * r * 0.45, r * 0.09, lw * 0.7)
    elif mood == "angry":
        x0, y0 = r * 0.72, -r * 0.72
        p = 1 + 0.15 * math.sin(t * 8)
        for sx, sy in ((1, 1), (-1, 1), (1, -1), (-1, -1)):
            _line(c, [(x0 + sx * 0.04 * r * p, y0 + sy * 0.18 * r * p), (x0 + sx * 0.04 * r * p, y0 + sy * 0.04 * r * p),
                      (x0 + sx * 0.18 * r * p, y0 + sy * 0.04 * r * p)], lw * 0.9)
    elif mood == "laughing":
        for k in (-1, 1):
            for j in range(3):
                yy = -r * 0.35 + j * r * 0.25
                _line(c, [(k * r * 1.18, yy), (k * r * 1.4, yy - r * 0.08)], lw * 0.8)


def _head(c, kind, r, lw, s):
    thin = lw * 0.8
    # behind the head: bun, side hair, spikes, ears
    if kind in ("young_woman", "old_woman"):
        _ellipse(c, 0, -r * 1.02, r * 0.34, r * 0.3)
        _fill_stroke(c, lw)
    if kind == "young_man":
        c.new_path()
        n = 9
        a0, a1 = math.radians(190), math.radians(350)
        c.move_to(0, 0)
        for k in range(2 * n + 1):
            a = a0 + (a1 - a0) * k / (2 * n)
            rr = r * (1.36 if k % 2 else 0.98) * (1.0 if 3 < k < 2 * n - 2 else 0.93)
            c.line_to(math.cos(a) * rr, math.sin(a) * rr)
        c.close_path()
        _fill_stroke(c, lw)
    if kind == "old_man":
        for k in (-1, 1):
            for bx, by, br in ((0.92, -0.32, 0.26), (0.98, -0.05, 0.24), (0.9, 0.2, 0.2)):
                _ellipse(c, k * r * bx, r * by, r * br, r * br)
                _fill_stroke(c, thin)
    if kind != "young_man":
        for k in (-1, 1):
            _ellipse(c, k * r * 0.98, r * 0.12, r * 0.15, r * 0.19)
            _fill_stroke(c, lw)

    _ellipse(c, 0, 0, r, r)
    _fill_stroke(c, lw * 1.1)

    ex = s.get("look_x", 0) * r * 0.45  # features slide towards the facing side: a three-quarter view
    mood = s.get("mood", "neutral")
    t = s.get("t", 0.0)
    old = kind in ("old_man", "old_woman")
    eye_y = -r * (0.02 if old else 0.08) - s.get("brow_up", 0) * r * 0.04

    # hair lines and marks on the face
    if kind == "young_woman":
        c.new_path()
        c.move_to(-r * 0.92, r * 0.25)
        c.curve_to(-r * 0.95, -r * 0.6, -r * 0.3, -r * 1.0, r * 0.15, -r * 0.98)
        _stroke(c, thin)
        c.new_path()
        c.move_to(-r * 0.35, -r * 0.93)
        c.curve_to(r * 0.25, -r * 0.55, r * 0.75, -r * 0.6, r * 0.93, r * 0.05)
        _stroke(c, thin)
    elif kind == "old_woman":
        c.new_path()
        c.move_to(0, -r * 0.98)
        c.curve_to(-r * 0.45, -r * 0.85, -r * 0.85, -r * 0.55, -r * 0.95, -r * 0.1)
        c.move_to(0, -r * 0.98)
        c.curve_to(r * 0.45, -r * 0.85, r * 0.85, -r * 0.55, r * 0.95, -r * 0.1)
        c.move_to(-r * 0.1, -r * 0.8)
        c.curve_to(-r * 0.45, -r * 0.7, -r * 0.7, -r * 0.45, -r * 0.8, -r * 0.2)
        c.move_to(r * 0.1, -r * 0.8)
        c.curve_to(r * 0.45, -r * 0.7, r * 0.7, -r * 0.45, r * 0.8, -r * 0.2)
        _stroke(c, thin)
        _ellipse(c, ex, -r * 0.45, r * 0.065, r * 0.065)  # bindi
        c.set_source_rgb(*INK)
        c.fill()
        for k in (-1, 1):  # smile lines
            c.new_path()
            c.arc(k * r * 0.6, r * 0.32, r * 0.1, -0.6 if k > 0 else math.pi - 0.9, 0.9 if k > 0 else math.pi + 0.6)
            _stroke(c, thin * 0.8)
    elif kind == "old_man":
        for wy, ww in ((-0.66, 0.2), (-0.56, 0.26)):
            _line(c, [(ex - r * ww, r * wy), (ex + r * ww, r * wy)], thin)

    ry = r * (0.14 if old else 0.17)
    _eyes(c, ex, eye_y, r, ry, s, mood, thin)
    by = eye_y - r * (0.32 + 0.1 * s.get("brow_up", 0)) - (r * 0.1 if old else 0)
    _brows(c, ex, by, r, s, mood, thin, lw)
    if kind == "young_woman" and s.get("blink", 0) < 0.5:  # lashes
        for k in (-1, 1):
            _line(c, [(ex + k * r * 0.42, eye_y - ry * 0.7), (ex + k * r * 0.52, eye_y - ry * 1.0)], thin * 0.8)
            _line(c, [(ex + k * r * 0.44, eye_y - ry * 0.3), (ex + k * r * 0.55, eye_y - ry * 0.45)], thin * 0.8)
    if old:  # round glasses
        gr = r * 0.25
        for k in (-1, 1):
            _ellipse(c, ex + k * r * 0.33, eye_y, gr, gr)
            _stroke(c, thin)
            _line(c, [(ex + k * (r * 0.33 + gr), eye_y - r * 0.02), (k * r * 0.97, eye_y - r * 0.06)], thin)
        c.new_path()
        c.arc(ex, eye_y + r * 0.02, r * 0.08, math.pi, 2 * math.pi)
        _stroke(c, thin)

    # mouth (lip-synced), then the moustache over its top edge
    my = {"old_man": 0.56, "old_woman": 0.42}.get(kind, 0.36) * r
    _mouth(c, ex, my, r, s.get("mouth"), s.get("smile", 0.4), lw, mood, t)
    if kind == "old_man":
        c.new_path()
        mx, mt = ex, r * 0.3
        c.move_to(mx, mt)
        c.curve_to(mx + r * 0.2, mt - r * 0.1, mx + r * 0.42, mt - r * 0.02, mx + r * 0.46, mt + r * 0.16)
        c.curve_to(mx + r * 0.3, mt + r * 0.2, mx + r * 0.15, mt + r * 0.12, mx, mt + r * 0.14)
        c.curve_to(mx - r * 0.15, mt + r * 0.12, mx - r * 0.3, mt + r * 0.2, mx - r * 0.46, mt + r * 0.16)
        c.curve_to(mx - r * 0.42, mt - r * 0.02, mx - r * 0.2, mt - r * 0.1, mx, mt)
        c.close_path()
        _fill_stroke(c, thin)

    if kind in ("young_woman", "old_woman"):  # earrings
        for k in (-1, 1):
            _ellipse(c, k * r * 0.98, r * 0.42, r * 0.09, r * 0.09)
            _fill_stroke(c, thin)
    _emote(c, r, mood, s.get("pose", "stand"), t, lw)


def preview(look, W=360, H=480):
    """PNG of one character on white, for the job's design folder."""
    import io
    surf = cairo.ImageSurface(cairo.FORMAT_RGB24, W, H)
    c = cairo.Context(surf)
    c.set_source_rgb(*PAPER)
    c.paint()
    draw(c, look, dict(x=W / 2, y=H * 0.92, size=H * 0.82, facing=1, arm_l=(-30, 0), arm_r=(40, 60),
                       leg_l=(-4, 0), leg_r=(4, 0), smile=0.6, mouth=(0.6, 0.1, 0.0)))
    buf = io.BytesIO()
    surf.write_to_png(buf)
    return buf.getvalue()


# ----------------------------------------------------------------- backgrounds
def paperize(surf, fade=0.5):
    """Grey, faded line art (in place) so the black figures stay in front of the set."""
    surf.flush()
    h, stride = surf.get_height(), surf.get_stride()
    px = np.ndarray((h, stride // 4, 4), np.uint8, surf.get_data())
    f = px.astype(np.float32)
    lum = 0.114 * f[..., 0] + 0.587 * f[..., 1] + 0.299 * f[..., 2]
    a = f[..., 3] if surf.get_format() == cairo.FORMAT_ARGB32 else 255.0
    out = np.clip(a - (a - lum) * fade, 0, 255).astype(np.uint8)
    px[..., 0] = px[..., 1] = px[..., 2] = out
    surf.mark_dirty()
    return surf


INDOOR = ("room", "home", "house", "kitchen", "living", "class", "school", "office", "bedroom", "hall", "library",
          "hospital", "restaurant", "cafe", "inside", "indoor", "studio", "shop", "store")
STREET = ("street", "road", "city", "market", "town", "station", "bazaar", "traffic", "downtown")


def doodle_set(desc, W, H):
    """Built-in line-art place (room, street or outdoors) for when the AI set is missing."""
    d = str(desc).lower()
    surf = cairo.ImageSurface(cairo.FORMAT_RGB24, W, H)
    c = cairo.Context(surf)
    c.set_source_rgb(*PAPER)
    c.paint()
    lw = max(H * 0.004, 1.5)
    if any(w in d for w in INDOOR):
        wall = H * 0.7
        _line(c, [(0, wall), (W, wall)], lw)
        _line(c, [(0, wall + H * 0.025), (W, wall + H * 0.025)], lw * 0.6)
        for k in range(-6, 7):
            _line(c, [(W / 2 + k * W * 0.08, wall + H * 0.025), (W / 2 + k * W * 0.17, H)], lw * 0.45)
        wx, wy, ww, wh = W * 0.6, H * 0.14, W * 0.2, H * 0.32
        c.new_path()
        c.rectangle(wx, wy, ww, wh)
        _stroke(c, lw)
        _line(c, [(wx + ww / 2, wy), (wx + ww / 2, wy + wh)], lw * 0.7)
        _line(c, [(wx, wy + wh / 2), (wx + ww, wy + wh / 2)], lw * 0.7)
        for k, x0 in ((-1, wx), (1, wx + ww)):
            c.new_path()
            c.move_to(x0 - k * W * 0.005, wy - H * 0.02)
            c.curve_to(x0 + k * W * 0.03, wy + wh * 0.4, x0 - k * W * 0.01, wy + wh * 0.8, x0 + k * W * 0.025, wy + wh * 1.08)
            _stroke(c, lw * 0.8)
        _line(c, [(wx - W * 0.03, wy - H * 0.02), (wx + ww + W * 0.03, wy - H * 0.02)], lw)
        fx, fy, fw, fh = W * 0.16, H * 0.2, W * 0.12, H * 0.15
        c.new_path()
        c.rectangle(fx, fy, fw, fh)
        _stroke(c, lw)
        _line(c, [(fx + fw * 0.1, fy + fh * 0.85), (fx + fw * 0.4, fy + fh * 0.35), (fx + fw * 0.6, fy + fh * 0.6),
                  (fx + fw * 0.75, fy + fh * 0.45), (fx + fw * 0.9, fy + fh * 0.85)], lw * 0.7)
        px_, py_ = W * 0.9, wall  # a potted plant
        c.new_path()
        c.move_to(px_ - W * 0.025, py_ - H * 0.07)
        c.line_to(px_ + W * 0.025, py_ - H * 0.07)
        c.line_to(px_ + W * 0.018, py_)
        c.line_to(px_ - W * 0.018, py_)
        c.close_path()
        _fill_stroke(c, lw)
        for a in (-50, -25, 0, 25, 50):
            dx, dy = _dir(180 + a)
            c.new_path()
            c.move_to(px_, py_ - H * 0.07)
            c.curve_to(px_ + dx * H * 0.05, py_ - H * 0.1, px_ + dx * H * 0.09, py_ - H * 0.07 + dy * H * 0.1,
                       px_ + dx * H * 0.1, py_ - H * 0.07 + dy * H * 0.13)
            _stroke(c, lw * 0.8)
    elif any(w in d for w in STREET):
        horizon = H * 0.68
        heights = (0.32, 0.46, 0.27, 0.42, 0.36, 0.5, 0.3, 0.44)
        x, k = -W * 0.02, 0
        while x < W:
            bw, bh = W * 0.13, H * heights[k % len(heights)]
            c.new_path()
            c.rectangle(x, horizon - bh, bw, bh)
            _fill_stroke(c, lw)
            for row in range(int(bh / (H * 0.07))):
                for col in range(3):
                    c.new_path()
                    c.rectangle(x + bw * (0.12 + col * 0.3), horizon - bh + H * (0.03 + row * 0.07), bw * 0.16, H * 0.035)
                    _stroke(c, lw * 0.6)
            x += bw * 1.06
            k += 1
        _line(c, [(0, horizon), (W, horizon)], lw)
        _line(c, [(0, H * 0.76), (W, H * 0.76)], lw * 0.8)
        lx = W * 0.86
        _line(c, [(lx, H * 0.76), (lx, H * 0.36), (lx - W * 0.03, H * 0.34)], lw * 1.2)
        _ellipse(c, lx - W * 0.035, H * 0.355, W * 0.012, H * 0.012)
        _fill_stroke(c, lw)
    else:
        horizon = H * 0.64
        c.new_path()
        c.move_to(0, horizon)
        c.curve_to(W * 0.2, H * 0.5, W * 0.35, H * 0.52, W * 0.5, horizon)
        c.curve_to(W * 0.65, H * 0.54, W * 0.85, H * 0.5, W, horizon - H * 0.03)
        _stroke(c, lw)
        _line(c, [(0, horizon + H * 0.04), (W, horizon + H * 0.04)], lw * 0.6)
        sx, sy, sr = W * 0.82, H * 0.15, H * 0.05
        _ellipse(c, sx, sy, sr, sr)
        _fill_stroke(c, lw)
        for k in range(10):
            dx, dy = _dir(k * 36)
            _line(c, [(sx + dx * sr * 1.35, sy + dy * sr * 1.35), (sx + dx * sr * 1.8, sy + dy * sr * 1.8)], lw * 0.8)
        for cx0, cy0 in ((W * 0.3, H * 0.14), (W * 0.55, H * 0.22)):
            for ox, oy, rr in ((-0.04, 0.01, 0.035), (0, -0.01, 0.045), (0.045, 0.01, 0.035)):
                _ellipse(c, cx0 + ox * W, cy0 + oy * H, rr * W, rr * W * 0.75)
                _fill_stroke(c, lw * 0.8)
        tx = W * 0.14
        _line(c, [(tx - W * 0.012, horizon + H * 0.06), (tx - W * 0.008, horizon - H * 0.2)], lw)
        _line(c, [(tx + W * 0.012, horizon + H * 0.06), (tx + W * 0.008, horizon - H * 0.2)], lw)
        for ox, oy, rr in ((-0.04, -0.27, 0.05), (0.04, -0.27, 0.05), (0, -0.33, 0.06), (0, -0.24, 0.045)):
            _ellipse(c, tx + ox * W, horizon + oy * H, rr * W, rr * W * 0.85)
            _fill_stroke(c, lw)
        for k in range(14):
            gx, gy = ((k * 0.618) % 1) * W, H * (0.9 + 0.08 * ((k * 0.382) % 1))
            for a in (-25, 0, 25):
                dx, dy = _dir(180 + a)
                _line(c, [(gx, gy), (gx + dx * H * 0.02, gy + dy * H * 0.03)], lw * 0.6)
    return paperize(surf, 0.55)
