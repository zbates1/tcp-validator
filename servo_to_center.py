#!/usr/bin/env python3
import cv2, numpy as np, time, threading, os, re, json
import cv_algorithms as cva
from cv_algorithms import *

# ── Config ────────────────────────────────────────────────────────────────────
PI_HOST, PI_PORT = "192.168.0.21", 8080
XY_CAM    = 0          # bottom camera (bore -> X/Y). Was cam1 in older recordings; swap if panels look wrong
YZ_CAM    = 1          # side camera (bottom of shaft -> Z)
XY_ZOOM   = 2.75       # Pi digital zoom, set automatically. The 10.8.26 footage (1.0px bore detection) is ~2.75x
YZ_ZOOM   = 1.0        # side detection was tested at 1x
ARM_IPS   = {1: "192.168.0.3", 2: "192.168.0.4", 3: "192.168.0.5"}   # --arm N, same numbering as the GUI
ARM_ROLES = {1: "extruder", 2: "light pipe", 3: "pick-and-place"}

DEAD_BAND    = 5       # px — XY done within this radius of the bottom-cam crosshair
Z_DEAD_BAND  = 1.5     # px — Z done when the shaft bottom is within this many rows of the side-cam crosshair row
# z and SPACE servo in steps: move, stop, wait SETTLE_TIME, measure on MEASURE_FRAMES still frames, repeat.
# Frames grabbed while the arm moves are blurred and late; acting on them overshot the needle out of view.
# Kept small and slow on purpose: a fast controller with big steps commonly took the needle out of view.
STEP_GAIN    = 0.7     # fraction of the measured distance to center taken per step (<1, so a scale error can't overshoot)
MAX_STEP     = 0.0003  # m — largest XY servo step
Z_MAX_STEP   = 0.0003  # m — largest Z servo step
Z_PROBE      = 0.0002  # m — first Z step; measures the side cam's px/mm and which way is up
SETTLE_TIME  = 1.0     # s after each move before measuring: the needle stops shaking and the stream catches up
MEASURE_FRAMES = 5     # detections per measurement (median)
MAX_STEPS    = 30      # per z / SPACE press
STEP_SPEED   = 0.005   # m/s — moveL speed for servo and calibration moves
STEP_ACCEL   = 0.05    # m/s² — gentle, so the needle doesn't wobble
JOG_STEP     = 0.001   # m per WASD / r/f press
JOG_SPEED    = 0.010   # m/s
CAL_DIST     = 0.0002  # m per calibration move (0.2 mm); each snapshot is a median of CAL_FRAMES detections
CAL_FRAMES   = 5
EDGE_MARGIN  = 40      # px — during calibration, a bore this close to the frame edge counts as out of view
TRAVEL_LIMIT = 0.010   # m — z/SPACE stop instead of moving further than this from where they started

# Crosshairs. The cameras' image centers don't see the same point, so t sets them from the needle instead: put it in
# best focus in both cameras, press t, and its bore (bottom cam) and bottom center (side cam) become the targets.
CROSSHAIRS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "crosshairs.json")  # none: image centers
TEACH_FRAMES = 30      # detections per camera when t sets the crosshairs (median; the Pi streams 15 fps)
TEACH_SPREAD = (6.0, 1.5)  # px — warn when 10% of the bottom / side cam's detections are further than this from their
                           # median (still moving?). Still needle 12.8.26: 3.3-5.0px (Hough bore) / 0.4-0.7px
FINE_JOG_STEP = 0.0001 # m per shift+WASD / shift+r/f press, for finding best focus
FOCUS_HALF = (80, 50)  # px — focus window half size around the bore / the needle bottom
# ─────────────────────────────────────────────────────────────────────────────


def _rezoom(pt, size, z_from, z_to):
    """Pixel pt seen at Pi zoom z_from -> the same point at z_to. The Pi zooms by cropping the center and resizing."""
    c = np.asarray(size, dtype=float) / 2
    return [float(v) for v in c + (np.asarray(pt, dtype=float) - c) * z_to / z_from]


def load_crosshairs():
    """Crosshairs saved by t, moved to the current XY_ZOOM / YZ_ZOOM if those changed since. None if never set."""
    if not os.path.exists(CROSSHAIRS_FILE):
        return None
    with open(CROSSHAIRS_FILE) as f:
        ch = json.load(f)
    for cam, zoom in (("xy", XY_ZOOM), ("yz", YZ_ZOOM)):
        if ch[cam + "_zoom"] != zoom:
            print(f"Crosshairs: {cam.upper()} was set at {ch[cam + '_zoom']}x zoom, moved to the current {zoom}x")
            ch[cam] = _rezoom(ch[cam], ch[cam + "_size"], ch[cam + "_zoom"], zoom)
            ch[cam + "_zoom"] = zoom
    return ch


def set_crosshairs(grab_xy, grab_yz, last_tip, tcp, arm):
    """Step 0 (t key): the needle is where both cameras see it in best focus. Its bore (bottom cam) and the center of
    its bottom end (side cam), each the median of TEACH_FRAMES detections, become the crosshairs and are saved to
    CROSSHAIRS_FILE with the TCP pose; the previous file is kept as *.prev.json.
    Returns (crosshairs or None on failure, one-line message)."""
    time.sleep(SETTLE_TIME)
    bores, bottoms = [], []
    for _ in range(TEACH_FRAMES):
        f, s = grab_xy(), grab_yz()
        b = detect_bottom(f, last_tip)[0]
        if b is not None and cva.last_bore_method != "min":
            bores.append(b)
        n = detect_side(s)[0]
        if n is not None and cva.last_side_method == "refined":   # the endpoint fallback is a wall corner, not center
            bottoms.append(n)
        time.sleep(1 / 15)                        # the Pi streams 15 fps: a new frame each time
    need = TEACH_FRAMES // 2 + 1
    if len(bores) < need:
        return None, f"Crosshairs not set: bottom cam found the bore on only {len(bores)}/{TEACH_FRAMES} frames"
    if len(bottoms) < need:
        return None, (f"Crosshairs not set: side cam found the needle's bottom center on only "
                      f"{len(bottoms)}/{TEACH_FRAMES} frames")
    xy, yz = np.median(bores, axis=0), np.median(bottoms, axis=0)
    spread = [float(np.percentile(np.hypot(*(np.asarray(p, float) - m).T), 90)) for p, m in ((bores, xy), (bottoms, yz))]
    ch = {"xy": [float(v) for v in xy], "yz": [float(v) for v in yz],
          "xy_zoom": XY_ZOOM, "yz_zoom": YZ_ZOOM,
          "xy_size": list(f.shape[1::-1]), "yz_size": list(s.shape[1::-1]),
          "spread_px": [round(v, 2) for v in spread], "arm": arm, "tcp": [float(v) for v in tcp],
          "set": time.strftime("%Y-%m-%d %H:%M:%S")}
    if os.path.exists(CROSSHAIRS_FILE):
        os.replace(CROSSHAIRS_FILE, CROSSHAIRS_FILE.replace(".json", ".prev.json"))
    with open(CROSSHAIRS_FILE, "w") as fh:
        json.dump(ch, fh, indent=2)
    msg = (f"Crosshairs set: bore ({xy[0]:.1f}, {xy[1]:.1f}), needle bottom ({yz[0]:.1f}, {yz[1]:.1f}). "
           f"Saved to {os.path.basename(CROSSHAIRS_FILE)}")
    print("  " + msg)
    print(f"  from {len(bores)} + {len(bottoms)} frames; 90% within {spread[0]:.1f} / {spread[1]:.1f}px of the median")
    print("  TCP pose:", [round(float(p), 5) for p in tcp])
    if spread[0] > TEACH_SPREAD[0] or spread[1] > TEACH_SPREAD[1]:
        msg += f" - WARNING detections spread {spread[0]:.1f} / {spread[1]:.1f}px: still moving? Press t again"
    return ch, msg


def z_step(e_row, z_k):
    """Step 1 (z key): one robot Z move from the side cam's row error (> 0 means the tip is above center).
    z_k = px of row error per m of robot Z, learned from the moves. Unknown -> a Z_PROBE step that assumes the camera
    is upright; the probe measures z_k and its sign, so an upside-down camera only costs that one step."""
    if z_k is None:
        return [0.0, 0.0, -float(np.sign(e_row)) * Z_PROBE]
    return [0.0, 0.0, float(np.clip(-STEP_GAIN * e_row / z_k, -Z_MAX_STEP, Z_MAX_STEP))]


def xy_step(e_xy, cal):
    """Step 3 (SPACE): one robot X/Y move through the calibrated Jacobian, STEP_GAIN of the way to the crosshair and
    at most MAX_STEP. Z and rotation stay put."""
    d = STEP_GAIN * (cal["xy_inv"] @ np.asarray(e_xy, dtype=float))
    n = float(np.linalg.norm(d))
    if n > MAX_STEP:
        d *= MAX_STEP / n
    return [float(d[0]), float(d[1]), 0.0]


def move_by(ctrl, recv, d, speed=STEP_SPEED):
    """Translate the TCP by d = (dx, dy, dz) m in base axes; returns once the arm has stopped (blocking moveL,
    orientation unchanged). Not speedL: ur_rtde keeps a speedL running until the next speed command, so a timed
    speedL jog doesn't stop when its time is up."""
    p = list(recv.getActualTCPPose())
    for i in range(3):
        p[i] += float(d[i])
    return ctrl.moveL(p, speed, STEP_ACCEL)


def _near_edge(pt, shape, margin=EDGE_MARGIN):
    h, w = shape[:2]
    return not (margin <= pt[0] < w - margin and margin <= pt[1] < h - margin)


def _would_do(e_xy, e_side):
    """Offline replay: which step would be moving on this frame."""
    if e_side is not None and abs(e_side[1]) >= Z_DEAD_BAND:
        return "Z (step 1)"
    if e_xy is None:
        return "XY: no bore detection"
    return "XY (step 3)" if np.hypot(*e_xy) >= DEAD_BAND else "CENTERED"


def _ema(prev, tip):
    """EMA on a detection; drops to None when the detection is lost so the arm never acts on a stale position."""
    if tip is None:
        return None
    t = np.array(tip, dtype=float)
    return t if prev is None else SMOOTH_ALPHA * t + (1 - SMOOTH_ALPHA) * prev


def _status(phase, e_xy, e_side, step=None):
    xy = f"{np.hypot(*e_xy):.1f}px" if e_xy is not None else "--"
    z = f"{e_side[1]:+.1f}px" if e_side is not None else "--"
    s = f"{phase}   XY err {xy}   Z err {z}"
    if step is not None:
        s += f"   last step ({step[0]*1e3:+.3f}, {step[1]*1e3:+.3f}, {step[2]*1e3:+.3f}) mm"
    return s


def _label(panel, text, y, color):
    """Outlined text line on a camera panel, so it reads on bright and dark backgrounds."""
    cv2.putText(panel, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 0), 5)
    cv2.putText(panel, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2)


def _composite(panel_xy, panel_yz, status, notice="", height=540):
    def _scale(img):
        h, w = img.shape[:2]
        return cv2.resize(img, (int(w * height / h), height))
    out = _scale(panel_xy) if panel_yz is None else np.hstack([_scale(panel_xy), _scale(panel_yz)])
    cv2.putText(out, status, (10, height - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    if notice:   # last key result (calibration outcome, why SPACE was refused, ...) so it isn't only in the terminal
        cv2.putText(out, notice, (10, height - 48), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 5)
        cv2.putText(out, notice, (10, height - 48), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    return out


def calibrate(ctrl, recv, grab_xy, last_tip):
    """Step 2 (c key): move +X and +Y by CAL_DIST (translation only) and watch the bottom cam. If a move takes the bore
    out of view, go back and try the opposite direction. Every move returns to the exact start pose. The side cam
    isn't used: it only drives Z.
    Returns ({"xy_inv": 2x2 m per px} or None on failure, one-line message)."""
    def fail(msg):
        print("  " + msg)
        return None, "Calibration failed: " + msg

    def snap():
        """Median bore over CAL_FRAMES still frames; None if most frames lose it or see it at the frame edge."""
        time.sleep(SETTLE_TIME)
        pts = []
        for _ in range(CAL_FRAMES):
            f = grab_xy()
            b = detect_bottom(f, last_tip)[0]
            if b is not None and cva.last_bore_method != "min" and not _near_edge(b, f.shape):
                pts.append(b)
            time.sleep(0.04)                      # let the stream deliver a new frame
        return tuple(float(x) for x in np.median(pts, axis=0)) if len(pts) > CAL_FRAMES // 2 else None

    start = list(recv.getActualTCPPose())
    def go(axis, dist):                           # absolute: start pose shifted along base X or Y
        p = list(start)
        p[axis] += dist
        if not ctrl.moveL(p, STEP_SPEED, STEP_ACCEL):
            raise RuntimeError("moveL refused (protective stop or not in remote control?)")
        return recv.getActualTCPPose()[axis] - start[axis]   # what it actually moved

    print(f"Calibrating XY — moves X, Y by {CAL_DIST*1000:g} mm and back (translation only)...")
    b0 = snap()
    if b0 is None:
        return fail("bottom cam can't see the bore - jog it into view first")
    cols = []
    try:
        for axis, name in enumerate("XY"):
            col = None
            for sign in (1, -1):
                moved = go(axis, sign * CAL_DIST)
                b1 = snap()
                go(axis, 0.0)                     # back to the start pose either way
                if b1 is not None:
                    d = np.subtract(b1, b0)
                    col = d / moved
                    print(f"  {'+-'[sign < 0]}{name} {abs(moved)*1e3:.3f} mm: bottom ({d[0]:+.1f}, {d[1]:+.1f})px")
                    break
                print(f"  {'+-'[sign < 0]}{name}: bore went out of view - moved back" +
                      (", trying the other way" if sign > 0 else ""))
            if col is None:
                return fail(f"bore goes out of view on both +{name} and -{name} - center it more and retry")
            cols.append(col)
            back = snap()                         # reference for the next axis, and a check that it came back
            if back is None:
                return fail(f"bore not in view after returning from the {name} moves")
            if np.hypot(*np.subtract(back, b0)) > 5:
                print(f"  warning: bore came back {np.hypot(*np.subtract(back, b0)):.1f}px from where it started")
            b0 = back
    except RuntimeError as e:
        return fail(str(e))

    J_xy = np.column_stack(cols)                  # px per m, 2x2 (robot X, Y)
    if abs(np.linalg.det(J_xy * CAL_DIST)) < 1 or np.linalg.cond(J_xy) > 300:
        return fail("bottom cam X/Y poorly conditioned - move needle and retry")
    msg = (f"XY calibrated: bottom cam ~{np.mean(np.linalg.svd(J_xy, compute_uv=False)) / 1000:.1f} px/mm. "
           f"Step 3: press SPACE to center XY")
    print("  " + msg)
    return {"xy_inv": np.linalg.inv(J_xy)}, msg


def set_zoom():
    """Set both cameras' zoom on the Pi, so the servo always runs at the zoom it was calibrated at."""
    import urllib.request
    for idx, level in ((XY_CAM, XY_ZOOM), (YZ_CAM, YZ_ZOOM)):
        try:
            urllib.request.urlopen(f"http://{PI_HOST}:{PI_PORT}/zoom?cam={idx}&level={level}", timeout=2).read()
        except OSError as e:
            print(f"WARNING: couldn't set cam{idx} zoom to {level}x ({e})")
    time.sleep(0.3)   # let frames at the new zoom arrive


def open_stream(idx, stop):
    """Background reader for one Pi MJPEG stream; returns (cap, grab) where grab() copies the newest frame."""
    url = f"http://{PI_HOST}:{PI_PORT}/cam{idx}.mjpg"
    cap = cv2.VideoCapture(url)
    assert cap.isOpened(), f"Cannot open {url}"
    lock, buf = threading.Lock(), [None]
    def _read():
        while not stop.is_set():
            ok, f = cap.read()
            if ok:
                with lock: buf[0] = f
    threading.Thread(target=_read, daemon=True).start()
    while buf[0] is None: time.sleep(0.01)
    def grab():
        with lock: return buf[0].copy()
    return cap, grab


def main(arm=1):
    import rtde_control, rtde_receive

    ip = ARM_IPS[arm]
    try:
        ctrl = rtde_control.RTDEControlInterface(ip)
        recv = rtde_receive.RTDEReceiveInterface(ip)
    except Exception as e:
        raise SystemExit(f"Can't connect to arm {arm} ({ARM_ROLES[arm]}) at {ip}: {e}\n"
                         f"Check it's powered on, reachable (ping {ip}) and in Remote Control mode, "
                         f"or pick another arm with --arm.")
    print(f"Connected to arm {arm} ({ARM_ROLES[arm]}) at {ip}")

    stop = threading.Event()
    set_zoom()
    cap_xy, grab_xy = open_stream(XY_CAM, stop)
    cap_yz, grab_yz = open_stream(YZ_CAM, stop)
    if max(crosshair_score(grab_xy()), crosshair_score(grab_yz())) > 30:   # clean frames score 0, burned-in 73+
        print("WARNING: the Pi is drawing its crosshair into the stream. Copy the current pi_stream_server.py to the\n"
              "         Pi and restart it. Erasing it here works, but side detection fails when the needle sits on\n"
              "         the center line.")
        raw_xy, raw_yz = grab_xy, grab_yz
        grab_xy = lambda: strip_crosshair(raw_xy())
        grab_yz = lambda: strip_crosshair(raw_yz())
    print(f"XY = cam{XY_CAM} (left panel), YZ = cam{YZ_CAM} (right panel) — swap XY_CAM/YZ_CAM if they look wrong")
    print(f"Zoom set on the Pi: XY {XY_ZOOM}x, side {YZ_ZOOM}x (re-applied before t, calibrating and centering)")
    crosshairs = load_crosshairs()
    if crosshairs:
        print(f"Crosshairs from {os.path.basename(CROSSHAIRS_FILE)} (set {crosshairs['set']}, arm {crosshairs['arm']}): "
              f"bore ({crosshairs['xy'][0]:.1f}, {crosshairs['xy'][1]:.1f}), "
              f"needle bottom ({crosshairs['yz'][0]:.1f}, {crosshairs['yz'][1]:.1f})")
    else:
        print("No crosshairs set yet - using the image centers. Do step 0 first.")
    print(f"Step 0: put the needle in best focus in both cameras (shift+WASD / shift+r/f jog {FINE_JOG_STEP*1000:g} mm,"
          f" watch 'focus'; b resets its 'best'), then t = set both crosshairs from the bore and the needle bottom")
    print("Step 1: z = side cam moves robot Z until the shaft bottom is on the crosshair row (no calibration)")
    print(f"Step 2: c = calibrate XY ({CAL_DIST*1000:g} mm X/Y moves, bottom cam only)")
    print("Step 3: SPACE = bottom cam centers X/Y. Translation only, Z untouched.")
    print(f"z and SPACE step: move, wait {SETTLE_TIME:g} s, measure on still frames, repeat")
    print(f"WASD=jog XY  r/f=jog Z ({JOG_STEP*1000:g} mm, shift: {FINE_JOG_STEP*1000:g} mm)  "
          f"z/SPACE again or any jog = stop  q=quit")
    cv2.namedWindow("servo", cv2.WINDOW_NORMAL)

    JOGS = {'w': [0,1,0], 's': [0,-1,0], 'a': [-1,0,0], 'd': [1,0,0], 'r': [0,0,1], 'f': [0,0,-1]}
    JOGS = {**{ord(k): (v, JOG_STEP) for k, v in JOGS.items()},                  # shift = fine, for focusing
            **{ord(k.upper()): (v, FINE_JOG_STEP) for k, v in JOGS.items()}}

    cal, mode, p0 = None, None, None                        # mode: None, "Z" (step 1) or "XY" (step 3)
    steps, t_meas, samples, misses, last_d = 0, 0.0, [], 0, None
    z_k, z_prev = None, None   # side-cam px of row error per m of Z (learned on the first z step); last Z measurement
    last_tip, s_xy, s_yz, bore_method = None, None, None, None
    notice, view = ("Click this window. Step 1: press z to align Z" if crosshairs else
                    "Click this window. Step 0: best focus in both cameras, then press t to set the crosshairs"), None
    prev_gray, lk_pt, lk_n = None, None, 0
    best_focus = [None, None]                               # highest focus seen per camera since start / b

    while True:
        frame, side = grab_xy(), grab_yz()

        # ── Bottom cam: bore -> X/Y ──────────────────────────────────────────
        circles   = []
        lk_mode   = False
        curr_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        tip = None
        if lk_pt is not None and prev_gray is not None and lk_n < LK_REACQUIRE_EVERY:
            new_pt = track_bore_lk(prev_gray, curr_gray, lk_pt)
            if new_pt is not None:
                lk_pt    = new_pt
                tip      = (int(round(float(new_pt[0]))), int(round(float(new_pt[1]))))
                last_tip = tip
                lk_mode  = True
                lk_n    += 1
        if not lk_mode:
            tip, circles, _ = detect_bottom(frame, last_tip)
            bore_method = cva.last_bore_method
            last_tip = tip or last_tip
            lk_pt    = np.float32(tip) if tip else None
            lk_n     = 0
        prev_gray = curr_gray
        s_xy = _ema(s_xy, tip)

        # ── Side cam: bottom of shaft -> Z ───────────────────────────────────
        tip_yz, side_lines = detect_side(side)
        s_yz = _ema(s_yz, tip_yz)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"): break
        if key in (ord("z"), 32):
            m = "Z" if key == ord("z") else "XY"
            if mode == m:
                mode, notice = None, ("Z align" if m == "Z" else "XY centering") + " stopped"
            elif m == "XY" and cal is None:
                notice = "SPACE ignored: XY not calibrated yet - press c first (step 2)"
            else:
                set_zoom()
                mode, p0 = m, np.array(recv.getActualTCPPose()[:3])
                steps, t_meas, samples, misses, z_prev = 0, time.time() + SETTLE_TIME, [], 0, None
                notice = ("Step 1: stepping Z until the needle bottom is on the side cam's crosshair row..." if m == "Z"
                          else "Step 3: stepping XY to the crosshair...")
            print(notice)
        if key == ord("t"):
            mode = None
            if view is not None:
                cv2.imshow("servo", _composite(*view, "Setting crosshairs - keep still..."))
                cv2.waitKey(1)
            set_zoom()
            new_ch, notice = set_crosshairs(grab_xy, grab_yz, last_tip, recv.getActualTCPPose(), arm)
            if new_ch is not None:
                crosshairs = new_ch
            print(notice)
            for _ in range(100):                  # drop keys pressed while frozen
                if cv2.waitKey(1) == -1: break
        if key == ord("b"):
            best_focus, notice = [None, None], "Focus 'best' reset"
        if key == ord("c"):
            mode = None
            if view is not None:
                cv2.imshow("servo", _composite(*view, "Calibrating XY... (window freezes ~10 s)"))
                cv2.waitKey(1)
            set_zoom()
            new_cal, notice = calibrate(ctrl, recv, grab_xy, last_tip)
            if new_cal is not None:
                cal = new_cal
            elif cal is not None:
                notice += " (keeping previous calibration)"
            for _ in range(100):                  # drop keys pressed while frozen, so a queued SPACE can't start
                if cv2.waitKey(1) == -1: break
        if key in JOGS:
            if mode: notice = "Jogged - stopped"
            mode = None
            dirn, step = JOGS[key]
            move_by(ctrl, recv, [j * step for j in dirn], JOG_SPEED)
            for _ in range(100):                  # drop key-repeat presses queued during the move
                if cv2.waitKey(1) == -1: break
            continue

        H, W = frame.shape[:2]
        CX, CY = crosshairs["xy"] if crosshairs else (W // 2, H // 2)                     # XY servo target
        SX, SY = crosshairs["yz"] if crosshairs else (side.shape[1] // 2, side.shape[0] // 2)   # SY: Z servo target
        e_xy   = (CX - s_xy[0], CY - s_xy[1]) if s_xy is not None else None
        e_side = (SX - s_yz[0], SY - s_yz[1]) if s_yz is not None else None

        # ── Step servo: after each move wait SETTLE_TIME, then use the median of MEASURE_FRAMES raw detections ──
        d, phase = None, "idle"
        if mode and time.time() < t_meas:
            phase = f"{mode}: settling"
        elif mode:
            samples.append(tip if mode == "XY" else tip_yz)   # raw, not the EMA: that still holds pre-move frames
            phase = f"{mode}: measuring"
            if len(samples) >= MEASURE_FRAMES:
                good, samples = [s for s in samples if s is not None], []
                if len(good) <= MEASURE_FRAMES // 2:
                    misses += 1
                    phase = f"{mode}: no detection"
                    if misses >= 5:
                        mode = None
                        notice = ("Stopped: side cam can't see the needle" if phase.startswith("Z")
                                  else "Stopped: bottom cam lost the bore")
                        print(notice)
                else:
                    misses = 0
                    m = np.median(np.array(good, dtype=float), axis=0)
                    if mode == "XY":
                        e = (CX - m[0], CY - m[1])
                        if np.hypot(*e) < DEAD_BAND:
                            mode, phase = None, "CENTERED"
                            notice = f"XY centered ({np.hypot(*e):.1f}px) in {steps} steps"
                            print(notice)
                            pose = recv.getActualTCPPose()
                            print("  TCP pose at center:", [round(float(p), 5) for p in pose])
                            if crosshairs and crosshairs["arm"] == arm:
                                dp = (np.array(pose[:3]) - crosshairs["tcp"][:3]) * 1e3
                                print(f"  vs the pose at t ({crosshairs['set']}): "
                                      f"({dp[0]:+.3f}, {dp[1]:+.3f}, {dp[2]:+.3f}) mm")
                        else:
                            d = xy_step(e, cal)
                            print(f"  XY step {steps + 1}: err ({e[0]:+.1f}, {e[1]:+.1f})px -> "
                                  f"move ({d[0]*1e3:+.3f}, {d[1]*1e3:+.3f}) mm")
                    else:
                        ez, z = SY - m[1], recv.getActualTCPPose()[2]
                        if z_prev is not None:            # learn px per m from the move just made
                            de, dz = ez - z_prev[0], z - z_prev[1]
                            if abs(dz) > 2e-5 and abs(de) >= 3:
                                k = de / dz
                                new = z_k is None or np.sign(k) != np.sign(z_k)
                                z_k = k if new else 0.5 * (z_k + k)
                                if new:
                                    print(f"  side cam: {abs(z_k) / 1000:.0f} px/mm" +
                                          (", upside down" if z_k < 0 else ""))
                            elif z_k is None:
                                mode = None
                                notice = (f"Stopped: side cam saw no change after a {abs(dz)*1e3:.2f} mm Z move "
                                          f"- check the side detection, or raise SETTLE_TIME if the stream lags")
                                print(notice)
                            if mode and z_prev[2] and abs(ez) > abs(z_prev[0]) + 30:
                                mode = None
                                notice = "Stopped: Z moved away from the line - side detection unreliable?"
                                print(notice)
                        if not mode:
                            phase = "Z STOPPED"
                        elif abs(ez) < Z_DEAD_BAND:
                            mode, phase = None, "Z ALIGNED"
                            notice = (f"Z aligned ({ez:+.1f}px) in {steps} steps. Step 2: press c to calibrate XY "
                                      f"(or SPACE if already calibrated)")
                            print(notice)
                            print("  TCP pose:", [round(float(p), 5) for p in recv.getActualTCPPose()])
                        else:
                            d = z_step(ez, z_k)
                            print(f"  Z step {steps + 1}: err {ez:+.1f}px -> move {d[2]*1e3:+.3f} mm" +
                                  (" (probe)" if z_k is None else ""))
                            z_prev = (ez, z, z_k is not None)

        stip = (int(s_xy[0]), int(s_xy[1])) if s_xy is not None else None
        syz  = (float(s_yz[0]), float(s_yz[1])) if s_yz is not None else None
        err  = float(np.hypot(*e_xy)) if e_xy is not None else float("inf")
        ld   = last_d if last_d is not None else [0.0] * 3
        panel_xy = draw_overlay(frame, stip, int(round(CX)), int(round(CY)), err, ld[0], ld[1], mode is not None,
                                circles, lk_mode, method=bore_method if tip else None)
        panel_yz = draw_side_overlay(side, syz, side_lines, z_band=Z_DEAD_BAND,
                                     target=(SX, SY) if crosshairs else None)
        for i, (panel, img, pt, y) in enumerate(((panel_xy, frame, tip, 154), (panel_yz, side, tip_yz, 64))):
            fs = focus_score(img, pt, FOCUS_HALF[i])                  # raw detection: the EMA lags behind jogs
            if fs is not None:
                best_focus[i] = fs if best_focus[i] is None else max(best_focus[i], fs)
            _label(panel, f"focus {fs:.1f}  (best {best_focus[i]:.1f}, b=reset)" if fs is not None else "focus --",
                   y, (255, 255, 255) if fs is None or fs < 0.97 * best_focus[i] else (0, 255, 0))
        if not crosshairs:
            _label(panel_xy, "crosshair = image center: focus both cameras, press t", 184, (0, 80, 255))
        status = _status(phase, e_xy, e_side, last_d)
        view = (panel_xy, panel_yz, status)
        cv2.imshow("servo", _composite(*view, notice))

        if mode and d is not None:
            target = np.array(recv.getActualTCPPose()[:3]) + d
            if np.linalg.norm(target - p0) > TRAVEL_LIMIT:
                mode = None
                notice = f"Next step would put the TCP over {TRAVEL_LIMIT*1e3:.0f} mm from the start - stopped"
            elif steps >= MAX_STEPS:
                mode = None
                notice = f"Not done after {MAX_STEPS} steps - stopped"
            elif not move_by(ctrl, recv, d):
                mode = None
                notice = "moveL refused (protective stop or not in remote control?) - stopped"
            else:
                steps, last_d, t_meas = steps + 1, d, time.time() + SETTLE_TIME
            if not mode:
                print(notice)

    stop.set()
    ctrl.stopL()
    cap_xy.release(); cap_yz.release(); cv2.destroyAllWindows()
    print("Stopped.")


def test_video(xy_path, yz_path=None):
    """Offline detection test — no robot needed.
    Shows XY bore detection (left) and YZ side-view (right) side by side, plus which phase the servo would be in.
    Keys: q=quit  space=pause  r=restart  m=toggle center/edge view"""
    cap_xy = cv2.VideoCapture(xy_path)
    assert cap_xy.isOpened(), f"Cannot open XY video: {xy_path}"
    cap_yz = cv2.VideoCapture(yz_path) if yz_path else None
    if cap_yz and not cap_yz.isOpened():
        print(f"Warning: cannot open YZ video {yz_path} — showing XY only")
        cap_yz = None

    cv2.namedWindow("test", cv2.WINDOW_NORMAL)

    last_tip    = None
    paused      = False
    prev_gray   = None
    lk_pt       = None
    lk_n        = 0
    det_mode    = 0    # 0 = center/tip  1 = radius/edge  (toggle with 'm')

    while True:
        if not paused:
            ok_xy, frame_xy = cap_xy.read()
            if not ok_xy:
                # Loop both videos
                cap_xy.set(cv2.CAP_PROP_POS_FRAMES, 0)
                if cap_yz:
                    cap_yz.set(cv2.CAP_PROP_POS_FRAMES, 0)
                prev_gray = None; lk_pt = None; lk_n = 0
                continue
            if cap_yz:
                ok_yz, frame_yz = cap_yz.read()
                if not ok_yz:
                    cap_yz.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    _, frame_yz = cap_yz.read()

        # ── XY bore detection ────────────────────────────────────────────────
        curr_gray = cv2.cvtColor(frame_xy, cv2.COLOR_BGR2GRAY)
        circles   = []
        lk_mode   = False

        if lk_pt is not None and prev_gray is not None and lk_n < LK_REACQUIRE_EVERY:
            new_pt = track_bore_lk(prev_gray, curr_gray, lk_pt)
            if new_pt is not None:
                lk_pt    = new_pt
                tip      = (int(round(float(new_pt[0]))), int(round(float(new_pt[1]))))
                last_tip = tip
                lk_mode  = True
                lk_n    += 1

        bore_circle = None
        if not lk_mode:
            tip, circles, bore_circle = detect_bottom(frame_xy, last_tip)
            last_tip = tip or last_tip
            lk_pt    = np.float32(tip) if tip else None
            lk_n     = 0

        if not paused:
            prev_gray = curr_gray

        H, W = frame_xy.shape[:2]
        CX, CY = W // 2, H // 2
        err = ((CX - tip[0])**2 + (CY - tip[1])**2)**0.5 if tip else float("inf")
        panel_xy = draw_overlay(frame_xy, tip, CX, CY, err, 0, 0, False,
                                circles, lk_mode, bore_circle, det_mode, cva.last_bore_method if tip else None)

        # ── YZ side detection ────────────────────────────────────────────────
        tip_yz = None
        if cap_yz:
            tip_yz, side_lines = detect_side(frame_yz)
            panel_yz = draw_side_overlay(frame_yz, tip_yz, side_lines, det_mode, z_band=Z_DEAD_BAND)
        else:
            panel_yz = None

        e_xy   = (CX - tip[0], CY - tip[1]) if tip else None
        e_side = (frame_yz.shape[1] // 2 - tip_yz[0], frame_yz.shape[0] // 2 - tip_yz[1]) if tip_yz else None
        cv2.imshow("test", _composite(panel_xy, panel_yz, "would do: " + _status(_would_do(e_xy, e_side), e_xy, e_side)))
        key = cv2.waitKey(30) & 0xFF
        if key == ord("q"): break
        if key == 32: paused = not paused
        if key == ord("m"):
            det_mode = 1 - det_mode
            label = "RADIUS / EDGE" if det_mode == 1 else "CENTER / TIP"
            print(f"Mode → {label}")
        if key == ord("r"):
            cap_xy.set(cv2.CAP_PROP_POS_FRAMES, 0)
            if cap_yz: cap_yz.set(cv2.CAP_PROP_POS_FRAMES, 0)
            prev_gray = None; lk_pt = None; lk_n = 0

    cap_xy.release()
    if cap_yz: cap_yz.release()
    cv2.destroyAllWindows()


def _is_xy_video(path):
    """The bottom cam is the zoomed one in every recording so far (cam1_z3.75x, cam0_z2.50x, *_xy_cam)."""
    name = os.path.basename(path).lower()
    return re.search(r"_z\d", name) is not None or "xy" in name


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Center the needle tip with both cameras, or replay videos offline.")
    ap.add_argument("videos", nargs="*", help="offline test (no robot): XY video and optional YZ video")
    ap.add_argument("--arm", type=int, choices=sorted(ARM_IPS), default=1,
                    help="arm to drive: " + ", ".join(f"{n} = {ARM_IPS[n]} ({ARM_ROLES[n]})" for n in ARM_IPS))
    args = ap.parse_args()
    if not args.videos:
        main(args.arm)
    elif len(args.videos) == 1:
        test_video(args.videos[0])
    else:
        # cam0/cam1 numbering has flipped between sessions, so pick XY by its zoom tag (or "xy" in the name)
        xy_path, yz_path = sorted(args.videos[:2], key=lambda p: not _is_xy_video(p))
        print(f"XY (bore):  {os.path.basename(xy_path)}")
        print(f"YZ (side):  {os.path.basename(yz_path)}")
        test_video(xy_path, yz_path)
