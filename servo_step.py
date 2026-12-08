#!/usr/bin/env python3
"""Run the servo one small, checked move at a time: by hand, or by an agent that looks at every move.

Each call does one thing and exits. Every measurement saves an annotated snapshot (NNN_<what>.png) and a line in
log.jsonl in the day's experiment folder, Aligner/<M.D.YY> Experiment/servo_step in Dropbox (runs/<date> here if
Dropbox isn't on this PC); the calibration and the run's start pose are kept there in state.json.

  status              robot state and TCP pose, no motion
  measure             both cameras, no motion
  teach               set the crosshairs from where the needle is now, no motion (t in servo_to_center.py)
  move DX DY DZ       one translation in mm (base frame), pause, measure
  cal                 Jacobian: CAL_DIST along X, Y and Z in turn; pause and measure after every move, back to the
                      start between axes. A move that loses the needle is undone and tried the other way.
                      Also starts the run: later moves must end within TRAVEL_LIMIT of where cal started.
  step [--gain G]     one move toward the crosshairs through the Jacobian (at most MAX_STEP), pause, measure, and
                      compare the image motion with the prediction. A move that loses the needle is undone.
  center [--gain G]   step until centered. Stops instead of continuing when a move doesn't do what the calibration
                      predicted (bore moved under 0.5x / over 2x the prediction or 45 deg off it, or the error grew).
  view                live window only, no robot motion (what --gui opens)

  --gui               with any command: also open the live window. Both cameras with the last crosshairs set with t
                      (crosshairs.json, reloaded when they change), the live detections, the TCP and what the command
                      is doing. It runs in its own process and stays open between commands. s saves the view
                      (labeled) to the experiment folder; q or Esc closes it.
                      While it is open, every command is recorded: an MP4 of the window, from the command's start
                      to REC_TAIL s after its end, rec_HHMMSS_<command>.mp4 next to the snapshots (verify_center.py
                      puts its own in its verify folder). r records by hand (r again stops).

The arm must be in Remote Control with no other program driving it (close servo_to_center.py and disconnect the
arm in the LIVE-Bioslicer GUI first). A run:
    python servo_step.py --arm 3 measure     # both cameras see the needle?
    python servo_step.py --arm 3 teach       # crosshairs, once the needle is in best focus (or t in the GUI)
    python servo_step.py --arm 3 move 0.3 -0.2 0.1    # put it somewhere else to test
    python servo_step.py --arm 3 cal --gui   # opens the live window, which stays up for the next commands
    python servo_step.py --arm 3 center
    python verify_center.py --arm 3          # proof with labeled pictures: taught pose -> offset -> center -> compare
"""
import argparse, contextlib, json, os, subprocess, sys, tempfile, time, threading, traceback
from collections import deque
import cv2, numpy as np
import cv_algorithms as cva
from cv_algorithms import detect_bottom, detect_side, focus_score, draw_overlay, draw_side_overlay
import servo_to_center as stc

HERE     = os.path.dirname(os.path.abspath(__file__))
ALIGNER  = os.path.expanduser("~/RBG Dropbox/Zane Bates/Aligner")       # experiment folders: "12.8.26 Experiment"
_day     = time.localtime()
RUN_DIR  = (os.path.join(ALIGNER, f"{_day.tm_mon}.{_day.tm_mday}.{_day.tm_year % 100} Experiment", "servo_step")
            if os.path.isdir(ALIGNER) else os.path.join(HERE, "runs", time.strftime("%Y-%m-%d")))
STATE    = os.path.join(RUN_DIR, "state.json")
MEAS_FRAMES  = 9         # detections per camera per measurement (median); the Pi streams 15 fps
MOVE_LIMIT   = 0.001     # m — largest move the move command makes
TRAVEL_LIMIT = 0.005     # m — no move may end further than this from the run's start pose
CHECK_MIN_PX = 8         # px — moves are checked against the prediction only above this (bore: Hough jitters
                         # +-1.5px, so a measured motion can be ~3px off; at 8px that keeps it within 0.6-1.4x, 22 deg)
FEATURES = ["bore x", "bore y", "side y", "side x"]   # Jacobian rows (px); the first three are servoed with X, Y, Z
STATUS_FILE = os.path.join(tempfile.gettempdir(), "servo_step_status.json")   # what the command is doing, for view
VIEWER_PID  = os.path.join(tempfile.gettempdir(), "servo_step_viewer.pid")
RUN_FILE    = os.path.join(tempfile.gettempdir(), "servo_step_run.json")       # the command running now, for view
REC_FPS   = 10           # recordings: frames per second of video (played back in real time)
REC_TAIL  = 3.0          # s — keep recording this long after a command ends, so its result is in the video
REC_SCALE = 0.75         # recordings are the live view at this scale (~1130 x 930)


# ── state / log ──────────────────────────────────────────────────────────────
def load_state():
    if os.path.exists(STATE):
        with open(STATE) as f:
            return json.load(f)
    return {}


def save_state(st):
    os.makedirs(RUN_DIR, exist_ok=True)
    with open(STATE, "w") as f:
        json.dump(st, f, indent=2)


def set_status(text):
    """Tell the live view (--gui) what the command is doing."""
    try:
        with open(STATUS_FILE + ".tmp", "w") as f:
            json.dump({"t": time.time(), "text": text}, f)
        os.replace(STATUS_FILE + ".tmp", STATUS_FILE)
    except OSError:
        pass


def log(st, entry):
    os.makedirs(RUN_DIR, exist_ok=True)
    entry = {"time": time.strftime("%H:%M:%S"), **entry}
    with open(os.path.join(RUN_DIR, "log.jsonl"), "a") as f:
        f.write(json.dumps(entry) + "\n")


# ── robot ────────────────────────────────────────────────────────────────────
class Robot:
    def __init__(self, arm):
        import rtde_receive
        self.arm, self.ip = arm, stc.ARM_IPS[arm]
        self.recv = rtde_receive.RTDEReceiveInterface(self.ip)
        self.ctrl = None

    def pose(self, n=25):
        """Mean of n actual-TCP readings over ~0.5 s: single readings of a still arm spread 13-30 um (12.8.26)."""
        P = []
        for _ in range(n):
            P.append(self.recv.getActualTCPPose())
            time.sleep(0.02)
        return [float(v) for v in np.mean(P, axis=0)]

    def move(self, d, st):
        """Translate by d (m, base axes), then wait SETTLE_TIME. Returns the translation actually made (m)."""
        p0 = self.pose()
        return np.subtract(self.move_to(np.add(p0[:3], d), st)[:3], p0[:3])

    def move_to(self, xyz, st):
        """moveL to position xyz (m), orientation unchanged, then wait SETTLE_TIME and return the pose. Refuses
        positions over TRAVEL_LIMIT from the run's start pose. The wait matters for the pose as well as the image:
        read right after moveL returns, the actual TCP was still ~35 um short of a 0.2 mm move (12.8.26)."""
        target = self.pose()
        target[:3] = [float(v) for v in xyz]
        off = np.linalg.norm(np.subtract(target[:3], st["start_pose"][:3]))
        if off > TRAVEL_LIMIT:
            raise SystemExit(f"REFUSED: the move would end {off*1e3:.2f} mm from the run's start pose "
                             f"(limit {TRAVEL_LIMIT*1e3:g} mm)")
        if self.ctrl is None:
            import rtde_control
            self.ctrl = rtde_control.RTDEControlInterface(self.ip)
        d = (np.array(target[:3]) - self.recv.getActualTCPPose()[:3]) * 1e3
        set_status(f"moving ({d[0]:+.3f}, {d[1]:+.3f}, {d[2]:+.3f}) mm")
        if not self.ctrl.moveL(target, stc.STEP_SPEED, stc.STEP_ACCEL):
            raise SystemExit("moveL refused (protective stop or not in remote control?)")
        set_status(f"settling {stc.SETTLE_TIME:g} s, then measuring")
        time.sleep(stc.SETTLE_TIME)
        return self.pose()

    def close(self):
        if self.ctrl is not None:
            self.ctrl.stopScript()
            self.ctrl.disconnect()
        self.recv.disconnect()


# ── cameras / measurement ────────────────────────────────────────────────────
class Cameras:
    """Both Pi streams, each read by its own thread so grab_*() returns the newest frame."""
    def __init__(self):
        self.stop = threading.Event()
        stc.set_zoom()
        self.streams = [self._open(stc.XY_CAM), self._open(stc.YZ_CAM)]
        self.grab_xy, self.grab_yz = (s["grab"] for s in self.streams)
        time.sleep(0.3)

    def _open(self, idx):
        url = f"http://{stc.PI_HOST}:{stc.PI_PORT}/cam{idx}.mjpg"
        cap = cv2.VideoCapture(url)
        if not cap.isOpened():
            raise SystemExit(f"Cannot open {url}")
        lock, buf = threading.Lock(), [None]
        def read():
            while not self.stop.is_set():
                ok, f = cap.read()
                if ok:
                    with lock: buf[0] = f
        th = threading.Thread(target=read, daemon=True)
        th.start()
        t0 = time.time()
        while buf[0] is None:
            if time.time() - t0 > 10:
                raise SystemExit(f"No frames from {url}")
            time.sleep(0.01)
        def grab():
            with lock: return buf[0].copy()
        return {"cap": cap, "thread": th, "grab": grab}

    def close(self):
        """Stop the readers, then release. Releasing while a reader sat in read() hung once."""
        self.stop.set()
        for s in self.streams:
            s["thread"].join(timeout=2)
            if not s["thread"].is_alive():
                s["cap"].release()


def measure(cams, last_bore):
    """Median bore (bottom cam) and needle bottom center (side cam) over MEAS_FRAMES frames. A camera's result is None
    if fewer than half its frames found it (or found it within EDGE_MARGIN of the frame edge)."""
    bores, sides = [], []
    for _ in range(MEAS_FRAMES):
        f, s = cams.grab_xy(), cams.grab_yz()
        b = detect_bottom(f, last_bore)[0]
        if (b is None or cva.last_bore_method == "min") and last_bore is not None:
            b = detect_bottom(f, None)[0]                # not near the last position: search the whole frame
        if b is not None and cva.last_bore_method != "min" and not stc._near_edge(b, f.shape):
            bores.append(b)
        t = detect_side(s)[0]
        if t is not None and cva.last_side_method == "refined" and not stc._near_edge(t, s.shape):
            sides.append(t)
        time.sleep(1 / 15)
    need = MEAS_FRAMES // 2 + 1
    bore = np.median(np.array(bores, float), axis=0) if len(bores) >= need else None
    side = np.median(np.array(sides, float), axis=0) if len(sides) >= need else None
    spread = [float(np.percentile(np.hypot(*(np.array(p, float) - m).T), 90)) if m is not None else None
              for p, m in ((bores, bore), (sides, side))]
    return {"bore": bore, "side": side, "found": [len(bores), len(sides)], "spread": spread,
            "focus": [focus_score(f, bore, stc.FOCUS_HALF[0]), focus_score(s, side, stc.FOCUS_HALF[1])],
            "frames": (f, s)}


def features(m):
    if m["bore"] is None or m["side"] is None:
        return None
    return np.array([m["bore"][0], m["bore"][1], m["side"][1], m["side"][0]])


def targets(m, ch):
    """Crosshairs (bore x, bore y, side y, side x): the ones set with t, else the image centers."""
    f, s = m["frames"]
    if ch:
        return np.array([ch["xy"][0], ch["xy"][1], ch["yz"][1], ch["yz"][0]])
    return np.array([f.shape[1] // 2, f.shape[0] // 2, s.shape[0] // 2, s.shape[1] // 2], float)


def describe(m, ch):
    tg = targets(m, ch)
    xy = (f"bore ({m['bore'][0]:.1f}, {m['bore'][1]:.1f}) err ({tg[0]-m['bore'][0]:+.1f}, {tg[1]-m['bore'][1]:+.1f})px"
          if m["bore"] is not None else "bore NOT FOUND")
    yz = (f"needle bottom ({m['side'][0]:.1f}, {m['side'][1]:.1f}) Z err {tg[2]-m['side'][1]:+.1f}px"
          if m["side"] is not None else "needle bottom NOT FOUND")
    fz = "  focus " + " / ".join(f"{v:.1f}" if v is not None else "--" for v in m["focus"])
    return f"{xy} | {yz} | found {m['found'][0]}/{m['found'][1]} of {MEAS_FRAMES}{fz}"


def snapshot(st, m, ch, what, status):
    """Annotated composite of both cameras -> runs/<date>/NN_<what>.png."""
    f, s = m["frames"]
    tg = targets(m, ch)
    bore = tuple(int(round(v)) for v in m["bore"]) if m["bore"] is not None else None
    err = float(np.hypot(tg[0] - m["bore"][0], tg[1] - m["bore"][1])) if bore else float("inf")
    pxy = draw_overlay(f, bore, int(round(tg[0])), int(round(tg[1])), err, 0.0, 0.0, False, method="median")
    side = tuple(float(v) for v in m["side"]) if m["side"] is not None else None
    pyz = draw_side_overlay(s, side, None, z_band=stc.Z_DEAD_BAND, target=(tg[3], tg[2]) if ch else None)
    for i, (panel, y) in enumerate(((pxy, 154), (pyz, 64))):
        v = m["focus"][i]
        stc._label(panel, f"focus {v:.1f}" if v is not None else "focus --", y, (255, 255, 255))
    st["n"] = st.get("n", 0) + 1
    path = os.path.join(RUN_DIR, f"{st['n']:03d}_{what}.png")
    os.makedirs(RUN_DIR, exist_ok=True)
    cv2.imwrite(path, stc._composite(pxy, pyz, status))
    return path


def record(st, robot, m, ch, what, extra=None):
    """Snapshot + log line + print for one measurement."""
    pose = robot.pose()
    path = snapshot(st, m, ch, what, f"{what}   TCP ({pose[0]*1e3:.3f}, {pose[1]*1e3:.3f}, {pose[2]*1e3:.3f}) mm")
    if m["bore"] is not None:
        st["last_bore"] = [float(v) for v in m["bore"]]
    log(st, {"what": what, "pose": [round(v, 6) for v in pose],
             "bore": None if m["bore"] is None else [round(float(v), 2) for v in m["bore"]],
             "side": None if m["side"] is None else [round(float(v), 2) for v in m["side"]],
             "found": m["found"], "spread": m["spread"], "focus": m["focus"], "snapshot": os.path.basename(path),
             **(extra or {})})
    print(f"  [{what}] {describe(m, ch)}")
    print(f"      TCP ({pose[0]*1e3:.3f}, {pose[1]*1e3:.3f}, {pose[2]*1e3:.3f}) mm   snapshot {path}")
    tg = targets(m, ch)
    set_status(f"{what}: " + (f"XY err ({tg[0]-m['bore'][0]:+.1f}, {tg[1]-m['bore'][1]:+.1f}) px"
                              if m["bore"] is not None else "bore not found") + ", " +
               (f"Z err {tg[2]-m['side'][1]:+.1f} px" if m["side"] is not None else "needle bottom not found"))
    return pose


def settle_and_measure(cams, st):
    """Measure after a move (Robot.move / move_to already waited SETTLE_TIME)."""
    return measure(cams, st.get("last_bore"))


# ── commands ─────────────────────────────────────────────────────────────────
def cmd_status(robot, st):
    r = robot.recv
    print(f"arm {robot.arm} ({stc.ARM_ROLES[robot.arm]}) {robot.ip}: robot mode {r.getRobotMode()} (7 = running), "
          f"safety mode {r.getSafetyMode()} (1 = normal)")
    p = robot.pose()
    print(f"TCP ({p[0]*1e3:.3f}, {p[1]*1e3:.3f}, {p[2]*1e3:.3f}) mm, rot ({p[3]:.4f}, {p[4]:.4f}, {p[5]:.4f})")
    print(f"run start pose: {[round(v * 1e3, 3) for v in st['start_pose'][:3]]} mm; calibrated: {'J' in st}")


def cmd_move(robot, cams, st, ch, d_mm):
    d = np.array(d_mm, float) / 1e3
    if np.abs(d).max() > MOVE_LIMIT:
        raise SystemExit(f"REFUSED: move limited to {MOVE_LIMIT*1e3:g} mm per axis")
    m0 = measure(cams, st.get("last_bore"))
    f0 = features(m0)
    moved = robot.move(d, st)
    m1 = settle_and_measure(cams, st)
    print(f"moved ({moved[0]*1e3:+.3f}, {moved[1]*1e3:+.3f}, {moved[2]*1e3:+.3f}) mm")
    record(st, robot, m1, ch, "move", {"moved_mm": [round(v * 1e3, 4) for v in moved]})
    f1 = features(m1)
    if f0 is not None and f1 is not None:
        obs = f1 - f0
        line = "  image change: " + ", ".join(f"{n} {v:+.1f}" for n, v in zip(FEATURES, obs)) + " px"
        if "J" in st:
            pred = np.array(st["J"]) @ moved
            line += "\n  predicted:    " + ", ".join(f"{n} {v:+.1f}" for n, v in zip(FEATURES, pred)) + " px"
        print(line)


def cmd_cal(robot, cams, st, ch):
    """J (px per m): column j = image change per metre of robot axis j, from a CAL_DIST move and back."""
    dist = stc.CAL_DIST
    m0 = measure(cams, st.get("last_bore"))
    record(st, robot, m0, ch, "cal_start")
    f0 = features(m0)
    if f0 is None:
        raise SystemExit("cal: both cameras must see the needle first")
    st["start_pose"] = robot.pose()                      # the run starts here: TRAVEL_LIMIT is measured from it
    st.pop("J", None)
    start = np.array(st["start_pose"][:3])
    cols = []
    for axis, name in enumerate("XYZ"):
        col = None
        for sign in (1, -1):
            d = np.zeros(3); d[axis] = sign * dist
            here = np.array(robot.pose()[:3])
            moved = np.array(robot.move_to(start + d, st)[:3]) - here
            m1 = settle_and_measure(cams, st)
            record(st, robot, m1, ch, f"cal_{'+-'[sign < 0]}{name}", {"moved_mm": [round(v * 1e3, 4) for v in moved]})
            f1 = features(m1)
            robot.move_to(start, st)                     # back to the start either way
            if f1 is not None:
                col = (f1 - f0) / moved[axis]
                print(f"  {'+-'[sign < 0]}{name} {abs(moved[axis])*1e3:.3f} mm -> " +
                      ", ".join(f"{n} {v:+.1f}" for n, v in zip(FEATURES, f1 - f0)) + " px")
                break
            print(f"  {'+-'[sign < 0]}{name}: lost the needle - moved back" + (", trying the other way" if sign > 0 else ""))
        if col is None:
            raise SystemExit(f"cal: lost the needle on both +{name} and -{name}")
        cols.append(col)
        mb = settle_and_measure(cams, st)
        record(st, robot, mb, ch, f"cal_back_{name}")
        fb = features(mb)
        if fb is None:
            raise SystemExit(f"cal: needle not found after returning from the {name} moves")
        ret = np.abs(fb - f0)[:3].max()
        if ret > 4:
            print(f"  warning: came back {ret:.1f}px from where it started")
        f0 = fb
    J = np.column_stack(cols)                            # 4 x 3, px per m
    J3 = J[:3]
    print("\nJacobian (px per mm), rows " + ", ".join(FEATURES) + "; columns robot X, Y, Z:")
    for n, row in zip(FEATURES, J):
        print(f"  {n:7s} " + "  ".join(f"{v / 1e3:+8.2f}" for v in row))
    cond = np.linalg.cond(J3)
    print(f"  condition number of the servoed 3x3: {cond:.1f}")
    if cond > 100:
        raise SystemExit("cal: poorly conditioned - not saved")
    st["J"] = J.tolist()
    st["cal_time"] = time.strftime("%H:%M:%S")
    print("saved to", STATE)


def cmd_step(robot, cams, st, ch, gain):
    """One checked servo move. Returns "centered", "ok" or a reason the move didn't do what was predicted."""
    if "J" not in st:
        raise SystemExit("step: run cal first")
    J = np.array(st["J"])
    m0 = measure(cams, st.get("last_bore"))
    f0 = features(m0)
    if f0 is None:
        record(st, robot, m0, ch, "step_lost")
        raise SystemExit("step: a camera doesn't see the needle - not moving")
    e = (targets(m0, ch) - f0)[:3]
    if np.hypot(e[0], e[1]) < stc.DEAD_BAND and abs(e[2]) < stc.Z_DEAD_BAND:
        pose = record(st, robot, m0, ch, "centered")
        print(f"CENTERED: XY err {np.hypot(e[0], e[1]):.1f}px, Z err {e[2]:+.1f}px")
        if ch and ch.get("arm") == robot.arm:
            dp = (np.array(pose[:3]) - ch["tcp"][:3]) * 1e3
            print(f"  TCP vs the pose when the crosshairs were set: ({dp[0]:+.3f}, {dp[1]:+.3f}, {dp[2]:+.3f}) mm")
        return "centered"
    d = gain * np.linalg.solve(J[:3], e)
    n = np.linalg.norm(d)
    if n > stc.MAX_STEP:
        d *= stc.MAX_STEP / n
    pred = J @ d
    fp = f0 + pred
    f, s = m0["frames"]
    for (x, y), shape, cam in (((fp[0], fp[1]), f.shape, "bottom"), ((fp[3], fp[2]), s.shape, "side")):
        if stc._near_edge((x, y), shape):
            raise SystemExit(f"step: predicted {cam}-cam position ({x:.0f}, {y:.0f}) is near the frame edge - not moving")
    print(f"error ({e[0]:+.1f}, {e[1]:+.1f}, {e[2]:+.1f})px -> move ({d[0]*1e3:+.4f}, {d[1]*1e3:+.4f}, {d[2]*1e3:+.4f}) mm")
    set_status(f"step: error ({e[0]:+.1f}, {e[1]:+.1f}, {e[2]:+.1f}) px -> moving ({d[0]*1e3:+.3f}, {d[1]*1e3:+.3f}, "
               f"{d[2]*1e3:+.3f}) mm")
    before = robot.pose()[:3]
    moved = robot.move(d, st)
    m1 = settle_and_measure(cams, st)
    f1 = features(m1)
    if f1 is None:
        record(st, robot, m1, ch, "step_lost")
        robot.move_to(before, st)
        m2 = settle_and_measure(cams, st)
        record(st, robot, m2, ch, "step_undone")
        raise SystemExit("step: lost the needle after the move - moved back")
    obs, pred = f1 - f0, J @ moved
    e1 = (targets(m1, ch) - f1)[:3]
    record(st, robot, m1, ch, "step", {"moved_mm": [round(v * 1e3, 4) for v in moved],
                                       "pred_px": [round(float(v), 2) for v in pred],
                                       "obs_px": [round(float(v), 2) for v in obs]})
    print("  predicted: " + ", ".join(f"{n} {v:+.1f}" for n, v in zip(FEATURES, pred)) + " px")
    print("  observed:  " + ", ".join(f"{n} {v:+.1f}" for n, v in zip(FEATURES, obs)) + " px")
    problem = "ok"
    pb, ob = np.hypot(*pred[:2]), np.hypot(*obs[:2])
    if pb > CHECK_MIN_PX:                                # smaller moves: only "the error grew" below applies
        ang = np.degrees(np.arccos(np.clip(pred[:2] @ obs[:2] / max(pb * ob, 1e-9), -1, 1)))
        print(f"  bore moved {ob:.1f}px of {pb:.1f}px predicted ({ob / pb:.2f}x), {ang:.0f} deg off the predicted direction")
        if not 0.5 <= ob / pb <= 2 or ang > 45:
            problem = f"bore moved {ob / pb:.2f}x the predicted distance, {ang:.0f} deg off"
    elif pb > 0:
        print(f"  bore moved {ob:.1f}px of {pb:.1f}px predicted (under {CHECK_MIN_PX}px: within the detection noise, "
              "not checked)")
    if abs(pred[2]) > 3 and not 0.5 <= obs[2] / pred[2] <= 2:
        problem = f"needle bottom moved {obs[2]:+.1f}px, predicted {pred[2]:+.1f}px"
    exy0, exy1 = np.hypot(e[0], e[1]), np.hypot(e1[0], e1[1])
    print(f"  error now ({e1[0]:+.1f}, {e1[1]:+.1f}, {e1[2]:+.1f})px: XY {exy0:.1f} -> {exy1:.1f}px, "
          f"Z {abs(e[2]):.1f} -> {abs(e1[2]):.1f}px")
    if exy1 > exy0 + 3 or abs(e1[2]) > abs(e[2]) + 2:
        problem = "the error grew"
    if problem != "ok":
        print(f"  WARNING: {problem}")
        set_status(f"WARNING: {problem}")
    return problem


def cmd_center(robot, cams, st, ch, gain):
    """Checked steps until centered; stops at the first move that didn't do what the calibration predicted."""
    for i in range(stc.MAX_STEPS):
        print(f"\n── step {i + 1} ──")
        r = cmd_step(robot, cams, st, ch, gain)
        if r == "centered":
            return
        if r != "ok":
            raise SystemExit(f"center: stopped after step {i + 1}: {r}. Look at the last snapshots in {RUN_DIR}; "
                             f"if the rig moved, run cal again")
    raise SystemExit(f"center: not centered after {stc.MAX_STEPS} steps")


def cmd_teach(robot, cams, st):
    ch, msg = stc.set_crosshairs(cams.grab_xy, cams.grab_yz, st.get("last_bore"), robot.pose(), robot.arm)
    print(msg)
    if ch is None:
        raise SystemExit(1)
    record(st, robot, measure(cams, st.get("last_bore")), ch, "teach")


# ── drawing: the live view and verify_center.py's figures ────────────────────
GREEN, RED, WHITE, YELLOW = (0, 255, 0), (0, 0, 255), (255, 255, 255), (0, 220, 255)
CAMS      = ("XY camera (bottom, bore)", "side camera (needle bottom)")
SHOW_HALF = (110, 70)    # px — half size of the zoomed views


def to_um(cam, d, J):
    """Image shift (dx, dy) px -> robot (a, b) um through the calibration: bottom cam -> (X, Y); side cam -> (Y, Z)."""
    if cam == 0:
        return np.linalg.solve(J[:2, :2], d) * 1e6
    return np.array([d[0] / J[3, 1], d[1] / J[2, 2]]) * 1e6


def _text(img, s, org, color=WHITE, scale=0.7):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 5, cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2, cv2.LINE_AA)


def _cross(img, p, color, scale=1.0, off=(0, 0), length=None):
    """Thin crosshair through frame point p on an image showing the frame scaled by scale from offset off."""
    h, w = img.shape[:2]
    X, Y = int(round((p[0] - off[0]) * scale * 16)), int(round((p[1] - off[1]) * scale * 16))
    L = None if length is None else int(length * 16)
    cv2.line(img, (0 if L is None else X - L, Y), (w * 16 if L is None else X + L, Y), color, 1, cv2.LINE_AA, 4)
    cv2.line(img, (X, 0 if L is None else Y - L), (X, h * 16 if L is None else Y + L), color, 1, cv2.LINE_AA, 4)


def _dot(img, p, color, scale=1.0, off=(0, 0), r=5):
    cv2.circle(img, (int(round((p[0] - off[0]) * scale * 16)), int(round((p[1] - off[1]) * scale * 16))),
               r * 16, color, 2, cv2.LINE_AA, 4)


def _zoom(img, c, half, size):
    """Crop of +-half px around c scaled to size x size, and (scale, offset) to draw frame points on it."""
    x1, y1 = int(round(c[0])) - half, int(round(c[1])) - half
    pad = cv2.copyMakeBorder(img, half, half, half, half, cv2.BORDER_CONSTANT)
    crop = pad[y1 + half:y1 + 3 * half, x1 + half:x1 + 3 * half]
    return cv2.resize(crop, (size, size), interpolation=cv2.INTER_CUBIC), size / (2 * half), (x1, y1)


def render_view(frames, bore, side, ch, J, header, det_label="detected"):
    """Both cameras, each as the whole frame and a zoom on its crosshair: green = crosshair (crosshairs.json, else
    the image center), red = detection and its offset from the crosshair (in um too if J is given).
    header = text lines on top, the first one in yellow."""
    rows = []
    for cam in (0, 1):
        img = frames[cam]
        h, w = img.shape[:2]
        if ch:
            tgt = ch["xy"] if cam == 0 else ch["yz"]
            tgt_s = f"green = crosshair from crosshairs.json ({tgt[0]:.1f}, {tgt[1]:.1f})"
        else:
            tgt = (w // 2, h // 2)
            tgt_s = "green = image center (no crosshairs set yet)"
        det = bore if cam == 0 else side
        full = cv2.resize(img, (960, 540), interpolation=cv2.INTER_AREA)
        _cross(full, tgt, GREEN, 960 / w)
        z, s, off = _zoom(img, tgt, SHOW_HALF[cam], 540)
        _cross(z, tgt, GREEN, s, off)
        if det is not None:
            _dot(full, det, RED, 960 / w, r=8)
            _dot(z, det, RED, s, off, r=6)
            _cross(z, det, RED, s, off, length=14)
            e = np.subtract(det, tgt)
            det_s = f"red = {det_label} ({det[0]:.1f}, {det[1]:.1f}): off the crosshair by ({e[0]:+.1f}, {e[1]:+.1f}) px"
            if J is not None:
                um, axes = to_um(cam, e, J), (("X", "Y") if cam == 0 else ("Y", "Z"))
                det_s += f" = {axes[0]} {um[0]:+.0f} um, {axes[1]} {um[1]:+.0f} um"
        else:
            det_s = "red = NOT DETECTED"
        _text(full, CAMS[cam], (12, 32), YELLOW, 0.8)
        _text(full, tgt_s, (12, 64))
        _text(full, det_s, (12, 94), WHITE, 0.55)
        _text(z, f"zoom {s:.1f}x on the crosshair", (12, 30), YELLOW)
        rows.append(np.hstack([full, z]))
    head = np.zeros((24 + 34 * len(header), rows[0].shape[1], 3), np.uint8)
    for i, line in enumerate(header):
        _text(head, line, (14, 38 + 34 * i), YELLOW if i == 0 else WHITE, 1.0 if i == 0 else 0.6)
    return np.vstack([head] + rows)


# ── live view (view, --gui) ──────────────────────────────────────────────────
def _last_status():
    try:
        with open(STATUS_FILE) as f:
            return json.load(f)["text"]
    except (OSError, ValueError, KeyError):
        return ""


def _viewer_running():
    try:
        with open(VIEWER_PID) as f:
            pid = int(f.read())
        with open(f"/proc/{pid}/cmdline", "rb") as f:
            cmd = f.read()
        return b"servo_step" in cmd and b"view" in cmd
    except (OSError, ValueError):
        return False


def start_viewer(arm):
    """Open the live view in its own process: Qt windows need their process's main thread, and the arm's moves block
    this one. It stays open after the command ends. Does nothing if one is already open."""
    if _viewer_running():
        return
    log_path = os.path.join(tempfile.gettempdir(), "servo_step_viewer.log")
    try:
        os.remove(VIEWER_PID)
    except OSError:
        pass
    proc = subprocess.Popen([sys.executable, os.path.abspath(__file__), "--arm", str(arm), "view"],
                            stdout=open(log_path, "w"), stderr=subprocess.STDOUT, start_new_session=True, cwd=HERE)
    print(f"Live view opening in its own window (s saves the view, r records, q closes it; its output: {log_path})")
    t0 = time.time()
    while time.time() - t0 < 15 and proc.poll() is None and not _viewer_running():   # so the recording has the start
        time.sleep(0.2)


@contextlib.contextmanager
def run_marker(name, out_dir=None):
    """Tell the live view that a command is running, so it records it (into out_dir, else the experiment folder)."""
    try:
        with open(RUN_FILE + ".tmp", "w") as f:
            json.dump({"cmd": name, "pid": os.getpid(), "start": time.time(), "dir": out_dir or RUN_DIR}, f)
        os.replace(RUN_FILE + ".tmp", RUN_FILE)
    except OSError:
        pass
    try:
        yield
    finally:
        try:
            os.remove(RUN_FILE)
        except OSError:
            pass


def _active_run():
    """The command running now (see run_marker), or None. A command killed outright leaves its file behind: its
    pid is checked."""
    try:
        with open(RUN_FILE) as f:
            run = json.load(f)
        os.kill(run["pid"], 0)
        return run
    except (OSError, ValueError, KeyError, TypeError):
        return None


class _Recorder:
    """The live view as an H.264 MP4 at REC_FPS, in real time: frames are repeated when the view runs slower than
    REC_FPS and dropped when it runs faster, so a minute of video is a minute of the run."""

    def __init__(self, path, manual=False, run=None):
        self.path, self.manual, self.run = path, manual, run
        self.t0, self.n, self.vw, self.end_at = time.time(), 0, None, None

    def write(self, img):
        img = cv2.resize(img, None, fx=REC_SCALE, fy=REC_SCALE, interpolation=cv2.INTER_AREA)
        img = img[:img.shape[0] // 2 * 2, :img.shape[1] // 2 * 2]       # H.264 wants even sizes
        if self.vw is None:
            os.makedirs(os.path.dirname(self.path), exist_ok=True)
            size = (img.shape[1], img.shape[0])
            for cc in ("avc1", "mp4v"):                                  # mp4v if this OpenCV has no H.264
                self.vw = cv2.VideoWriter(self.path, cv2.VideoWriter_fourcc(*cc), REC_FPS, size)
                if self.vw.isOpened():
                    break
        while self.n < int((time.time() - self.t0) * REC_FPS) + 1:
            self.vw.write(img)
            self.n += 1

    def elapsed(self):
        return time.time() - self.t0

    def close(self):
        if self.vw is not None:
            self.vw.release()
        return self.n / REC_FPS


def cmd_view(arm):
    """Live window: both cameras with the crosshairs (crosshairs.json, reloaded when t sets new ones), the live
    detections, the TCP and what the running servo_step command is doing. No robot motion. q / Esc closes it.
    Records every command that runs while it is open (rec_HHMMSS_<command>.mp4 in that command's folder, until
    REC_TAIL s after it ends); r starts / stops a recording by hand."""
    cams, recv, win = Cameras(), None, "servo_step live view"
    try:
        import rtde_receive
        recv = rtde_receive.RTDEReceiveInterface(stc.ARM_IPS[arm])
    except Exception as e:
        print(f"No TCP readout from arm {arm}: {e}")
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, 1200, 980)
    ch, ch_mtime, J, t_state, last_bore, poses = None, -1, None, 0.0, None, deque(maxlen=20)
    saved, rec, note = (0.0, ""), None, (0.0, "")
    try:
        while True:
            mt = os.path.getmtime(stc.CROSSHAIRS_FILE) if os.path.exists(stc.CROSSHAIRS_FILE) else None
            if mt != ch_mtime:                               # t set new crosshairs
                ch, ch_mtime = stc.load_crosshairs(), mt
            if time.time() - t_state > 2:                    # cal may have run meanwhile
                st, t_state = load_state(), time.time()
                J = np.array(st["J"]) if "J" in st and st.get("arm") == arm else None
            f, s = cams.grab_xy(), cams.grab_yz()
            b = detect_bottom(f, last_bore)[0]
            if (b is None or cva.last_bore_method == "min") and last_bore is not None:
                b = detect_bottom(f, None)[0]
            if b is not None and cva.last_bore_method == "min":
                b = None
            last_bore = b if b is not None else last_bore
            n = detect_side(s)[0]
            if cva.last_side_method != "refined":            # the endpoint fallback is a wall corner, not center
                n = None
            head = [f"LIVE arm {arm}   " + (f"crosshairs set {ch['set']} with t" if ch else
                                            "no crosshairs set - showing the image centers") + "   (s saves, r records, q closes)"]
            try:
                with open(STATUS_FILE) as fh:
                    stat = json.load(fh)
                head.append(f"servo_step ({time.time() - stat['t']:.0f} s ago): {stat['text']}"[:150])
            except (OSError, ValueError, KeyError):
                head.append("servo_step: no command run yet")
            if recv is not None:
                poses.append(recv.getActualTCPPose())
                p = np.mean(poses, axis=0)
                line = f"TCP ({p[0]*1e3:.3f}, {p[1]*1e3:.3f}, {p[2]*1e3:.3f}) mm"
                if ch and ch.get("arm") == arm:
                    dp = (p[:3] - ch["tcp"][:3]) * 1e6
                    line += f"   minus the TCP when t was pressed: ({dp[0]:+.0f}, {dp[1]:+.0f}, {dp[2]:+.0f}) um"
                head.append(line)
            else:
                head.append(f"no TCP readout from arm {arm}")

            # recording: start with a command, stop REC_TAIL s after it ends (or when the next one starts)
            run, now = _active_run(), time.time()
            if rec is not None and not rec.manual:
                if run is not None and rec.run != (run["pid"], run["start"]):
                    rec.end_at = now                                 # the next command already started
                elif run is None and rec.end_at is None:
                    rec.end_at = now + REC_TAIL
                if rec.end_at is not None and now >= rec.end_at:
                    note = (now, f"recorded {rec.path} ({rec.close():.0f} s)")
                    print(note[1], flush=True)
                    rec = None
            if rec is None and run is not None:
                rec = _Recorder(os.path.join(run["dir"], time.strftime("rec_%H%M%S_") + run["cmd"] + ".mp4"),
                                run=(run["pid"], run["start"]))
                print("recording", rec.path, flush=True)
            if rec is not None:
                head.append(f"     REC {rec.elapsed():4.0f} s  -> {rec.path}"[:150])
            elif now - saved[0] < 4:
                head.append(f"saved {saved[1]}")
            elif now - note[0] < 8:
                head.append(note[1][:150])
            else:
                head.append("not recording: commands run while this window is open are recorded (r records by hand)")
            img = render_view((f, s), b, n, ch, J, head, det_label="live detection")
            if rec is not None:
                cv2.circle(img, (26, 38 + 34 * 3 - 6), 9, (0, 0, 255), -1, cv2.LINE_AA)   # before "REC"
                rec.write(img)
            cv2.imshow(win, img)
            if not os.path.exists(VIEWER_PID):               # the window is up: start_viewer can stop waiting
                with open(VIEWER_PID, "w") as fh:
                    fh.write(str(os.getpid()))
            k = cv2.waitKey(30) & 0xFF
            if k == ord("r"):                                # record by hand, until r again
                if rec is not None:
                    note = (time.time(), f"recorded {rec.path} ({rec.close():.0f} s)")
                    print(note[1], flush=True)
                    rec = None
                else:
                    rec = _Recorder(os.path.join(RUN_DIR, time.strftime("rec_%H%M%S_manual.mp4")), manual=True)
                    print("recording", rec.path, flush=True)
            if k == ord("s"):                                # this view, labeled, into the day's experiment folder
                os.makedirs(RUN_DIR, exist_ok=True)
                saved = (time.time(), os.path.join(RUN_DIR, time.strftime("view_%H%M%S.png")))
                cv2.imwrite(saved[1], img)
                print("saved", saved[1], flush=True)
            if k in (ord("q"), 27) or cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        if rec is not None:
            print(f"recorded {rec.path} ({rec.close():.0f} s)", flush=True)
        cams.close()
        if recv is not None:
            recv.disconnect()
        try:
            os.remove(VIEWER_PID)
        except OSError:
            pass
        cv2.destroyAllWindows()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", type=int, choices=sorted(stc.ARM_IPS), required=True)
    ap.add_argument("cmd", choices=["status", "measure", "teach", "move", "cal", "step", "center", "view"])
    ap.add_argument("d", nargs="*", type=float, help="move: DX DY DZ in mm")
    ap.add_argument("--gain", type=float, default=stc.STEP_GAIN)
    ap.add_argument("--gui", action="store_true", help="also open the live window (stays open; q closes it)")
    a = ap.parse_args()
    if a.cmd == "view":
        return cmd_view(a.arm)
    if a.gui:
        start_viewer(a.arm)
    set_status(f"{a.cmd}: starting")

    st = load_state()
    robot = Robot(a.arm)
    if st.get("arm") != a.arm:
        st = {"arm": a.arm, "start_pose": robot.pose()}   # new run: travel is limited around this pose
    ch = stc.load_crosshairs()
    cams = None
    marker = contextlib.nullcontext() if a.cmd == "status" else run_marker(a.cmd)
    with marker:                                 # the live view records while this is in place
        try:
            if a.cmd == "status":
                cmd_status(robot, st)
                return
            cams = Cameras()
            if a.cmd == "measure":
                record(st, robot, measure(cams, st.get("last_bore")), ch, "measure")
            elif a.cmd == "teach":
                cmd_teach(robot, cams, st)
            elif a.cmd == "move":
                if len(a.d) != 3:
                    raise SystemExit("move needs DX DY DZ (mm)")
                cmd_move(robot, cams, st, ch, a.d)
            elif a.cmd == "cal":
                cmd_cal(robot, cams, st, ch)
            elif a.cmd == "step":
                cmd_step(robot, cams, st, ch, a.gain)
            elif a.cmd == "center":
                cmd_center(robot, cams, st, ch, a.gain)
        except SystemExit as e:
            set_status(f"{a.cmd} stopped: {e.code}" if isinstance(e.code, str) else f"{a.cmd} stopped")
            raise
        else:
            set_status(f"{a.cmd} finished - {_last_status()}")
        finally:
            save_state(st)
            robot.close()
            if cams:
                cams.close()


if __name__ == "__main__":
    code = 0
    try:
        main()
    except SystemExit as e:
        if isinstance(e.code, str):
            print(e.code, file=sys.stderr)
        code = e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
    except BaseException:
        traceback.print_exc()
        code = 1
    sys.stdout.flush(); sys.stderr.flush()
    # Everything is closed above. Skip interpreter teardown: destroying ur_rtde's / OpenCV's C++ objects there
    # aborted the process ("terminate called without an active exception") after every command.
    os._exit(code)
