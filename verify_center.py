#!/usr/bin/env python3
"""Prove that the servo puts the needle back on the crosshairs set with t, with pictures that don't depend on the
servo's own bore / needle detectors.

Stages (both cameras; raw frames are the mean of FRAMES stream frames):
  1 now      where the arm is now (e.g. the last center run's result), no motion
  2 taught   the arm moved to the TCP pose saved with the crosshairs in crosshairs.json: the view t was set from
  3 offset   moved off by --offset mm
  4 servoed  servo_step's center from there
Every stage is compared with 'taught' by image registration: phase correlation of the edges in a window around each
crosshair. Shown as red/cyan overlays: red = taught, cyan = the other stage; where they line up the needle is gray.
'offset' checks the registration itself: the shift it finds must match the calibration's prediction.
Output: Aligner/<date> Experiment/verify_<HHMM>/ in Dropbox (labeled figures, raw frames, summary.txt).
--gui opens servo_step's live window as well; while it is open the run is recorded into the same folder
(rec_HHMMSS_verify.mp4).

    python verify_center.py --arm 3 --gui
"""
import argparse, json, os, shutil, sys, time, traceback
import cv2, numpy as np
import servo_step as ss
import servo_to_center as stc

FRAMES    = 9            # stream frames averaged per raw image
REG_HALF  = (200, 120)   # px — registration window half size: bottom cam (bore ring ~120px across), side cam
from servo_step import CAMS, SHOW_HALF, GREEN, WHITE, YELLOW, to_um, _text, _cross, _zoom, render_view


def capture(cams):
    xs, ys = [], []
    for _ in range(FRAMES):
        xs.append(cams.grab_xy().astype(np.float32))
        ys.append(cams.grab_yz().astype(np.float32))
        time.sleep(1 / 15)
    return np.mean(xs, 0).round().astype(np.uint8), np.mean(ys, 0).round().astype(np.uint8)


def _edges(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    return cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))


def register(ref, img, center, half):
    """Shift (dx, dy) px of img's content relative to ref's in a window around center (+ = right / down), and the
    phase-correlation peak (0-1, higher = more confident). Edges, so the smooth static background (vignetting, the
    backdrop) counts for little next to the needle."""
    H, W = ref.shape[:2]
    x, y = int(round(center[0])), int(round(center[1]))
    x1, y1, x2, y2 = max(0, x - half), max(0, y - half), min(W, x + half), min(H, y + half)
    a, b = _edges(ref)[y1:y2, x1:x2], _edges(img)[y1:y2, x1:x2]
    (dx, dy), peak = cv2.phaseCorrelate(a, b, cv2.createHanningWindow((x2 - x1, y2 - y1), cv2.CV_32F))
    return float(dx), float(dy), float(peak)


def stage_figure(path, title, sub, st, ch, J):
    """One stage: per camera the whole frame and a zoom on the crosshair (servo_step.render_view)."""
    cv2.imwrite(path, render_view(st["frames"], st["m"]["bore"], st["m"]["side"], ch, J, [title, sub]))


def compare_figure(path, title, sub, ref, other, name, ch, regs, J, pred=None):
    """Per camera: taught | other | red/cyan overlay of the two, zoomed on the crosshair, with the registration."""
    rows = []
    for cam in (0, 1):
        tgt = ch["xy"] if cam == 0 else ch["yz"]
        a, s, off = _zoom(ref["frames"][cam], tgt, SHOW_HALF[cam] + 30, 420)
        b, _, _ = _zoom(other["frames"][cam], tgt, SHOW_HALF[cam] + 30, 420)
        ga, gb = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)
        over = cv2.merge([gb, gb, ga])                           # B, G = other (cyan); R = taught (red)
        for im in (a, b, over):
            _cross(im, tgt, GREEN, s, off)
        dx, dy, peak = regs[cam]
        um = to_um(cam, (dx, dy), J)
        axes = ("X", "Y") if cam == 0 else ("Y", "Z")
        _text(a, "TAUGHT (pose at t)", (10, 30), YELLOW)
        _text(b, name.upper(), (10, 30), YELLOW)
        _text(over, "red = taught, cyan = " + name, (10, 30), YELLOW, 0.6)
        _text(over, "gray where they coincide", (10, 56), WHITE, 0.55)
        row = np.hstack([a, np.full((420, 6, 3), 255, np.uint8), b, np.full((420, 6, 3), 255, np.uint8), over])
        band = np.zeros((70, row.shape[1], 3), np.uint8)
        _text(band, f"{CAMS[cam]}: needle moved ({dx:+.2f}, {dy:+.2f}) px = robot {axes[0]} {um[0]:+.1f} um, "
                    f"{axes[1]} {um[1]:+.1f} um  (registration, peak {peak:.2f})", (10, 28), WHITE, 0.6)
        if pred is not None:
            p = (pred[0], pred[1]) if cam == 0 else (pred[3], pred[2])
            _text(band, f"calibration predicts ({p[0]:+.1f}, {p[1]:+.1f}) px for this offset", (10, 58), YELLOW, 0.6)
        rows.append(np.vstack([band, row]))
    head = np.zeros((90, rows[0].shape[1], 3), np.uint8)
    _text(head, title, (14, 38), YELLOW, 0.95)
    _text(head, sub, (14, 74), WHITE, 0.6)
    cv2.imwrite(path, np.vstack([head] + rows))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", type=int, choices=sorted(stc.ARM_IPS), required=True)
    ap.add_argument("--offset", type=float, nargs=3, default=[0.3, -0.2, 0.1], metavar=("DX", "DY", "DZ"),
                    help="mm, the test offset (default 0.3 -0.2 0.1)")
    ap.add_argument("--gain", type=float, default=stc.STEP_GAIN)
    ap.add_argument("--gui", action="store_true", help="also open the live window, which records the run")
    a = ap.parse_args()

    ch = stc.load_crosshairs()
    if not ch:
        raise SystemExit("No crosshairs.json: set them with t in servo_to_center.py first")
    if ch["arm"] != a.arm:
        raise SystemExit(f"The crosshairs were set on arm {ch['arm']}, not {a.arm}")
    st = ss.load_state()
    if "J" not in st or st.get("arm") != a.arm:
        raise SystemExit("Run python servo_step.py --arm N cal first")
    J = np.array(st["J"])
    out = os.path.join(os.path.dirname(ss.RUN_DIR), "verify_" + time.strftime("%H%M"))
    os.makedirs(out, exist_ok=True)
    shutil.copy(stc.CROSSHAIRS_FILE, os.path.join(out, "crosshairs.json"))
    print("Output:", out)
    print(f"Crosshairs (set {ch['set']} with t): bore ({ch['xy'][0]:.1f}, {ch['xy'][1]:.1f}), "
          f"needle bottom ({ch['yz'][0]:.1f}, {ch['yz'][1]:.1f}); TCP then "
          f"({ch['tcp'][0]*1e3:.3f}, {ch['tcp'][1]*1e3:.3f}, {ch['tcp'][2]*1e3:.3f}) mm")

    if a.gui:
        ss.start_viewer(a.arm)
    ss.set_status("verify: starting")
    robot, cams, stages = ss.Robot(a.arm), None, {}
    with ss.run_marker("verify", out):                    # the live view records the run into out
        try:
            cams = ss.Cameras()

            def stage(key, label):
                m = ss.measure(cams, st.get("last_bore"))
                if m["bore"] is not None:
                    st["last_bore"] = [float(v) for v in m["bore"]]
                stages[key] = {"m": m, "frames": capture(cams), "pose": robot.pose(), "label": label}
                for cam, f in enumerate(stages[key]["frames"]):
                    cv2.imwrite(os.path.join(out, f"raw_{key}_{('xy', 'side')[cam]}.png"), f)
                p = stages[key]["pose"]
                print(f"[{key}] {ss.describe(m, ch)}\n      TCP ({p[0]*1e3:.3f}, {p[1]*1e3:.3f}, {p[2]*1e3:.3f}) mm")
                ss.set_status(f"verify stage '{key}' ({label}): {ss.describe(m, ch)}")

            stage("now", "where the arm was (last center run), no motion")
            print("Moving to the TCP pose saved with the crosshairs...")
            robot.move_to(ch["tcp"][:3], st)
            stage("taught", "arm at the TCP pose saved when t set the crosshairs")
            off = np.array(a.offset) / 1e3
            print(f"Offsetting by ({a.offset[0]:+g}, {a.offset[1]:+g}, {a.offset[2]:+g}) mm...")
            robot.move(off, st)
            stage("offset", f"moved ({a.offset[0]:+g}, {a.offset[1]:+g}, {a.offset[2]:+g}) mm off the taught pose")
            print("Servoing back (servo_step center)...")
            ss.cmd_center(robot, cams, st, ch, a.gain)
            stage("servoed", "after servo_step center from the offset")
        except SystemExit as e:
            ss.set_status(f"verify stopped: {e.code}" if isinstance(e.code, str) else "verify stopped")
            raise
        finally:
            ss.save_state(st)
            robot.close()
            if cams:
                cams.close()

    # ── analysis ──
    taught = stages["taught"]
    regs = {k: [register(taught["frames"][c], stages[k]["frames"][c], ch["xy"] if c == 0 else ch["yz"],
                         REG_HALF[c]) for c in (0, 1)] for k in ("now", "offset", "servoed")}
    pred = J @ (np.array(stages["offset"]["pose"][:3]) - taught["pose"][:3])     # px: bore x, bore y, side y, side x
    lines = [f"Verification {time.strftime('%Y-%m-%d %H:%M')}, arm {a.arm}",
             f"Crosshairs from crosshairs.json, set {ch['set']} with t: bore ({ch['xy'][0]:.1f}, {ch['xy'][1]:.1f}), "
             f"needle bottom ({ch['yz'][0]:.1f}, {ch['yz'][1]:.1f}) px", ""]
    for k in ("now", "taught", "offset", "servoed"):
        s, m = stages[k], stages[k]["m"]
        dp = (np.array(s["pose"][:3]) - ch["tcp"][:3]) * 1e6
        lines.append(f"{k:8s} {s['label']}")
        lines.append(f"         TCP - TCP at t: ({dp[0]:+.0f}, {dp[1]:+.0f}, {dp[2]:+.0f}) um")
        for cam, det, tgt in ((0, m["bore"], ch["xy"]), (1, m["side"], ch["yz"])):
            if det is None:
                lines.append(f"         {CAMS[cam]}: not detected")
                continue
            e = np.subtract(det, tgt)
            lines.append(f"         {CAMS[cam]}: detection - crosshair ({e[0]:+.1f}, {e[1]:+.1f}) px")
        if k in regs:
            for cam in (0, 1):
                dx, dy, pk = regs[k][cam]
                um = to_um(cam, (dx, dy), J)
                lines.append(f"         {CAMS[cam]}: registration vs taught ({dx:+.2f}, {dy:+.2f}) px = "
                             f"({um[0]:+.1f}, {um[1]:+.1f}) um, peak {pk:.2f}")
        lines.append("")
    lines.append(f"Check of the registration: for the offset the calibration predicts bore ({pred[0]:+.1f}, {pred[1]:+.1f})"
                 f" px, needle bottom ({pred[3]:+.1f}, {pred[2]:+.1f}) px")
    summary = "\n".join(lines)
    with open(os.path.join(out, "summary.txt"), "w") as f:
        f.write(summary + "\n")
    print("\n" + summary)

    when = f"crosshairs set {ch['set']} with t (crosshairs.json)"
    stage_figure(os.path.join(out, "1_taught_pose.png"), "1. Arm at the pose where the crosshairs were set",
                 f"{stages['taught']['label']}; {when}", stages["taught"], ch, J)
    stage_figure(os.path.join(out, "2_offset.png"), "2. Moved off the crosshairs on purpose",
                 stages["offset"]["label"], stages["offset"], ch, J)
    stage_figure(os.path.join(out, "3_after_servo.png"), "3. After the servo brought it back",
                 stages["servoed"]["label"], stages["servoed"], ch, J)
    stage_figure(os.path.join(out, "4_previous_run_result.png"), "4. Where the previous center run had left it",
                 stages["now"]["label"], stages["now"], ch, J)
    compare_figure(os.path.join(out, "5_overlay_taught_vs_offset.png"),
                   "5. Taught vs offset: what misalignment looks like",
                   "colored fringes = the needle is somewhere else; also a check of the registration against the "
                   "calibration", taught, stages["offset"], "offset", ch,
                   regs["offset"], J, pred)
    compare_figure(os.path.join(out, "6_overlay_taught_vs_after_servo.png"),
                   "6. Taught vs after the servo: back on the crosshairs",
                   "registration on image edges, no bore / needle detector involved", taught, stages["servoed"],
                   "after servo", ch, regs["servoed"], J)
    compare_figure(os.path.join(out, "7_overlay_taught_vs_previous_run.png"),
                   "7. Taught vs the previous center run's result", "registration on image edges",
                   taught, stages["now"], "previous run", ch, regs["now"], J)
    print("\nFigures in", out)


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
    os._exit(code)
