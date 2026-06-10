import os
import time
import cv2
import numpy as np
from collections import deque, Counter

from modules.hand_tracking import HandTracker
from modules.mouse_controller import MouseController
from modules.volume_controller import VolumeController
from modules.brightness_controller import BrightnessController

# ── Gesture constants ──────────────────────────────────────────────────────────
G_CURSOR      = 'Cursor'       # index only  -> move + pinch-click
G_LEFT_CLICK  = 'Left Click'   # pinch while in cursor mode
G_RIGHT_CLICK = 'Right Click'  # index + middle
G_SCROLL      = 'Scroll'       # index + middle + ring -> wave up/down to scroll
G_VOL_UP      = 'Volume Up'    # thumbs up (fist + thumb pointing up)
G_VOL_DOWN    = 'Volume Down'  # thumbs down (fist + thumb pointing down)
G_BRIGHTNESS  = 'Brightness'   # open palm (all 4 fingers) + wave up/down
G_NONE        = 'None'


class GestureOS:
    # ── Sensitivity / tuning ──────────────────────────────────────────────────
    SMOOTH          = 3      # lower = faster cursor
    CAM_MARGIN_X    = 150    # px to trim from left/right of camera frame (for comfortable corner reach)
    CAM_MARGIN_Y    = 100    # px to trim from top/bottom (for comfortable corner reach)
    PINCH_RATIO     = 0.23   # scale-invariant: thumb-index / hand_scale threshold
    SCROLL_CD       = 0.08   # s between scroll ticks (reduced for faster scroll)
    RCLICK_CD       = 0.60   # s: right click fires once, then cooldown
    VOL_STEP        = 0.05   # volume fraction per thumbs gesture
    VOL_CD          = 0.45   # s between volume steps
    BRIGHT_STEP     = 5      # % brightness per wave
    BRIGHT_CD       = 0.30   # s between brightness steps
    BRIGHT_THRESH   = 8      # px vertical wrist movement to trigger brightness
    STAB_FRAMES     = 2      # frames for gesture majority vote — 2 = near-instant
    # ─────────────────────────────────────────────────────────────────────────

    def __init__(self):
        self.cap = cv2.VideoCapture(0)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

        self.tracker    = HandTracker(max_num_hands=1,
                                      detection_confidence=0.75,
                                      tracking_confidence=0.80)
        self.mouse      = MouseController(smoothening=self.SMOOTH)
        # Margins already default to 25/20 in MouseController; sync them here
        self.mouse.cam_margin_x = self.CAM_MARGIN_X
        self.mouse.cam_margin_y = self.CAM_MARGIN_Y
        self.vol        = VolumeController()
        self.bright     = BrightnessController()

        os.makedirs('screenshots', exist_ok=True)

        # ── Display state ──────────────────────────────────────────────────────
        self.gesture_label  = G_NONE
        self.note           = ''
        self.note_timer     = 0.0
        self.vol_pct        = self.vol.get_volume_percentage()
        self.bright_pct     = self.bright.current_brightness
        self.fps            = 0
        self._last_ft       = time.time()
        self._hand_scale    = 0.0   # live hand scale for HUD

        # ── Gesture stability buffer ───────────────────────────────────────────
        self._gbuf = deque(maxlen=self.STAB_FRAMES)

        # ── Action cooldowns ───────────────────────────────────────────────────
        self._t_scroll  = 0.0
        self._t_rclick  = 0.0
        self._t_vol     = 0.0
        self._t_bright  = 0.0

        # ── Pinch / click state ────────────────────────────────────────────────
        self._pinching  = False
        self._clicked   = False
        self._last_pinch_release_time = 0.0

        # ── Right-click one-shot per hold ──────────────────────────────────────
        self._rclick_fired = False

        # ── Brightness wave: previous wrist y ─────────────────────────────────
        self._prev_wy = None

    # ── Gesture classifier (uses reliable y-coord landmarks) ──────────────────
    def _classify(self, hand):
        fs = self.tracker.finger_states(hand)
        lm = hand['landmarks']

        # Priority 1 — thumbs gestures (fist)
        if fs['thumbs_up']:
            return G_VOL_UP
        if fs['thumbs_down']:
            return G_VOL_DOWN

        # Calculate distance between thumb tip and index tip for pinch check
        dist = int(np.hypot(lm[4][0]-lm[8][0], lm[4][1]-lm[8][1]))
        hand_scale = hand.get('scale', 120.0)
        pinch_threshold = max(20, min(65, int(hand_scale * self.PINCH_RATIO)))
        
        # Use hysteresis for classifying pinch as cursor mode
        thresh = int(pinch_threshold * 1.30) if self._pinching else pinch_threshold
        is_pinching = dist < thresh

        # Priority 1.5 — If pinching and other fingers are closed, keep cursor mode active
        if is_pinching and not fs['middle'] and not fs['ring'] and not fs['pinky']:
            return G_CURSOR

        n = fs['count']

        # Priority 2 — open palm (4 fingers) → brightness
        if n == 4 and fs['index'] and fs['middle'] and fs['ring'] and fs['pinky']:
            return G_BRIGHTNESS

        # Priority 3 — 3 fingers → scroll (motion-based)
        if n == 3 and fs['index'] and fs['middle'] and fs['ring'] and not fs['pinky']:
            return G_SCROLL

        # Priority 4 — 2 fingers (index + middle) → right click
        if n == 2 and fs['index'] and fs['middle'] and not fs['ring']:
            return G_RIGHT_CLICK

        # Priority 5 — 1 finger (index only) → cursor + pinch-click
        if n == 1 and fs['index']:
            return G_CURSOR

        return G_NONE

    # ── Stable gesture via majority vote ──────────────────────────────────────
    def _stable(self, raw):
        self._gbuf.append(raw)
        return Counter(self._gbuf).most_common(1)[0][0]

    # ── Main loop ─────────────────────────────────────────────────────────────
    def run(self):
        while True:
            ok, frame = self.cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)
            fh, fw = frame.shape[:2]

            frame, hands = self.tracker.find_hands(frame, draw=True)
            self._update_fps()

            if hands:
                hand = hands[0]
                self._hand_scale = hand.get('scale', 0.0)
                raw     = self._classify(hand)
                gesture = self._stable(raw)
                self.gesture_label = gesture
                self._act(gesture, hand, fw, fh, frame)
            else:
                self._gbuf.clear()
                self._hand_scale = 0.0
                if self._pinching:
                    self.mouse.stop_drag()
                self._pinching = self._clicked = self._rclick_fired = False
                self._prev_wy  = None
                self.gesture_label = G_NONE

            self._draw_hud(frame)
            cv2.imshow('GestureOS  |  Press Q to quit', frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        self.cap.release()
        cv2.destroyAllWindows()

    # ── Dispatch gesture actions ───────────────────────────────────────────────
    def _act(self, gesture, hand, fw, fh, frame):
        lm  = hand['landmarks']
        now = time.time()

        # ── CURSOR + PINCH CLICK ───────────────────────────────────────────────
        if gesture == G_CURSOR:
            # Weighted average of index tip (8) and index MCP (5) to reduce finger tremor
            ix = int(lm[8][0] * 0.75 + lm[5][0] * 0.25)
            iy = int(lm[8][1] * 0.75 + lm[5][1] * 0.25)
            dist = int(np.hypot(lm[4][0]-lm[8][0], lm[4][1]-lm[8][1]))
            
            # Dynamic, scale-invariant pinch distance threshold
            hand_scale = hand.get('scale', 120.0)
            pinch_threshold = max(20, min(65, int(hand_scale * self.PINCH_RATIO)))
            
            self.mouse.move_cursor(ix, iy, fw, fh, thumb_index_dist=dist, hand_scale=hand_scale)
            ratio = max(0.0, min(1.0, dist / pinch_threshold))
            ring_r  = int(6 + 14 * ratio)           # shrinks as fingers close
            color   = (0, int(255*ratio), int(255*(1-ratio)))  # green→red

            cv2.circle(frame, lm[4], ring_r, color, 2)
            cv2.circle(frame, lm[8], ring_r, color, 2)
            cv2.line(frame, lm[4], lm[8], color, 1)

            # Apply hysteresis for robust pinch state
            thresh = int(pinch_threshold * 1.30) if self._pinching else pinch_threshold

            if dist < thresh:
                if not self._pinching:
                    self._pinching = True
                    # Check if this pinch occurs quickly after the last pinch release
                    if now - self._last_pinch_release_time < 0.35:
                        self.mouse.double_click()
                        self.gesture_label = 'Double Click'
                        self._notify('[Double Click]')
                        self._clicked = True
                    else:
                        self.mouse.start_drag()
                        self.gesture_label = 'Pinch / Drag'
                        self._notify('[Pinch / Drag]')
                        self._clicked = True
            else:
                if self._pinching:
                    self.mouse.stop_drag()
                    self._last_pinch_release_time = now
                self._pinching = False
                self._clicked  = False
            self._rclick_fired = False
            self._prev_wy = None

        # ── RIGHT CLICK (index + middle) ──────────────────────────────────────
        elif gesture == G_RIGHT_CLICK:
            # Use same weighted average coordinate for consistency
            ix = int(lm[8][0] * 0.75 + lm[5][0] * 0.25)
            iy = int(lm[8][1] * 0.75 + lm[5][1] * 0.25)
            self.mouse.move_cursor(ix, iy, fw, fh)
            if not self._rclick_fired and now - self._t_rclick > self.RCLICK_CD:
                self.mouse.right_click()
                self._notify('[Right Click]')
                self._t_rclick    = now
                self._rclick_fired = True
            self._prev_wy = None

        # ── SCROLL (3 fingers + movement) ─────────────────────────────────────
        elif gesture == G_SCROLL:
            # Use average of index + middle fingertip y — more stable than wrist
            wy = (lm[8][1] + lm[12][1]) // 2
            if self._prev_wy is not None:
                dy = self._prev_wy - wy    # +ve = hand moved UP (y decreases)
                if abs(dy) > 4 and now - self._t_scroll > self.SCROLL_CD:
                    # Scale scroll amount proportionally to movement speed
                    amt = int(dy / 8)          # smooth, proportional scroll
                    if amt != 0:
                        self.mouse.scroll(amt)
                        direction = 'Up' if dy > 0 else 'Down'
                        self._notify(f'[Scroll {direction}]')
                        self._t_scroll = now
            self._prev_wy = wy
            self._rclick_fired = False
            return  # keep _prev_wy

        # ── VOLUME UP (Thumbs Up) ─────────────────────────────────────────────
        elif gesture == G_VOL_UP:
            if now - self._t_vol > self.VOL_CD:
                new = min(1.0, self.vol.current_volume + self.VOL_STEP)
                self.vol.set_volume(new)
                self.vol_pct = self.vol.get_volume_percentage()
                self._notify(f'[Volume +] {self.vol_pct}%')
                self._t_vol = now
            self.vol.draw_volume_bar(frame, self.vol_pct)
            self._rclick_fired = False
            self._prev_wy = None

        # ── VOLUME DOWN (Thumbs Down) ─────────────────────────────────────────
        elif gesture == G_VOL_DOWN:
            if now - self._t_vol > self.VOL_CD:
                new = max(0.0, self.vol.current_volume - self.VOL_STEP)
                self.vol.set_volume(new)
                self.vol_pct = self.vol.get_volume_percentage()
                self._notify(f'[Volume -] {self.vol_pct}%')
                self._t_vol = now
            self.vol.draw_volume_bar(frame, self.vol_pct)
            self._rclick_fired = False
            self._prev_wy = None

        # ── BRIGHTNESS (Open palm wave up / down) ─────────────────────────────
        elif gesture == G_BRIGHTNESS:
            wy = lm[0][1]   # wrist y in camera pixels
            if self._prev_wy is not None:
                dy = self._prev_wy - wy    # +ve = hand moved UP
                if abs(dy) > self.BRIGHT_THRESH and now - self._t_bright > self.BRIGHT_CD:
                    direction = 1 if dy > 0 else -1
                    new_b = max(0, min(100, self.bright.current_brightness + direction * self.BRIGHT_STEP))
                    self.bright.set_brightness(new_b)
                    self.bright_pct = self.bright.current_brightness
                    label = 'Up' if direction > 0 else 'Down'
                    self._notify(f'[Brightness {label}] {self.bright_pct}%')
                    self._t_bright = now
            self._prev_wy = wy
            self.bright.draw_brightness_bar(frame, self.bright_pct)
            self._rclick_fired = False
            return   # keep _prev_wy

        # ── NONE ──────────────────────────────────────────────────────────────
        else:
            self._rclick_fired = False

        # Reset brightness/scroll wrist tracking unless in active gesture
        if gesture not in (G_BRIGHTNESS, G_SCROLL):
            self._prev_wy = None

    # ── Notification helper ───────────────────────────────────────────────────
    def _notify(self, text, duration=1.2):
        self.note       = text
        self.note_timer = time.time() + duration

    # ── HUD overlay ───────────────────────────────────────────────────────────
    def _draw_hud(self, frame):
        fh, fw = frame.shape[:2]

        # Draw active cursor boundary box
        cv2.rectangle(frame, 
                      (self.CAM_MARGIN_X, self.CAM_MARGIN_Y), 
                      (fw - self.CAM_MARGIN_X, fh - self.CAM_MARGIN_Y), 
                      (100, 100, 100), 1, cv2.LINE_AA)
        cv2.putText(frame, "Active Cursor Area", 
                    (self.CAM_MARGIN_X + 5, self.CAM_MARGIN_Y - 8), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (140, 140, 140), 1, cv2.LINE_AA)

        # Semi-transparent top-left info panel (taller to fit Scale line)
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (380, 210), (10, 10, 10), cv2.FILLED)
        cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

        # Gesture + stats
        gcolor = (0, 255, 160) if self.gesture_label not in (G_NONE, '') else (120, 120, 120)
        cv2.putText(frame, f'Gesture : {self.gesture_label}',
                    (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.72, gcolor, 2)
        cv2.putText(frame, f'Volume  : {self.vol_pct}%',
                    (12, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (255, 255, 255), 1)
        cv2.putText(frame, f'Bright  : {self.bright_pct}%',
                    (12, 88), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (255, 255, 255), 1)
        cv2.putText(frame, f'FPS     : {self.fps}',
                    (12, 114), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (0, 220, 0), 1)
        cv2.putText(frame, f'Scale   : {int(self._hand_scale)}px',
                    (12, 138), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (160, 160, 255), 1)

        # Notification (fades after duration)
        if self.note and time.time() < self.note_timer:
            cv2.putText(frame, self.note,
                        (12, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 210, 255), 2)

        # Volume bar (always visible, right side)
        bx = fw - 40
        cv2.rectangle(frame, (bx, 50), (bx+20, 300), (255,255,255), 1)
        vh = int((self.vol_pct / 100) * 248)
        cv2.rectangle(frame, (bx+1, 300-vh), (bx+19, 299), (0, 220, 80), cv2.FILLED)
        cv2.putText(frame, 'VOL', (bx-2, 315), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200,200,200), 1)

        # Brightness bar (always visible, right side)
        bx2 = fw - 80
        cv2.rectangle(frame, (bx2, 50), (bx2+20, 300), (255,255,255), 1)
        bh = int((self.bright_pct / 100) * 248)
        cv2.rectangle(frame, (bx2+1, 300-bh), (bx2+19, 299), (0, 200, 255), cv2.FILLED)
        cv2.putText(frame, 'BRI', (bx2-2, 315), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200,200,200), 1)

        # Cheat-sheet — bottom right
        hints = [
            '[1 finger ] Cursor + Pinch=Click',
            '[2 fingers] Right Click (once)',
            '[3 fingers] Wave Up/Dn to Scroll',
            '[Thumb Up ] Volume +',
            '[Thumb Dn ] Volume -',
            '[Open Palm] Wave Up = Bright +',
            '[Open Palm] Wave Dn = Bright -',
        ]
        panel_h = len(hints) * 20 + 10
        panel_w = 310
        px, py  = fw - panel_w - 10, fh - panel_h - 10
        ov2 = frame.copy()
        cv2.rectangle(ov2, (px-5, py-5), (fw-5, fh-5), (10,10,10), cv2.FILLED)
        cv2.addWeighted(ov2, 0.50, frame, 0.50, 0, frame)
        for i, h in enumerate(hints):
            cv2.putText(frame, h, (px, py + i*20 + 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (190, 190, 190), 1)

    # ── FPS ───────────────────────────────────────────────────────────────────
    def _update_fps(self):
        now = time.time()
        dt  = now - self._last_ft
        self.fps = int(1 / dt) if dt > 0 else 0
        self._last_ft = now


if __name__ == '__main__':
    GestureOS().run()
