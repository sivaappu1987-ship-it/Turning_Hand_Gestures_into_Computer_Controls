import numpy as np
import pyautogui
import time
import sys

# ── Windows native mouse API ───────────────────────────────────────────────────
IS_WINDOWS = sys.platform.startswith('win')
if IS_WINDOWS:
    import ctypes
    _u32 = ctypes.windll.user32

    # mouse_event flags
    _LEFTDOWN  = 0x0002
    _LEFTUP    = 0x0004
    _RIGHTDOWN = 0x0008
    _RIGHTUP   = 0x0010
    _WHEEL     = 0x0800

    def _set_pos(x, y):
        _u32.SetCursorPos(int(x), int(y))

    def _mouse_ev(flags, wheel=0):
        _u32.mouse_event(flags, 0, 0, wheel, 0)

else:
    def _set_pos(x, y):
        pyautogui.moveTo(int(x), int(y))

    def _mouse_ev(flags, wheel=0):
        pass   # handled per-method via pyautogui

# Disable pyautogui built-in pauses
pyautogui.FAILSAFE = False
pyautogui.PAUSE    = 0.0


# ── One-Euro Filter ────────────────────────────────────────────────────────────
class OneEuroFilter:
    """Adaptive low-pass filter:
      - Stationary hand  → high smoothing (low jitter)
      - Fast movement    → low smoothing  (low lag)
    Tuning guide:
      min_cutoff  ↓  → more smoothing at rest (but more lag on small moves)
      beta        ↑  → quicker response to fast moves
    """
    def __init__(self, t0, x0, min_cutoff=0.5, beta=0.15, d_cutoff=1.0):
        self.min_cutoff = min_cutoff
        self.beta       = beta
        self.d_cutoff   = d_cutoff
        self.x_prev     = float(x0)
        self.dx_prev    = 0.0
        self.t_prev     = float(t0)

    def __call__(self, t, x, min_cutoff=None, beta=None):
        dt = t - self.t_prev
        if dt <= 1e-6:
            return self.x_prev

        mc  = min_cutoff if min_cutoff is not None else self.min_cutoff
        b   = beta       if beta       is not None else self.beta

        # Derivative estimate (velocity)
        dx  = (x - self.x_prev) / dt
        # Smooth the derivative
        ad  = 1.0 / (1.0 + 1.0 / (2.0 * np.pi * self.d_cutoff * dt))
        dxs = ad * dx + (1.0 - ad) * self.dx_prev

        # Adaptive cutoff
        cutoff = mc + b * abs(dxs)
        a  = 1.0 / (1.0 + 1.0 / (2.0 * np.pi * cutoff * dt))
        xs = a * x + (1.0 - a) * self.x_prev

        self.x_prev  = xs
        self.dx_prev = dxs
        self.t_prev  = t
        return xs


# ── MouseController ────────────────────────────────────────────────────────────
class MouseController:
    # ── Tuning ────────────────────────────────────────────────────────────────
    # One-Euro parameters for free-cursor mode:
    #   min_cutoff=0.08 → gentle jitter filtering (very stable at rest)
    #   beta=0.35       → fast responsiveness (low lag when moving fast)
    EURO_MIN_CUTOFF = 0.08
    EURO_BETA       = 0.35

    # Drag smoothing (smoother and responsive during drag)
    DRAG_MIN_CUTOFF = 0.15
    DRAG_BETA       = 0.25

    # Pinch approach dampening thresholds (normalised: dist / hand_scale)
    DAMP_HEAVY = 0.28   # below this → heavy smoothing (prevents drift while aiming)
    DAMP_MED   = 0.42   # below this → medium smoothing

    def __init__(self, smoothening=4):
        self.screen_width, self.screen_height = pyautogui.size()
        self.smoothening = smoothening

        # Cursor state
        self.prev_x, self.prev_y = 0.0, 0.0
        self.last_click_time     = 0.0
        self.dragging            = False

        # Camera FOV margins (will be overridden by GestureOS)
        self.cam_margin_x = 25
        self.cam_margin_y = 20

        # Filters — initialised on first frame so we know the timestamp
        self._fx: OneEuroFilter = None
        self._fy: OneEuroFilter = None

    # ── Cursor movement ────────────────────────────────────────────────────────
    def move_cursor(self, x, y, frame_width, frame_height,
                    thumb_index_dist=None, hand_scale=None):
        now = time.perf_counter()          # higher resolution than time.time()

        # Map camera coords → screen coords
        mx = self.cam_margin_x
        my = self.cam_margin_y
        xc = max(mx, min(frame_width  - mx, x))
        yc = max(my, min(frame_height - my, y))

        tx = np.interp(xc, (mx, frame_width  - mx), (0, self.screen_width))
        ty = np.interp(yc, (my, frame_height - my), (0, self.screen_height))

        # Lazy-initialise filters on first call
        if self._fx is None:
            self._fx = OneEuroFilter(now, tx, self.EURO_MIN_CUTOFF, self.EURO_BETA)
            self._fy = OneEuroFilter(now, ty, self.EURO_MIN_CUTOFF, self.EURO_BETA)
            self.prev_x, self.prev_y = tx, ty

        # Decide filter aggressiveness based on how close fingers are to pinching
        mc = self.EURO_MIN_CUTOFF
        b  = self.EURO_BETA

        if self.dragging:
            # Smooth, responsive dragging behavior
            mc = self.DRAG_MIN_CUTOFF
            b  = self.DRAG_BETA
        elif thumb_index_dist is not None and hand_scale and hand_scale > 0:
            nd = thumb_index_dist / hand_scale          # 0.0 = fully pinched
            if nd < self.DAMP_HEAVY:
                # Very close to click — stabilise hard so cursor doesn't wander
                mc, b = 0.02, 0.001
            elif nd < self.DAMP_MED:
                # Approaching click — moderate stabilisation
                mc, b = 0.10, 0.015

        # Filter
        cx = self._fx(now, tx, mc, b)
        cy = self._fy(now, ty, mc, b)

        # Move
        try:
            _set_pos(cx, cy)
        except Exception:
            pyautogui.moveTo(int(cx), int(cy))

        self.prev_x, self.prev_y = cx, cy

    # ── Clicks ─────────────────────────────────────────────────────────────────
    def left_click(self):
        if IS_WINDOWS:
            try:
                _mouse_ev(_LEFTDOWN)
                _mouse_ev(_LEFTUP)
                return
            except Exception:
                pass
        pyautogui.click()

    def right_click(self):
        if IS_WINDOWS:
            try:
                _mouse_ev(_RIGHTDOWN)
                _mouse_ev(_RIGHTUP)
                return
            except Exception:
                pass
        pyautogui.click(button='right')

    def double_click(self):
        if IS_WINDOWS:
            try:
                _mouse_ev(_LEFTDOWN); _mouse_ev(_LEFTUP)
                time.sleep(0.04)
                _mouse_ev(_LEFTDOWN); _mouse_ev(_LEFTUP)
                return
            except Exception:
                pass
        pyautogui.doubleClick()

    # ── Scroll ─────────────────────────────────────────────────────────────────
    def scroll(self, amount):
        """amount > 0 → scroll up, < 0 → scroll down"""
        if IS_WINDOWS:
            try:
                # 120 units = one standard wheel notch
                _mouse_ev(_WHEEL, int(amount * 120))
                return
            except Exception:
                pass
        pyautogui.scroll(amount)

    # ── Drag ───────────────────────────────────────────────────────────────────
    def start_drag(self):
        if not self.dragging:
            if IS_WINDOWS:
                try:
                    _mouse_ev(_LEFTDOWN)
                    self.dragging = True
                    return
                except Exception:
                    pass
            pyautogui.mouseDown()
            self.dragging = True

    def stop_drag(self):
        if self.dragging:
            if IS_WINDOWS:
                try:
                    _mouse_ev(_LEFTUP)
                    self.dragging = False
                    return
                except Exception:
                    pass
            pyautogui.mouseUp()
            self.dragging = False

    # ── Legacy helper ──────────────────────────────────────────────────────────
    def check_double_click(self, pinch_active):
        now = time.time()
        if pinch_active and (now - self.last_click_time) < 0.45:
            self.last_click_time = 0
            return True
        if pinch_active:
            self.last_click_time = now
        return False
