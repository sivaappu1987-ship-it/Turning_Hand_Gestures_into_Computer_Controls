import cv2
import numpy as np

try:
    import mediapipe as mp
    if hasattr(mp, 'solutions'):
        mp_hands = mp.solutions.hands
        mp_draw  = mp.solutions.drawing_utils
    elif hasattr(mp, 'python') and hasattr(mp.python, 'solutions'):
        mp_hands = mp.python.solutions.hands
        mp_draw  = mp.python.solutions.drawing_utils
    else:
        raise ImportError('mediapipe.solutions not available')
except Exception as exc:
    try:
        from mediapipe.python.solutions import hands as mp_hands
        from mediapipe.python.solutions import drawing_utils as mp_draw
    except Exception:
        try:
            from mediapipe import python as mp_python
            mp_hands = mp_python.solutions.hands
            mp_draw  = mp_python.solutions.drawing_utils
        except Exception:
            raise ImportError(
                'MediaPipe hand tracking could not be imported. '
                'Install compatible versions with:\n'
                'pip install mediapipe==0.10.21 tensorflow==2.16.1 protobuf==4.25.9'
            ) from exc


class HandTracker:
    # Min pixel gap the fingertip must be ABOVE the PIP joint to count as extended.
    # A positive value here makes detection robust to hand tilting.
    FINGER_THRESH = 12

    def __init__(self, max_num_hands=1,
                 detection_confidence=0.75,
                 tracking_confidence=0.72):
        self.mp_hands = mp_hands
        self.mp_draw  = mp_draw
        self.hands = self.mp_hands.Hands(
            max_num_hands=max_num_hands,
            min_detection_confidence=detection_confidence,
            min_tracking_confidence=tracking_confidence,
            model_complexity=1,
        )
        self.results = None

    # ── Frame processing ──────────────────────────────────────────────────────
    def find_hands(self, frame, draw=True):
        rgb  = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        self.results = self.hands.process(rgb)
        all_hands = []

        if self.results.multi_hand_landmarks:
            for hand_lm in self.results.multi_hand_landmarks:
                hand = self._extract(frame, hand_lm)
                all_hands.append(hand)
                if draw:
                    self.mp_draw.draw_landmarks(
                        frame, hand_lm, self.mp_hands.HAND_CONNECTIONS,
                        self.mp_draw.DrawingSpec(color=(255,255,255), thickness=2, circle_radius=3),
                        self.mp_draw.DrawingSpec(color=(0,200,255), thickness=2, circle_radius=2),
                    )
                    self._draw_bbox(frame, hand)
        return frame, all_hands

    def _extract(self, frame, hand_lm):
        h, w, _ = frame.shape
        lm = [(int(p.x * w), int(p.y * h)) for p in hand_lm.landmark]
        xs = [p[0] for p in lm]
        ys = [p[1] for p in lm]
        bbox = (min(xs), min(ys), max(xs), max(ys))
        cx   = (bbox[0] + bbox[2]) // 2
        cy   = (bbox[1] + bbox[3]) // 2
        handedness = 'Unknown'
        if self.results.multi_handedness:
            handedness = self.results.multi_handedness[0].classification[0].label
        
        # Calculate scale of the hand: distance between wrist (0) and middle MCP (9)
        scale = np.hypot(lm[9][0] - lm[0][0], lm[9][1] - lm[0][1])
        if scale < 1.0:
            scale = 1.0

        return {'landmarks': lm, 'bbox': bbox, 'center': (cx, cy), 'handedness': handedness, 'scale': scale}

    def _draw_bbox(self, frame, hand):
        x1, y1, x2, y2 = hand['bbox']
        cv2.rectangle(frame, (x1-15, y1-15), (x2+15, y2+15), (200, 0, 255), 2)
        cv2.putText(frame, hand['handedness'],
                    (x1-15, y1-22), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (200, 0, 255), 2)

    # ── Finger state helpers (used by main.py) ────────────────────────────────
    def finger_states(self, hand):
        """Returns per-finger extension state using scale-invariant distance from wrist.
        
        This method is highly robust to hand rotation, tilt, and vertical movement
        (downward/upward cursor sweeps).
        """
        lm = hand['landmarks']
        wrist = lm[0]
        
        # Scale of the hand: distance between wrist (0) and middle MCP knuckle (9)
        hand_scale = np.hypot(lm[9][0] - wrist[0], lm[9][1] - wrist[1])
        if hand_scale < 1.0:
            hand_scale = 1.0
            
        # Margin for extension check (12% of hand scale)
        margin = hand_scale * 0.12
        
        # Calculate distances from wrist for tips and PIP joints
        def is_extended(tip_idx, pip_idx):
            d_tip = np.hypot(lm[tip_idx][0] - wrist[0], lm[tip_idx][1] - wrist[1])
            d_pip = np.hypot(lm[pip_idx][0] - wrist[0], lm[pip_idx][1] - wrist[1])
            return d_tip > (d_pip + margin)

        index_up  = is_extended(8, 6)
        middle_up = is_extended(12, 10)
        ring_up   = is_extended(16, 14)
        pinky_up  = is_extended(20, 18)

        fingers_curled = not (index_up or middle_up or ring_up or pinky_up)

        # For Thumbs Up / Down:
        # Check if 4 fingers are curled, and use position of thumb tip relative to landmarks
        thumb_tip = lm[4]
        index_mcp = lm[5]
        
        thumbs_up   = fingers_curled and (thumb_tip[1] < index_mcp[1] - hand_scale * 0.15)
        thumbs_down = fingers_curled and (thumb_tip[1] > wrist[1] + hand_scale * 0.1)

        return {
            'index':       index_up,
            'middle':      middle_up,
            'ring':        ring_up,
            'pinky':       pinky_up,
            'thumbs_up':   thumbs_up,
            'thumbs_down': thumbs_down,
            'count':       sum([index_up, middle_up, ring_up, pinky_up]),
        }

    # ── Legacy fingers_up kept for compatibility ───────────────────────────────
    def fingers_up(self, hand):
        lm = hand['landmarks']
        if not lm:
            return []
        tips = [4, 8, 12, 16, 20]
        result = [lm[tips[0]][0] < lm[tips[0]-1][0]]
        for i in range(1, 5):
            result.append(lm[tips[i]][1] < lm[tips[i]-2][1])
        return result

    # ── Distance ──────────────────────────────────────────────────────────────
    def find_distance(self, p1, p2, hand=None):
        if hand is not None:
            lm = hand['landmarks']
            x1, y1 = lm[p1]; x2, y2 = lm[p2]
        else:
            x1, y1 = p1; x2, y2 = p2
        return int(np.hypot(x2-x1, y2-y1)), (x1,y1), (x2,y2)
