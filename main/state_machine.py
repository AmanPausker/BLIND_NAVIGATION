"""
Navigation State Machine for Blind Navigation Perception.
Manages hysteresis transitions between CLEAR, CAUTION, and STOP.
"""

from typing import Tuple


class NavigationStateMachine:
    """
    Hysteresis State Machine managing transitions between CLEAR, CAUTION, and STOP.
    Uses debounce counters to eliminate state fluttering/chatter.
    """
    STATE_CLEAR = "CLEAR"
    STATE_CAUTION = "CAUTION"
    STATE_STOP = "STOP"

    def __init__(
        self,
        stop_dist_thresh: float = 1.25,     # Obstacle < 1.25m -> STOP
        caution_dist_thresh: float = 2.40,  # Obstacle < 2.40m -> CAUTION
        stop_clearance_thresh: float = 30.0,
        caution_clearance_thresh: float = 65.0,
        persistence_frames: int = 3
    ):
        self.stop_dist_thresh = stop_dist_thresh
        self.caution_dist_thresh = caution_dist_thresh
        self.stop_clearance_thresh = stop_clearance_thresh
        self.caution_clearance_thresh = caution_clearance_thresh
        self.persistence_frames = persistence_frames

        self.current_state = self.STATE_CLEAR
        self.pending_state = self.STATE_CLEAR
        self.pending_count = 0

    def update(self, nearest_dist_m: float, corridor_clearance_pct: float) -> Tuple[str, Tuple[int, int, int]]:
        """
        Updates state with hysteresis. Emergency stops transition immediately.
        """
        # Determine instantaneous target state
        if nearest_dist_m < self.stop_dist_thresh or corridor_clearance_pct < self.stop_clearance_thresh:
            target_state = self.STATE_STOP
        elif nearest_dist_m < self.caution_dist_thresh or corridor_clearance_pct < self.caution_clearance_thresh:
            target_state = self.STATE_CAUTION
        else:
            target_state = self.STATE_CLEAR

        # Immediate escalation to STOP for safety
        if target_state == self.STATE_STOP:
            self.current_state = self.STATE_STOP
            self.pending_state = self.STATE_STOP
            self.pending_count = 0
        elif target_state == self.current_state:
            self.pending_state = self.current_state
            self.pending_count = 0
        else:
            # Debounce state de-escalation
            if target_state == self.pending_state:
                self.pending_count += 1
                if self.pending_count >= self.persistence_frames:
                    self.current_state = target_state
                    self.pending_count = 0
            else:
                self.pending_state = target_state
                self.pending_count = 1

        # State color mapping (BGR format)
        if self.current_state == self.STATE_STOP:
            color = (0, 0, 255)       # Bright Red
        elif self.current_state == self.STATE_CAUTION:
            color = (0, 215, 255)     # Amber / Yellow
        else:
            color = (50, 255, 50)     # Bright Green

        return self.current_state, color

    def update_guidance(self, raw_guidance: str) -> str:
        """
        Debounce directional guidance commands to eliminate rapid steering chatter.
        STOP transitions take effect immediately.
        """
        if not hasattr(self, 'current_guidance'):
            self.current_guidance = raw_guidance
            self.pending_guidance = raw_guidance
            self.guidance_count = 0
            return self.current_guidance

        if raw_guidance == "STOP":
            self.current_guidance = "STOP"
            self.pending_guidance = "STOP"
            self.guidance_count = 0
            return self.current_guidance

        if raw_guidance == self.current_guidance:
            self.pending_guidance = raw_guidance
            self.guidance_count = 0
        else:
            if raw_guidance == self.pending_guidance:
                self.guidance_count += 1
                if self.guidance_count >= self.persistence_frames:
                    self.current_guidance = raw_guidance
                    self.guidance_count = 0
            else:
                self.pending_guidance = raw_guidance
                self.guidance_count = 1

        return self.current_guidance

    def get_zone_color(self, dist_m: float, clearance_pct: float) -> Tuple[int, int, int]:
        """Maps physical distance and clearance % to color (Red / Amber / Green)."""
        if dist_m < self.stop_dist_thresh or clearance_pct < self.stop_clearance_thresh:
            return (0, 0, 255)       # Red
        elif dist_m < self.caution_dist_thresh or clearance_pct < self.caution_clearance_thresh:
            return (0, 215, 255)     # Amber
        return (50, 255, 50)         # Green
