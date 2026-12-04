class PickCounter:
    """
    Counts units for one hand-off location (the yellow person's box, overlapping a counted box).

    A box is worth 2 or 4 units, read from its detected class. A count triggers THE MOMENT a qualifying
    value is detected -- no waiting for several steady frames. Any value can start a new box, including
    the highest value (4) directly, EXCEPT a reading that exactly repeats the value the PREVIOUS box
    just sealed at: that is treated as the same box still lingering in view, not a new one, and is
    ignored until a genuinely different reading appears.

    From the moment a box is committed, THE SAME BOX is assumed -- however long it takes, with no time
    limit -- until its value reaches the highest configured value (4): a HIGHER reading than what is
    committed corrects the total upward by the difference (not the new value added on top), on the same
    frame it is read; a lower or equal reading changes nothing, so the total never falls. Once the
    committed value reaches the highest configured value, the box is SEALED: the next reading, if it
    differs from the value that just sealed, starts a brand new box at once; if it repeats that same
    value, it is ignored (still the same lingering box) until a different reading comes along.

    Trade-off of triggering instantly: a single misread frame now also counts at once, since there is no
    multi-frame confirmation any more. If your detections flicker, that can create a wrong box; weigh
    that against the delay the old design had.

    Example (your own numbers): 4 -> total 4 (the first box, sealed at once); the SAME box lingers and
    reads 4 again -> no change; 2 (a genuinely new box) -> total 6 (counted on the very first frame it
    is read); 4 -> total 8 (also on the very first frame of that reading).
    """

    def __init__(self, overlap_frames=5, release_s=2.0, max_gap_frames=2, max_value=None):
        self.overlap_frames = overlap_frames   # kept for compatibility (shown in the overlay); no longer gates counting
        self.max_gap = max_gap_frames          # kept for compatibility; unused (there is no run-up to lose)
        self.max_value = max_value             # the highest configured box value (e.g. 4): reaching it seals the box
        self.release_s = release_s             # kept for compatibility; not used to decide "same box or new box"

        self.total = 0                # units counted so far (the running total written to the database)
        self.locked = False           # True: a box is open (committed, not yet sealed)
        self.run = 0                  # always 0 now (no run-up phase); kept so old overlay text does not break
        self._committed = 0           # the value already counted for the box that is currently open
        self._last_sealed = None      # the value the PREVIOUS box sealed at; that exact value can't start the next box

    def new_trolley(self):
        """The trolley left the station: forget the open/sealed box, so the next trolley's first
        reading is counted in full (e.g. a 4 adds 4). The running total is kept."""
        self.locked = False
        self._committed = 0
        self._last_sealed = None

    def reset(self):
        pass   # nothing to reset: there is no run-up state any more (kept for compatibility)

    def update(self, now, overlapping, value=None):
        """Call every frame. `value` is the touched box's unit value (2, 4, ...) when `overlapping` is
        True; it is ignored when `overlapping` is False. Returns the units just added (0 most frames)."""
        if not (overlapping and value is not None):
            return 0                                            # nothing to read this frame

        if self.locked:
            if value > self._committed:
                delta = value - self._committed
                self._committed = value
                self.total += delta
                if self.max_value is not None and self._committed >= self.max_value:
                    self.locked = False                         # sealed: a DIFFERENT reading starts the next box
                    self._last_sealed = self._committed
                    self._committed = 0
                return delta
            return 0                                            # a lower (or equal) reading never reduces the count

        # no open box right now: a reading identical to what the PREVIOUS box just sealed at is ignored
        # (the same box still lingering in view); any other reading starts and commits a new box AT ONCE
        if value == self._last_sealed:
            return 0
        self.total += value
        self._committed = value
        if self.max_value is not None and value >= self.max_value:
            self._last_sealed = value                            # this new box reached the top in one go: sealed at once
        else:
            self.locked = True
            self._last_sealed = None                             # a genuinely new, open box has started: forget the old seal
        return value