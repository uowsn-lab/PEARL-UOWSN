"""Prototype Y-side asymmetric reception suppression and send-opportunity protection."""
from auv_recovery.anchor_checkpoint import apply_status, status_items
from auv_recovery.frontier_evidence import choose_frame
from auv_recovery.relay_prefix import UNKNOWN, frame_cost
from auv_recovery.surplus_checkpoint import SurplusCheckpoint

MODES = (
    "none",
    "fixed_rx3",
    "fixed_reserve",
    "fixed_reserve_end",
    "fixed_reserve6",
    "info_only",
    "asym_hold3",
    "asym_quantum",
    "asym_endgame",
    "asym_endgame_quant",
    "asym_endgame_commit",
)

STATIC_CONTROLS = (
    "none",
    "fixed_rx3",
    "fixed_reserve",
    "fixed_reserve_end",
    "fixed_reserve6",
    "info_only",
)

ASYM_CANDIDATES = (
    "info_only",
    "asym_hold3",
    "asym_quantum",
    "asym_endgame",
    "asym_endgame_quant",
    "asym_endgame_commit",
)


class AsymmetricReserve(SurplusCheckpoint):
    """Causal extension of SurplusCheckpoint testing Y-side RX/TX protection."""

    def __init__(self, g, inputs, seed, conditions, budget, mode="asym_endgame_commit"):
        if mode not in MODES:
            raise ValueError(f"Unsupported mode: {mode}")
        super().__init__(g, inputs, seed, conditions, budget)
        self.reserve_mode = mode
        self.endgame_flushed = False
        self.audit = dict(
            rx_paid=0,
            rx_skip_useless=0,
            rx_skip_reserve=0,
            emergency_tx=0,
            urgent_rf=0,
        )

    def rx_useful(self):
        """Return True iff an observed Y wake could still change status via X relay."""
        return any(
            self.obs["Y"][j] != 0 and self.states[3][i] == UNKNOWN
            for i, j in enumerate(self.hours[3])
        )

    def missing_y_unresolved(self):
        """Return True iff an observed wake has unknown Y and unknown X at Y."""
        return any(
            self.obs["Y"][j] == UNKNOWN and self.states[3][i] == UNKNOWN
            for i, j in enumerate(self.hours[3])
        )

    def has_unsent_positive(self, vals=None):
        """Return True iff Y holds an unreported local 1 or Y+ evidence bit."""
        vals = self.status() if vals is None else vals
        return any(v in (1, 2) and self.y_sent[i] == 3 for i, v in enumerate(vals))

    def _should_skip_rx(self, t, rem):
        m = self.reserve_mode
        if m in ("fixed_rx3", "fixed_reserve", "fixed_reserve_end"):
            return (rem <= 3, "rx_skip_reserve")
        if m == "fixed_reserve6":
            return (rem <= 6, "rx_skip_reserve")
        useless = not self.rx_useful()
        if m == "info_only":
            return (useless, "rx_skip_useless")
        if m == "asym_hold3":
            if useless:
                return (True, "rx_skip_useless")
            return (rem <= 3, "rx_skip_reserve")
        if m == "asym_quantum":
            if useless:
                return (True, "rx_skip_useless")
            return (rem <= 3 or (self.scarce(t) and rem % 3 == 0), "rx_skip_reserve")
        if m == "asym_endgame":
            if useless:
                return (True, "rx_skip_useless")
            skip = (rem <= 3) or (rem <= 9 and not self.missing_y_unresolved())
            return (skip, "rx_skip_reserve")
        # asym_endgame_quant / asym_endgame_commit
        if useless:
            return (True, "rx_skip_useless")
        skip = (
            (rem <= 3)
            or (rem <= 9 and not self.missing_y_unresolved())
            or (self.scarce(t) and rem % 3 == 0)
        )
        return (skip, "rx_skip_reserve")

    def relay_slot(self, t, edge, sample, routine=False):
        if edge != 2 or t >= 0:
            return super().relay_slot(t, edge, sample, routine)
        if self.reserve_mode == "none":
            prior = self.net.spent[3]
            res = super().relay_slot(t, edge, sample, routine)
            if self.net.spent[3] > prior:
                self.audit["rx_paid"] += 1
            return res
        self.observe(3, t)
        rem = self.g.battery - self.net.spent[3]
        skip, reason = self._should_skip_rx(t, rem)
        if skip:
            prior = self.net.spent[3]
            super().relay_slot(t, edge, -1.0, routine)
            if self.net.spent[3] > prior:
                assert self.net.spent[3] == prior + 1
                self.net.spent[3] = prior
                self.slept += 1
                self.audit[reason] += 1
            return None
        prior = self.net.spent[3]
        res = super().relay_slot(t, edge, sample, routine)
        if self.net.spent[3] > prior:
            self.audit["rx_paid"] += 1
        return res

    def emergency_flush(self, t, routine):
        """Send one minimal evidence frame on Y's last 3-unit frame quantum."""
        vals = self.status()
        if not self.has_unsent_positive(vals):
            return False
        rem = self.g.battery - self.net.spent[3]
        p_rem = self.g.battery - self.external[0]
        if rem < 3 or p_rem < 4:
            return False
        space = min(16, self.g.capacities[3]) - 8
        body, _ = choose_frame(vals, self.y_sent, space, False)
        if not body:
            return False
        updates = [
            (i, v)
            for i, v in status_items(body, self.max_slots)
            if v != 3 and self.y_sent[i] != v
        ]
        if not any(v in (1, 2) and self.y_sent[i] == 3 for i, v in updates):
            return False
        n = 8 + len(body)
        cost = frame_cost(n)
        if (
            self.net.spent[3] + cost > self.g.battery
            or self.net.stored[3] + n > self.net.config.storage
            or self.external[0] + 1 > self.g.battery
            or not self.pay(n, routine)
        ):
            return False
        self.net.spent[3] += cost
        self.net.peak[3] = max(self.net.peak[3], self.net.stored[3] + n)
        self.external[0] += 1
        for i, v in updates:
            apply_status(self.y_sent, i, v)
            apply_status(self.primary, i, v)
        self.rf_dirty, self.last_rf = True, t
        self.pending_rf = (body, True) if routine else None
        self.audit["emergency_tx"] += 1
        if self.reserve_mode == "asym_endgame_commit":
            self.endgame_flushed = True
        return True

    def transfer(self, t, background, routine):
        ok = super().transfer(t, background, routine)
        if ok or background:
            return ok
        m = self.reserve_mode
        if m in ("none", "fixed_rx3", "info_only"):
            return False
        rem = self.g.battery - self.net.spent[3]
        left = max(0, self.max_slots - len(self.hours[3]))
        if m == "fixed_reserve_end":
            if 3 <= rem < 6 and left <= 1:
                return self.emergency_flush(t, routine)
            return False
        if 3 <= rem < 6:
            return self.emergency_flush(t, routine)
        return False

    def radio(self, t):
        if self.reserve_mode == "asym_endgame_commit" and self.endgame_flushed and self.rf_dirty:
            has_uncommitted_pos = any(
                v in (1, 2) and self.rf_sent[i] != v for i, v in enumerate(self.primary)
            )
            if has_uncommitted_pos:
                orig_batch = self.rf_batch
                before = self.external[0]
                try:
                    self.rf_batch = 1
                    super().radio(t)
                finally:
                    self.rf_batch = orig_batch
                if self.external[0] > before:
                    self.audit["urgent_rf"] += 1
                if not self.rf_dirty:
                    self.endgame_flushed = False
                return
            if not self.rf_dirty:
                self.endgame_flushed = False
        return super().radio(t)
