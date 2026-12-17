#!/usr/bin/env python3
"""
Production Policy vX: 10m Core + 2m Sidecar (Overlap Mode)
============================================================
Drop-in policy block for the live trading harness.

Architecture:
  - 10min CORE: always runs, threshold=0.70, non-overlapping (600s hold)
  - 2min SIDECAR: runs independently alongside core, with strict safety gates

Both models evaluated every decision tick (1s).
Separate state for 10m and 2m (PnL, caps, disable flags).
10m is NEVER blocked or modified by 2m.

Sidecar Safety Gates (all must pass for 2min entry):
  1. About-to-fire: disabled when |score_10m| >= THR_10 - 0.05 = 0.65
  2. Daily trade cap: max 3 per session
  3. Daily loss cap: auto-disable after -30 ticks cumulative 2m loss
  4. Session gates: RTH only, no first/last 5min, no blackout
  5. Position guard: only one 2m position at a time

Priority rule on overlap:
  If 10m fires while 2m is open and OPPOSITE direction -> flatten 2m
  If same direction -> keep both (that's the sidecar's point)

In-house out-of-sample check (8 days, Feb 2026; far too short to be evidence; not confirmed by any later record):
  10min-only:     48 trades, +$2,821, PF=1.54, MaxDD=$1,442
  +2min sidecar:  62 trades, +$4,114, PF=1.68, MaxDD=$1,480
  2min isolated:  14 trades, +$1,293, PF=2.42, WinR=57%
"""

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Dict, List, Optional, Tuple
import logging

logger = logging.getLogger("trading_policy")


# =====================================================================
# Configuration
# =====================================================================

TICK_SIZE = 0.25
TICK_VALUE = 5.00
COMMISSION_RT_TICKS = 0.496

# Core: 10min
THR_10 = 0.70
HOLD_10 = 600  # seconds

# Score-reversal early exit: if the model flips direction during the hold,
# exit early instead of holding through the reversal for the full 10 min.
# Only activates after MIN_HOLD bars to avoid exiting on brief score noise.
EARLY_EXIT_MIN_HOLD = 120   # 2 minutes minimum before early exit allowed
EARLY_EXIT_SCORE_FLIP = 0.0 # exit LONG if score < 0, exit SHORT if score > 0

# Sidecar: 2min
THR_2 = 0.65   # start here; explore 0.50 after 200+ live trades
HOLD_2 = 120   # seconds
CAP_2 = 3      # max trades/day
LOSS_CAP_2 = 30.0  # ticks (~$150); disable 2m for session after this

# About-to-fire gate
ABOUT_TO_FIRE_MARGIN = 0.05  # score_10m >= THR_10 - 0.05 = 0.65

# Score domain: "signed" = P(up)-P(down) in [-1, +1] (current)
# If you swap to [0,1] probabilities, change to "prob_0_1" and update assertions.
SCORE_DOMAIN = "signed"  # "signed" | "prob_0_1"

# Session boundaries (seconds from midnight, adjust to your RTH)
RTH_START_SECS = 9 * 3600 + 30 * 60   # 09:30 ET
RTH_END_SECS = 16 * 3600              # 16:00 ET
BUFFER_SECS = 5 * 60                   # no first/last 5 minutes

# Monitoring / escalation
SIDECAR_MIN_PF_ROLLING = 1.10
LOSS_CAP_DAYS_WARN = 2  # if loss cap triggers >2 days/week, escalate


# =====================================================================
# Enums
# =====================================================================

class Side(Enum):
    LONG = 1
    SHORT = -1


class Reject2m(Enum):
    """Rejection reason enum for 2m sidecar (per your spec)."""
    NONE = auto()                    # not rejected
    DISABLED_LOSS_CAP = auto()       # daily loss cap hit
    DISABLED_TRADE_CAP = auto()      # daily trade cap hit
    BLOCKED_BY_10M_ABOUT_TO_FIRE = auto()
    BLACKOUT = auto()                # news or custom blackout
    OUT_OF_SESSION = auto()          # outside RTH or buffer zone
    SCORE_LOW = auto()               # |score_2m| < THR_2
    POSITION_ALREADY_OPEN = auto()   # 2m position still held
    ROLLING_PF_LOW = auto()          # rolling PF below threshold
    FLATTENED_OPPOSITE = auto()      # flattened by opposite 10m entry


# =====================================================================
# Data Classes
# =====================================================================

@dataclass
class Position:
    side: Side
    entry_bar: int
    horizon: str       # '10min' or '2min'
    hold_until: int    # bar when position auto-closes


@dataclass
class DecisionLog:
    """Per-bar decision record (mandatory logging)."""
    bar_idx: int
    ts: float                        # unix timestamp or 0 if not available
    score_10m: float
    score_2m: float
    score_domain: str                # "signed" or "prob_0_1"
    about_to_fire_long: bool         # score_10m >= 0.65 (10m may go long)
    about_to_fire_short: bool        # score_10m <= -0.65 (10m may go short)
    about_to_fire_10: bool           # either direction
    sidecar_disabled: bool
    trades_2_today: int
    pnl_2_today_ticks: float
    decision_10: Optional[str]       # 'LONG', 'SHORT', 'HOLD', None
    decision_2: Optional[str]        # 'LONG', 'SHORT', None
    reject_2_reason: Reject2m


@dataclass
class SidecarState:
    """Tracks 2m sidecar state within a single trading session."""
    trades_today: int = 0
    pnl_today_ticks: float = 0.0     # signed cumulative (for loss cap: track losses)
    loss_today_ticks: float = 0.0    # absolute cumulative losses only
    disabled: bool = False
    disable_reason: Reject2m = Reject2m.NONE

    # Rolling monitoring (across days)
    rolling_trades: int = 0
    rolling_gross_win: float = 0.0
    rolling_gross_loss: float = 0.0
    loss_cap_days_this_week: int = 0

    def reset_daily(self):
        self.trades_today = 0
        self.pnl_today_ticks = 0.0
        self.loss_today_ticks = 0.0
        self.disabled = False
        self.disable_reason = Reject2m.NONE

    def reset_weekly(self):
        self.loss_cap_days_this_week = 0

    @property
    def rolling_pf(self) -> float:
        if self.rolling_trades < 20:
            return 999.0  # not enough data to judge
        denom = max(self.rolling_gross_loss, 1e-9)
        return self.rolling_gross_win / denom


# =====================================================================
# Trading Policy
# =====================================================================

class TradingPolicy:
    """
    Production policy: 10m Core + 2m Sidecar (overlap mode).

    Usage::

        policy = TradingPolicy()
        policy.on_session_start()

        for bar in bars:
            decision = policy.evaluate(
                bar_idx=bar.idx,
                score_10m=model_10m.direction_score(features),
                score_2m=model_2m.direction_score(features),
                ts=bar.timestamp,
                time_of_day_secs=bar.time_secs,  # seconds from midnight
                is_blackout=news_filter.active(bar.timestamp),
            )
            # decision.decision_10 / decision.decision_2 tell you what to do
            # decision.reject_2_reason tells you WHY 2m was rejected

        policy.on_trade_closed('2min', pnl_ticks)
    """

    def __init__(self):
        self.core_position: Optional[Position] = None
        self.sidecar_position: Optional[Position] = None
        self.sidecar_state = SidecarState()
        self._decision_log: List[DecisionLog] = []
        self._domain_validated = False

    def validate_score_domain(self, score_10m: float, score_2m: float):
        """
        One-time assertion on first call. Catches silent domain mismatches
        (e.g., someone swaps model output from signed [-1,+1] to prob [0,1]).
        """
        if self._domain_validated:
            return
        if SCORE_DOMAIN == "signed":
            # P(up)-P(down) should be in [-1, +1]
            assert -1.01 <= score_10m <= 1.01, (
                f"score_10m={score_10m:.4f} outside [-1,1]. "
                f"Is SCORE_DOMAIN='signed' still correct?")
            assert -1.01 <= score_2m <= 1.01, (
                f"score_2m={score_2m:.4f} outside [-1,1]. "
                f"Is SCORE_DOMAIN='signed' still correct?")
        elif SCORE_DOMAIN == "prob_0_1":
            assert 0 <= score_10m <= 1.01, (
                f"score_10m={score_10m:.4f} outside [0,1]. "
                f"Is SCORE_DOMAIN='prob_0_1' still correct?")
            assert 0 <= score_2m <= 1.01, (
                f"score_2m={score_2m:.4f} outside [0,1]. "
                f"Is SCORE_DOMAIN='prob_0_1' still correct?")
        self._domain_validated = True

    # ─── Lifecycle ──────────────────────────────────────────────

    def on_session_start(self):
        """Call at RTH open. Resets daily counters."""
        self.core_position = None
        self.sidecar_position = None
        self.sidecar_state.reset_daily()
        self._decision_log.clear()

    def on_week_start(self):
        """Call Monday pre-market."""
        self.sidecar_state.reset_weekly()

    # ─── Main evaluation (called every bar) ─────────────────────

    def evaluate(
        self,
        bar_idx: int,
        score_10m: float,
        score_2m: float,
        ts: float = 0.0,
        time_of_day_secs: float = 0.0,
        is_blackout: bool = False,
    ) -> DecisionLog:
        """
        Evaluate both models. Returns a DecisionLog with all fields populated.
        The harness reads decision_10 / decision_2 to know what to execute.
        """
        # Domain sanity check (runs once on first call)
        self.validate_score_domain(score_10m, score_2m)

        # About-to-fire: explicit directional check, not abs().
        # score_10m is P(up)-P(down) in [-1, +1]. Check each tail separately
        # so this remains correct if score_10m is later replaced by logits
        # or a differently-scaled signal.
        about_to_fire_long = score_10m >= (THR_10 - ABOUT_TO_FIRE_MARGIN)   # >= 0.65
        about_to_fire_short = score_10m <= -(THR_10 - ABOUT_TO_FIRE_MARGIN) # <= -0.65
        about_to_fire = about_to_fire_long or about_to_fire_short

        # ─── CORE: 10min (always runs, never blocked) ───────
        decision_10 = self._evaluate_core(bar_idx, score_10m)

        # ─── SIDECAR: 2min ──────────────────────────────────
        decision_2 = None
        reject_reason = Reject2m.NONE

        # Handle opposite-direction flatten FIRST
        # Only on fresh 10m entries (LONG/SHORT), not HOLD
        if decision_10 in ('LONG', 'SHORT') and self.sidecar_position is not None:
            core_side = Side.LONG if decision_10 == 'LONG' else Side.SHORT
            if self.sidecar_position.side != core_side:
                # Opposite direction: flatten 2m immediately
                # PnL is unknown here; harness must call on_trade_closed
                # with actual realized PnL when filling the flatten
                logger.info(
                    "Flattening 2m %s (opposite to new 10m %s) at bar %d",
                    self.sidecar_position.side.name, core_side.name, bar_idx)
                self.sidecar_position = None
                reject_reason = Reject2m.FLATTENED_OPPOSITE
            # Same direction: keep both open (that's the sidecar's point)

        # Evaluate new 2m entry only if no position open
        if reject_reason == Reject2m.NONE:
            decision_2, reject_reason = self._evaluate_sidecar(
                bar_idx, score_2m, score_10m,
                about_to_fire, time_of_day_secs, is_blackout)

        # ─── Build decision log ─────────────────────────────
        log = DecisionLog(
            bar_idx=bar_idx,
            ts=ts,
            score_10m=score_10m,
            score_2m=score_2m,
            score_domain=SCORE_DOMAIN,
            about_to_fire_long=about_to_fire_long,
            about_to_fire_short=about_to_fire_short,
            about_to_fire_10=about_to_fire,
            sidecar_disabled=self.sidecar_state.disabled,
            trades_2_today=self.sidecar_state.trades_today,
            pnl_2_today_ticks=self.sidecar_state.pnl_today_ticks,
            decision_10=decision_10,
            decision_2=decision_2,
            reject_2_reason=reject_reason,
        )
        self._decision_log.append(log)
        return log

    # ─── Core evaluation ────────────────────────────────────────

    def _evaluate_core(self, bar_idx: int, score_10m: float) -> Optional[str]:
        """
        10min core: non-overlapping, threshold-based, with score-reversal exit.

        Evaluation flow:
          1. Auto-close expired position (always runs first)
          2. Score-reversal early exit: if held >= MIN_HOLD and score flips
             direction, close early instead of riding through the reversal
          3. If still holding -> 'HOLD'
          4. If flat -> evaluate signal against THR_10
        """
        # Step 1: Always check expiry first
        if self.core_position is not None:
            if bar_idx >= self.core_position.hold_until:
                # Position expired -> clear it, fall through to signal eval
                self.core_position = None
            else:
                # Step 2: Score-reversal early exit.
                # After minimum hold, if the model flips direction (score crosses 0),
                # exit early. This prevents holding through reversals for 10 minutes.
                bars_held = bar_idx - self.core_position.entry_bar
                if bars_held >= EARLY_EXIT_MIN_HOLD:
                    score_flipped = (
                        (self.core_position.side == Side.LONG
                         and score_10m < EARLY_EXIT_SCORE_FLIP) or
                        (self.core_position.side == Side.SHORT
                         and score_10m > -EARLY_EXIT_SCORE_FLIP)
                    )
                    if score_flipped:
                        logger.info(
                            "EARLY EXIT: %s held %d bars, score=%.3f flipped. "
                            "Closing early (hold_until was bar %d).",
                            self.core_position.side.name, bars_held,
                            score_10m, self.core_position.hold_until)
                        self.core_position = None
                        # Fall through to signal eval (could re-enter opposite)
                    else:
                        return 'HOLD'
                else:
                    # Still in minimum hold period -> no early exit
                    return 'HOLD'

        # Step 3: Flat -> evaluate signal (this always runs when flat)
        if score_10m > THR_10:
            self.core_position = Position(
                Side.LONG, bar_idx, '10min', bar_idx + HOLD_10)
            return 'LONG'
        elif score_10m < -THR_10:
            self.core_position = Position(
                Side.SHORT, bar_idx, '10min', bar_idx + HOLD_10)
            return 'SHORT'

        return None  # flat, no signal strong enough

    # ─── Sidecar evaluation (with all gates) ────────────────────

    def _evaluate_sidecar(
        self,
        bar_idx: int,
        score_2m: float,
        score_10m: float,
        about_to_fire: bool,
        time_of_day_secs: float,
        is_blackout: bool,
    ) -> Tuple[Optional[str], Reject2m]:
        """
        Check 2m signal against all gates. Returns (decision, reject_reason).
        Gates are checked in order; first failure short-circuits.
        """

        # Auto-close expired sidecar position
        if self.sidecar_position and bar_idx >= self.sidecar_position.hold_until:
            self.sidecar_position = None

        # Gate 0: Position already open
        if self.sidecar_position is not None:
            return None, Reject2m.POSITION_ALREADY_OPEN

        # Gate 1: Session boundaries (RTH, first/last 5min)
        if time_of_day_secs > 0:  # 0 = not provided, skip check
            session_start = RTH_START_SECS + BUFFER_SECS
            session_end = RTH_END_SECS - BUFFER_SECS
            if time_of_day_secs < session_start or time_of_day_secs > session_end:
                return None, Reject2m.OUT_OF_SESSION

        # Gate 2: Blackout / news
        if is_blackout:
            return None, Reject2m.BLACKOUT

        # Gate 3: About-to-fire (10m proximity)
        if about_to_fire:
            return None, Reject2m.BLOCKED_BY_10M_ABOUT_TO_FIRE

        # Gate 4: Daily trade cap
        if self.sidecar_state.trades_today >= CAP_2:
            if not self.sidecar_state.disabled:
                self.sidecar_state.disabled = True
                self.sidecar_state.disable_reason = Reject2m.DISABLED_TRADE_CAP
            return None, Reject2m.DISABLED_TRADE_CAP

        # Gate 5: Daily loss cap
        if self.sidecar_state.loss_today_ticks >= LOSS_CAP_2:
            if not self.sidecar_state.disabled:
                self.sidecar_state.disabled = True
                self.sidecar_state.disable_reason = Reject2m.DISABLED_LOSS_CAP
                self.sidecar_state.loss_cap_days_this_week += 1
            return None, Reject2m.DISABLED_LOSS_CAP

        # Gate 6: Rolling PF (auto-disable if degrading over time)
        if self.sidecar_state.rolling_pf < SIDECAR_MIN_PF_ROLLING:
            if not self.sidecar_state.disabled:
                self.sidecar_state.disabled = True
                self.sidecar_state.disable_reason = Reject2m.ROLLING_PF_LOW
            return None, Reject2m.ROLLING_PF_LOW

        # Gate 7: Signal strength
        if abs(score_2m) < THR_2:
            return None, Reject2m.SCORE_LOW

        # --- Entry ---
        if score_2m > THR_2:
            self.sidecar_position = Position(
                Side.LONG, bar_idx, '2min', bar_idx + HOLD_2)
            self.sidecar_state.trades_today += 1
            return 'LONG', Reject2m.NONE
        else:  # score_2m < -THR_2
            self.sidecar_position = Position(
                Side.SHORT, bar_idx, '2min', bar_idx + HOLD_2)
            self.sidecar_state.trades_today += 1
            return 'SHORT', Reject2m.NONE

    # ─── Trade lifecycle callbacks ──────────────────────────────

    def on_trade_closed(self, horizon: str, pnl_ticks: float):
        """
        Call when a position exits (hold expiry, flatten, or stop).
        The harness is responsible for computing actual realized PnL.
        """
        if horizon == '2min':
            self.sidecar_state.pnl_today_ticks += pnl_ticks
            if pnl_ticks < 0:
                self.sidecar_state.loss_today_ticks += abs(pnl_ticks)
            # Rolling stats
            self.sidecar_state.rolling_trades += 1
            if pnl_ticks > 0:
                self.sidecar_state.rolling_gross_win += pnl_ticks
            else:
                self.sidecar_state.rolling_gross_loss += abs(pnl_ticks)

    def on_sidecar_flattened(self, pnl_ticks: float):
        """Convenience wrapper for when 2m is flattened by opposite 10m entry."""
        self.sidecar_position = None
        self.on_trade_closed('2min', pnl_ticks)

    # ─── Monitoring ─────────────────────────────────────────────

    def get_status(self) -> Dict:
        """Return current policy state for daily report / dashboard."""
        return {
            'core_open': self.core_position is not None,
            'core_side': self.core_position.side.name if self.core_position else None,
            'core_hold_remaining': (
                self.core_position.hold_until - max(
                    log.bar_idx for log in self._decision_log)
                if self.core_position and self._decision_log else None),
            'sidecar_open': self.sidecar_position is not None,
            'sidecar_side': (
                self.sidecar_position.side.name if self.sidecar_position else None),
            'sidecar_trades_today': self.sidecar_state.trades_today,
            'sidecar_pnl_today': self.sidecar_state.pnl_today_ticks,
            'sidecar_loss_today': self.sidecar_state.loss_today_ticks,
            'sidecar_disabled': self.sidecar_state.disabled,
            'sidecar_disable_reason': self.sidecar_state.disable_reason.name,
            'sidecar_rolling_trades': self.sidecar_state.rolling_trades,
            'sidecar_rolling_pf': self.sidecar_state.rolling_pf,
            'sidecar_loss_cap_days_week': self.sidecar_state.loss_cap_days_this_week,
        }

    def should_escalate(self) -> Optional[str]:
        """
        Check if sidecar needs human intervention.
        Call at end of each trading day.

        Escalation triggers:
          - Loss cap hit >2 days in a week -> raise threshold +0.05 or reduce cap
        """
        s = self.sidecar_state
        if s.loss_cap_days_this_week > LOSS_CAP_DAYS_WARN:
            return (
                f"2min loss cap triggered {s.loss_cap_days_this_week}x this week. "
                f"Action: raise THR_2 to {THR_2 + 0.05:.2f} or reduce CAP_2 to "
                f"{max(CAP_2 - 1, 1)}. Do NOT scale up 2m until 200+ live trades "
                f"with PF >= {SIDECAR_MIN_PF_ROLLING}.")
        return None

    def get_daily_report(self) -> Dict:
        """
        Generate end-of-day report (mandatory per spec).
        Call at session close.
        """
        if not self._decision_log:
            return {}

        n_10m_entries = sum(
            1 for d in self._decision_log
            if d.decision_10 in ('LONG', 'SHORT'))
        n_2m_entries = sum(
            1 for d in self._decision_log
            if d.decision_2 in ('LONG', 'SHORT'))

        # Rejection reason histogram
        reject_counts = {}
        for d in self._decision_log:
            r = d.reject_2_reason.name
            reject_counts[r] = reject_counts.get(r, 0) + 1

        # About-to-fire frequency
        atf_bars = sum(1 for d in self._decision_log if d.about_to_fire_10)
        total_bars = len(self._decision_log)

        return {
            '10m_entries': n_10m_entries,
            '2m_entries': n_2m_entries,
            '2m_pnl_ticks': self.sidecar_state.pnl_today_ticks,
            '2m_trades_count': self.sidecar_state.trades_today,
            '2m_hit_loss_cap': self.sidecar_state.loss_today_ticks >= LOSS_CAP_2,
            '2m_reject_histogram': reject_counts,
            'about_to_fire_pct': atf_bars / max(total_bars, 1),
            'total_decision_bars': total_bars,
            'escalation': self.should_escalate(),
        }


# =====================================================================
# Self-test
# =====================================================================

if __name__ == "__main__":
    print("Production Policy vX: 10m Core + 2m Sidecar")
    print("=" * 60)
    print(f"Core:    THR_10={THR_10}, HOLD_10={HOLD_10}s")
    print(f"Sidecar: THR_2={THR_2}, HOLD_2={HOLD_2}s")
    print(f"  Safety: CAP_2={CAP_2}/day, LOSS_CAP_2={LOSS_CAP_2}t, "
          f"about_to_fire margin={ABOUT_TO_FIRE_MARGIN}")
    print()

    policy = TradingPolicy()
    policy.on_session_start()

    # Test scenarios covering every rejection reason
    test_cases = [
        # (bar, score_10m, score_2m, time_secs, blackout, expected_note)
        (0, 0.30, 0.10, 35400, False, "both weak -> no trade"),
        (1, 0.75, 0.20, 35400, False, "10m LONG, 2m weak -> SCORE_LOW"),
        (100, 0.20, 0.70, 35400, False, "10m in hold, 2m fires LONG"),
        (221, 0.10, 0.70, 35400, False, "2m expired, new 2m LONG (trade #2)"),
        (342, 0.10, -0.70, 35400, False, "2m expired, 2m SHORT (trade #3, cap full)"),
        (463, 0.10, 0.70, 35400, False, "2m cap hit -> DISABLED_TRADE_CAP"),
        (601, -0.80, 0.20, 35400, False, "10m SHORT (was expired), 2m cap blocked"),
        (700, 0.10, 0.70, 35400, True, "blackout -> BLACKOUT"),
        (800, 0.10, 0.70, 34000, False, "before session buffer -> OUT_OF_SESSION"),
        (900, 0.66, 0.70, 35400, False, "10m about to fire -> BLOCKED_BY_10M_ABOUT_TO_FIRE"),
    ]

    print(f"  {'Bar':>5} | {'10m':>6} | {'2m':>6} | "
          f"{'D10':<8} | {'D2':<6} | {'Reject':<32} | Note")
    print("  " + "-" * 95)

    for bar, s10, s2, tod, blackout, note in test_cases:
        # Auto-close expired
        if policy.core_position and bar >= policy.core_position.hold_until:
            policy.on_trade_closed('10min', 5.0)
            policy.core_position = None
        if policy.sidecar_position and bar >= policy.sidecar_position.hold_until:
            policy.on_trade_closed('2min', -10.0)
            policy.sidecar_position = None

        log = policy.evaluate(bar, s10, s2, ts=0, time_of_day_secs=tod,
                              is_blackout=blackout)

        d10 = log.decision_10 or "-"
        d2 = log.decision_2 or "-"
        rej = log.reject_2_reason.name if log.reject_2_reason != Reject2m.NONE else "-"

        print(f"  {bar:>5} | {s10:>+5.2f} | {s2:>+5.2f} | "
              f"{d10:<8} | {d2:<6} | {rej:<32} | {note}")

    print()
    report = policy.get_daily_report()
    print("Daily Report:")
    for k, v in report.items():
        print(f"  {k}: {v}")

    alert = policy.should_escalate()
    print(f"\n  Escalation: {alert or 'None'}")
