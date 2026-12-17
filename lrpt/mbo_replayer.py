"""
Day 1: MBO Replayer — WorldState reconstruction from CME MBOFD

Reconstructs full order book state W(t) from raw NQ MBO messages at
configurable snapshot intervals (default 100ms). Provides:
  - MBOOrderBook: order-level book maintenance
  - WorldState: point-in-time market state snapshot
  - MBOReplayer: streaming replay from csv.zst files with parquet caching
"""
from __future__ import annotations

import gc
from dataclasses import dataclass, field
from datetime import datetime, time, timezone
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np
import pandas as pd
try:
    from sortedcontainers import SortedDict
except ImportError:
    SortedDict = None  # deferred: only needed for MBOOrderBook replay

# ---------------------------------------------------------------------------
# Constants (aligned with mbo_step1_features.py)
# ---------------------------------------------------------------------------
PRICE_SCALE = 1_000_000_000
TICK = 0.25
NS_1S = 1_000_000_000
NS_100MS = 100_000_000
UTC_OFFSET_S = 5 * 3600  # EST = UTC-5 (January)

RTH_START = time(9, 30)
RTH_END = time(16, 0)

SESSIONS = [
    ("open_15", time(9, 30), time(9, 45)),
    ("morning", time(9, 45), time(11, 30)),
    ("midday", time(11, 30), time(14, 0)),
    ("afternoon", time(14, 0), time(15, 45)),
    ("close_15", time(15, 45), time(16, 0)),
]

MBO_USECOLS = ["ts_event", "action", "side", "size", "order_id", "price"]


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------
@dataclass
class NQContractSpec:
    """NQ E-mini contract specification."""
    tick_size: float = 0.25
    tick_value: float = 5.00
    point_value: float = 20.00
    price_scale: int = PRICE_SCALE
    symbol: str = "NQ"
    commission_per_side: float = 1.24


@dataclass
class BookLevel:
    """Single price level in order book."""
    price: float
    size: int
    order_count: int
    order_ids: set = field(default_factory=set)


@dataclass
class WorldState:
    """Complete market state at time t."""
    timestamp_ns: int
    # Top-of-book
    best_bid: float
    best_ask: float
    mid: float
    spread_ticks: float
    # Depth arrays (up to 10 levels)
    bid_prices: np.ndarray    # (10,) descending
    bid_sizes: np.ndarray     # (10,)
    ask_prices: np.ndarray    # (10,) ascending
    ask_sizes: np.ndarray     # (10,)
    # Aggregates
    bid_depth_5: int
    ask_depth_5: int
    bid_depth_10: int
    ask_depth_10: int
    obi_l1: float
    obi_l5: float
    # Trade flow
    last_trade_price: float
    last_trade_side: str
    last_trade_size: int
    cum_buy_volume: int
    cum_sell_volume: int
    # Activity counters (running, windowed externally)
    n_adds: int
    n_cancels: int
    n_trades: int
    n_modifies: int


# ---------------------------------------------------------------------------
# MBO Order Book
# ---------------------------------------------------------------------------
class MBOOrderBook:
    """
    Full-depth order book reconstructed from MBO messages.
    Maintains order_id -> (price, size, side) mapping.
    Uses SortedDict for price levels (negative keys for bids = descending).
    """

    def __init__(self, spec: NQContractSpec):
        if SortedDict is None:
            raise ImportError(
                "sortedcontainers is required for MBOOrderBook. "
                "Install via: pip install sortedcontainers"
            )
        self.spec = spec
        # order_id -> (price_float, size, side)
        self.orders: Dict[int, Tuple[float, int, str]] = {}
        # Bid levels: key = -price (so SortedDict gives descending price order)
        self._bid_levels: SortedDict = SortedDict()
        # Ask levels: key = price (ascending order)
        self._ask_levels: SortedDict = SortedDict()
        # Trade flow counters
        self.last_trade_price: float = 0.0
        self.last_trade_side: str = ""
        self.last_trade_size: int = 0
        self.cum_buy_volume: int = 0
        self.cum_sell_volume: int = 0
        # Activity counters (reset per snapshot window)
        self.n_adds: int = 0
        self.n_cancels: int = 0
        self.n_trades: int = 0
        self.n_modifies: int = 0

    def process_message(
        self, action: str, order_id: int, side: str,
        price_raw: int, size: int
    ) -> None:
        """Process single MBO message and update book state."""
        price = price_raw / self.spec.price_scale

        if action == "A":  # Add
            self._add_order(order_id, price, size, side)
            self.n_adds += 1

        elif action == "C":  # Cancel
            self._cancel_order(order_id)
            self.n_cancels += 1

        elif action == "M":  # Modify
            self._modify_order(order_id, price, size)
            self.n_modifies += 1

        elif action in ("T", "F"):  # Trade / Fill
            self._trade_order(order_id, size, side, price)
            self.n_trades += 1

        elif action == "R":  # Reset
            self.reset()

    def _add_order(self, order_id: int, price: float, size: int, side: str) -> None:
        if order_id in self.orders:
            # Duplicate add — remove old first
            self._remove_order_from_book(order_id)
        self.orders[order_id] = (price, size, side)
        levels = self._bid_levels if side == "B" else self._ask_levels
        key = -price if side == "B" else price
        if key not in levels:
            levels[key] = BookLevel(price=price, size=0, order_count=0, order_ids=set())
        lvl = levels[key]
        lvl.size += size
        lvl.order_count += 1
        lvl.order_ids.add(order_id)

    def _cancel_order(self, order_id: int) -> None:
        self._remove_order_from_book(order_id)

    def _modify_order(self, order_id: int, new_price: float, new_size: int) -> None:
        if order_id in self.orders:
            old_price, old_size, side = self.orders[order_id]
            self._remove_order_from_book(order_id)
            self._add_order(order_id, new_price, new_size, side)

    def _trade_order(self, order_id: int, trade_size: int, side: str, price: float) -> None:
        self.last_trade_price = price
        self.last_trade_side = side
        self.last_trade_size = trade_size
        # side in MBO trade = aggressor side
        if side == "B":
            self.cum_buy_volume += trade_size
        else:
            self.cum_sell_volume += trade_size

        if order_id in self.orders:
            old_price, old_size, old_side = self.orders[order_id]
            remaining = old_size - trade_size
            if remaining <= 0:
                self._remove_order_from_book(order_id)
            else:
                levels = self._bid_levels if old_side == "B" else self._ask_levels
                key = -old_price if old_side == "B" else old_price
                if key in levels:
                    levels[key].size -= trade_size
                    if levels[key].size <= 0:
                        levels[key].size = 0
                self.orders[order_id] = (old_price, remaining, old_side)

    def _remove_order_from_book(self, order_id: int) -> None:
        if order_id not in self.orders:
            return
        price, size, side = self.orders.pop(order_id)
        levels = self._bid_levels if side == "B" else self._ask_levels
        key = -price if side == "B" else price
        if key in levels:
            lvl = levels[key]
            lvl.size -= size
            lvl.order_count -= 1
            lvl.order_ids.discard(order_id)
            if lvl.size <= 0 or lvl.order_count <= 0:
                del levels[key]

    def snapshot(self, ts_ns: int, depth: int = 10) -> WorldState:
        """Take a point-in-time snapshot of the book."""
        bid_prices = np.zeros(depth)
        bid_sizes = np.zeros(depth, dtype=np.int64)
        ask_prices = np.zeros(depth)
        ask_sizes = np.zeros(depth, dtype=np.int64)

        # Bids (sorted descending via negative keys in SortedDict)
        for i, key in enumerate(self._bid_levels.keys()):
            if i >= depth:
                break
            lvl = self._bid_levels[key]
            bid_prices[i] = lvl.price
            bid_sizes[i] = max(lvl.size, 0)

        # Asks (sorted ascending)
        for i, key in enumerate(self._ask_levels.keys()):
            if i >= depth:
                break
            lvl = self._ask_levels[key]
            ask_prices[i] = lvl.price
            ask_sizes[i] = max(lvl.size, 0)

        best_bid = bid_prices[0] if bid_sizes[0] > 0 else 0.0
        best_ask = ask_prices[0] if ask_sizes[0] > 0 else 0.0
        mid = (best_bid + best_ask) / 2.0 if (best_bid > 0 and best_ask > 0) else 0.0
        spread_ticks = round((best_ask - best_bid) / TICK) if (best_bid > 0 and best_ask > 0) else 0.0

        bid_depth_5 = int(bid_sizes[:5].sum())
        ask_depth_5 = int(ask_sizes[:5].sum())
        bid_depth_10 = int(bid_sizes[:10].sum())
        ask_depth_10 = int(ask_sizes[:10].sum())

        total_l1 = bid_sizes[0] + ask_sizes[0]
        obi_l1 = float((bid_sizes[0] - ask_sizes[0]) / total_l1) if total_l1 > 0 else 0.0

        total_l5 = bid_depth_5 + ask_depth_5
        obi_l5 = float((bid_depth_5 - ask_depth_5) / total_l5) if total_l5 > 0 else 0.0

        ws = WorldState(
            timestamp_ns=ts_ns,
            best_bid=best_bid,
            best_ask=best_ask,
            mid=mid,
            spread_ticks=spread_ticks,
            bid_prices=bid_prices,
            bid_sizes=bid_sizes,
            ask_prices=ask_prices,
            ask_sizes=ask_sizes,
            bid_depth_5=bid_depth_5,
            ask_depth_5=ask_depth_5,
            bid_depth_10=bid_depth_10,
            ask_depth_10=ask_depth_10,
            obi_l1=obi_l1,
            obi_l5=obi_l5,
            last_trade_price=self.last_trade_price,
            last_trade_side=self.last_trade_side,
            last_trade_size=self.last_trade_size,
            cum_buy_volume=self.cum_buy_volume,
            cum_sell_volume=self.cum_sell_volume,
            n_adds=self.n_adds,
            n_cancels=self.n_cancels,
            n_trades=self.n_trades,
            n_modifies=self.n_modifies,
        )
        # Reset per-window counters
        self.n_adds = 0
        self.n_cancels = 0
        self.n_trades = 0
        self.n_modifies = 0
        return ws

    def reset(self) -> None:
        """Clear all state (on 'R' action or new session)."""
        self.orders.clear()
        self._bid_levels.clear()
        self._ask_levels.clear()
        self.last_trade_price = 0.0
        self.last_trade_side = ""
        self.last_trade_size = 0
        self.cum_buy_volume = 0
        self.cum_sell_volume = 0
        self.n_adds = 0
        self.n_cancels = 0
        self.n_trades = 0
        self.n_modifies = 0


# ---------------------------------------------------------------------------
# Feature extraction from WorldState
# ---------------------------------------------------------------------------
def get_feature_vector(ws: WorldState) -> np.ndarray:
    """
    Extract ~500-dim feature vector from WorldState for teacher model input.

    Layout:
      [0:10]   bid_prices (10 levels, normalized by mid)
      [10:20]  bid_sizes  (10 levels)
      [20:30]  ask_prices (10 levels, normalized by mid)
      [30:40]  ask_sizes  (10 levels)
      [40:50]  bid_sizes / total_at_level (proportion) per level
      [50:60]  ask_sizes / total_at_level (proportion) per level
      [60:80]  price diffs between consecutive levels (bid and ask)
      [80:90]  cumulative bid depth up to level i
      [90:100] cumulative ask depth up to level i
      [100:120] cross-level features (bid_size_i * ask_size_i, etc.)
      [120:130] scalar features (mid, spread, obi_l1, obi_l5, etc.)
      [130:500] reserved / padded with zeros for future features
    """
    features = np.zeros(500, dtype=np.float32)
    mid = ws.mid if ws.mid > 0 else 1.0

    # Bid/ask prices normalized by mid
    features[0:10] = (ws.bid_prices - mid) / (TICK * 10)
    features[10:20] = ws.bid_sizes / 100.0  # normalize by typical depth
    features[20:30] = (ws.ask_prices - mid) / (TICK * 10)
    features[30:40] = ws.ask_sizes / 100.0

    # Proportional sizes
    for i in range(10):
        total = ws.bid_sizes[i] + ws.ask_sizes[i]
        if total > 0:
            features[40 + i] = ws.bid_sizes[i] / total
            features[50 + i] = ws.ask_sizes[i] / total

    # Price diffs between consecutive levels
    for i in range(9):
        features[60 + i] = (ws.bid_prices[i] - ws.bid_prices[i + 1]) / TICK if ws.bid_prices[i + 1] > 0 else 0
        features[69 + i] = (ws.ask_prices[i + 1] - ws.ask_prices[i]) / TICK if ws.ask_prices[i] > 0 else 0

    # Padding 78-79
    features[78:80] = 0

    # Cumulative depth
    features[80:90] = np.cumsum(ws.bid_sizes) / 500.0
    features[90:100] = np.cumsum(ws.ask_sizes) / 500.0

    # Cross-level products
    for i in range(10):
        features[100 + i] = (ws.bid_sizes[i] * ws.ask_sizes[i]) / 10000.0
        features[110 + i] = (ws.bid_sizes[i] - ws.ask_sizes[i]) / max(ws.bid_sizes[i] + ws.ask_sizes[i], 1)

    # Scalar features
    features[120] = ws.mid / 20000.0  # normalize NQ price (~20000)
    features[121] = ws.spread_ticks / 5.0
    features[122] = ws.obi_l1
    features[123] = ws.obi_l5
    features[124] = ws.bid_depth_5 / 500.0
    features[125] = ws.ask_depth_5 / 500.0
    features[126] = ws.bid_depth_10 / 1000.0
    features[127] = ws.ask_depth_10 / 1000.0
    total_vol = ws.cum_buy_volume + ws.cum_sell_volume
    features[128] = (ws.cum_buy_volume - ws.cum_sell_volume) / max(total_vol, 1)
    features[129] = ws.last_trade_size / 50.0

    # Activity features
    features[130] = ws.n_adds / 100.0
    features[131] = ws.n_cancels / 100.0
    features[132] = ws.n_trades / 20.0
    features[133] = ws.n_modifies / 50.0
    features[134] = ws.n_cancels / max(ws.n_adds + 1, 1)  # cancel rate
    features[135] = 1.0 if ws.last_trade_side == "B" else (-1.0 if ws.last_trade_side == "A" else 0.0)

    return features


# ---------------------------------------------------------------------------
# RTH helpers (from mbo_step1_features.py)
# ---------------------------------------------------------------------------
def rth_bounds_ns(date_str: str) -> Tuple[int, int]:
    """Return (rth_start_ns, rth_end_ns) in UTC nanoseconds."""
    y, m, d = int(date_str[:4]), int(date_str[4:6]), int(date_str[6:8])
    start = datetime(y, m, d, 14, 30, tzinfo=timezone.utc)  # 09:30 ET
    end = datetime(y, m, d, 21, 0, tzinfo=timezone.utc)      # 16:00 ET
    return int(start.timestamp() * 1e9), int(end.timestamp() * 1e9)


def session_label(ts_ns: int) -> str:
    """Map a single nanosecond UTC timestamp to session name."""
    sec_of_day_utc = (ts_ns // NS_1S) % 86400
    total_min_et = (sec_of_day_utc - UTC_OFFSET_S) // 60
    for name, s, e in SESSIONS:
        s_min = s.hour * 60 + s.minute
        e_min = e.hour * 60 + e.minute
        if s_min <= total_min_et < e_min:
            return name
    return ""


# ---------------------------------------------------------------------------
# MBO Replayer
# ---------------------------------------------------------------------------
class MBOReplayer:
    """
    Replays MBO messages from disk, reconstructing WorldState at configurable intervals.

    Usage:
        replayer = MBOReplayer(
            spec=NQContractSpec(),
            mbo_dir=Path("data/GLBX-20260203-8KFXHVTTY6"),
            snap_interval_ns=NS_100MS,
        )
        for ws in replayer.replay_day("20260106"):
            features = get_feature_vector(ws)
            ...
    """

    def __init__(
        self,
        spec: NQContractSpec,
        mbo_dir: Path,
        mbp_dir: Optional[Path] = None,
        snap_interval_ns: int = NS_100MS,
        rth_only: bool = True,
    ):
        self.spec = spec
        self.mbo_dir = Path(mbo_dir)
        self.mbp_dir = Path(mbp_dir) if mbp_dir else None
        self.snap_interval_ns = snap_interval_ns
        self.rth_only = rth_only
        self.book = MBOOrderBook(spec)

    def _find_mbo_file(self, date_str: str) -> Optional[Path]:
        """Find MBO csv.zst file for a given date."""
        for f in self.mbo_dir.glob("*.mbo.csv.zst"):
            if date_str in f.name:
                return f
        # Also try uncompressed
        for f in self.mbo_dir.glob("*.mbo.csv"):
            if date_str in f.name:
                return f
        return None

    def replay_day(self, date_str: str) -> List[WorldState]:
        """
        Replay one trading day, returning WorldState snapshots at snap_interval_ns.
        Returns list (not generator) for easier random access during training.
        """
        mbo_path = self._find_mbo_file(date_str)
        if mbo_path is None:
            raise FileNotFoundError(f"No MBO file found for date {date_str} in {self.mbo_dir}")

        print(f"  [MBOReplayer] Loading {mbo_path.name} ...", end="", flush=True)

        df = pd.read_csv(
            mbo_path,
            usecols=["ts_event", "action", "side", "size", "order_id", "price"],
        )

        # Drop reset rows for counting, but process them
        rth_start, rth_end = rth_bounds_ns(date_str)

        self.book.reset()
        snapshots: List[WorldState] = []

        # Sort by timestamp
        df = df.sort_values("ts_event").reset_index(drop=True)

        # Determine snapshot grid
        if self.rth_only:
            grid_start = rth_start
            grid_end = rth_end
        else:
            grid_start = int(df["ts_event"].iloc[0])
            grid_end = int(df["ts_event"].iloc[-1])

        next_snap_ts = grid_start
        msg_idx = 0
        n_msgs = len(df)

        ts_col = df["ts_event"].values
        action_col = df["action"].values
        side_col = df["side"].values
        size_col = df["size"].values.astype(np.int64)
        oid_col = df["order_id"].values.astype(np.int64)
        price_col = df["price"].values.astype(np.int64)

        # Process all messages before RTH for book building
        while msg_idx < n_msgs and ts_col[msg_idx] < grid_start:
            self.book.process_message(
                action_col[msg_idx],
                int(oid_col[msg_idx]),
                side_col[msg_idx],
                int(price_col[msg_idx]),
                int(size_col[msg_idx]),
            )
            msg_idx += 1

        # Replay with snapshots
        while next_snap_ts < grid_end and msg_idx < n_msgs:
            snap_end = next_snap_ts + self.snap_interval_ns

            # Process all messages in this interval
            while msg_idx < n_msgs and ts_col[msg_idx] < snap_end:
                self.book.process_message(
                    action_col[msg_idx],
                    int(oid_col[msg_idx]),
                    side_col[msg_idx],
                    int(price_col[msg_idx]),
                    int(size_col[msg_idx]),
                )
                msg_idx += 1

            ws = self.book.snapshot(next_snap_ts)
            if ws.mid > 0:  # skip empty book states
                snapshots.append(ws)

            next_snap_ts = snap_end

        del df
        gc.collect()

        print(f" {len(snapshots)} snapshots")
        return snapshots

    def replay_range(self, dates: List[str]) -> Dict[str, List[WorldState]]:
        """Replay multiple days. Returns dict of date -> snapshots."""
        result = {}
        for date_str in dates:
            try:
                result[date_str] = self.replay_day(date_str)
            except FileNotFoundError as e:
                print(f"  [MBOReplayer] SKIP {date_str}: {e}")
        return result

    def cache_day(
        self,
        date_str: str,
        output_dir: Path,
    ) -> Path:
        """
        Replay a day and cache snapshots + features + bid/ask series to parquet.
        Returns path to cached file.
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        out_path = output_dir / f"ws_cache_{date_str}.parquet"

        if out_path.exists():
            print(f"  [MBOReplayer] Cache exists: {out_path}")
            return out_path

        snapshots = self.replay_day(date_str)

        # Build arrays
        n = len(snapshots)
        timestamps = np.array([ws.timestamp_ns for ws in snapshots], dtype=np.int64)
        mids = np.array([ws.mid for ws in snapshots], dtype=np.float64)
        spreads = np.array([ws.spread_ticks for ws in snapshots], dtype=np.float64)
        best_bids = np.array([ws.best_bid for ws in snapshots], dtype=np.float64)
        best_asks = np.array([ws.best_ask for ws in snapshots], dtype=np.float64)

        # Feature vectors
        features = np.stack([get_feature_vector(ws) for ws in snapshots])

        # Build dataframe
        data = {
            "timestamp_ns": timestamps,
            "mid": mids,
            "spread_ticks": spreads,
            "best_bid": best_bids,
            "best_ask": best_asks,
        }
        # Add feature columns
        for i in range(features.shape[1]):
            data[f"feat_{i:03d}"] = features[:, i]

        df = pd.DataFrame(data)
        df["date"] = date_str
        df["session"] = [session_label(ts) for ts in timestamps]

        df.to_parquet(out_path, index=False)
        print(f"  [MBOReplayer] Cached {n} snapshots -> {out_path}")

        del snapshots, features
        gc.collect()

        return out_path

    def cache_range(self, dates: List[str], output_dir: Path) -> List[Path]:
        """Cache multiple days."""
        paths = []
        for date_str in dates:
            try:
                p = self.cache_day(date_str, output_dir)
                paths.append(p)
            except FileNotFoundError as e:
                print(f"  [MBOReplayer] SKIP {date_str}: {e}")
        return paths


# ---------------------------------------------------------------------------
# Cross-validation against MBP-10
# ---------------------------------------------------------------------------
def validate_against_mbp10(
    replayer: MBOReplayer,
    mbp_dir: Path,
    date_str: str,
    sample_count: int = 100,
) -> Dict[str, float]:
    """
    Cross-check MBO-reconstructed book against MBP-10 snapshots.

    Returns dict of validation metrics:
      - bid_price_mae: mean absolute error of best bid (ticks)
      - ask_price_mae: mean absolute error of best ask (ticks)
      - top5_size_mape: mean absolute % error of top-5 depth
    """
    snapshots = replayer.replay_day(date_str)
    if not snapshots:
        return {"error": "no snapshots"}

    # Load MBP-10
    mbp_files = list(Path(mbp_dir).glob(f"*{date_str}*.mbp-10.csv.zst"))
    if not mbp_files:
        mbp_files = list(Path(mbp_dir).glob(f"*{date_str}*.mbp-10.csv"))
    if not mbp_files:
        return {"error": "no MBP-10 file"}

    mbp = pd.read_csv(
        mbp_files[0],
        usecols=["ts_event", "bid_px_00", "ask_px_00",
                 "bid_sz_00", "bid_sz_01", "bid_sz_02", "bid_sz_03", "bid_sz_04",
                 "ask_sz_00", "ask_sz_01", "ask_sz_02", "ask_sz_03", "ask_sz_04"],
    )
    mbp["bid_px_00"] /= PRICE_SCALE
    mbp["ask_px_00"] /= PRICE_SCALE

    # Build lookup: closest MBP snapshot for each MBO snapshot timestamp
    mbp_ts = mbp["ts_event"].values
    mbo_ts = np.array([ws.timestamp_ns for ws in snapshots])

    # Sample random indices
    rng = np.random.default_rng(42)
    idxs = rng.choice(len(snapshots), size=min(sample_count, len(snapshots)), replace=False)

    bid_errs = []
    ask_errs = []
    depth_errs = []

    for idx in idxs:
        ws = snapshots[idx]
        # Find closest MBP snapshot
        closest = np.argmin(np.abs(mbp_ts - ws.timestamp_ns))
        row = mbp.iloc[closest]

        bid_err = abs(ws.best_bid - row["bid_px_00"]) / TICK
        ask_err = abs(ws.best_ask - row["ask_px_00"]) / TICK
        bid_errs.append(bid_err)
        ask_errs.append(ask_err)

        mbp_depth_5 = sum(row[f"bid_sz_0{i}"] for i in range(5))
        mbo_depth_5 = ws.bid_depth_5
        if mbp_depth_5 > 0:
            depth_errs.append(abs(mbo_depth_5 - mbp_depth_5) / mbp_depth_5)

    return {
        "bid_price_mae_ticks": np.mean(bid_errs),
        "ask_price_mae_ticks": np.mean(ask_errs),
        "top5_size_mape": np.mean(depth_errs) if depth_errs else float("nan"),
        "n_samples": len(idxs),
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="MBO Replayer — WorldState cache builder")
    parser.add_argument("--mbo-dir", type=str, required=True, help="Path to MBO csv.zst directory")
    parser.add_argument("--mbp-dir", type=str, default=None, help="Path to MBP-10 csv.zst directory (for validation)")
    parser.add_argument("--output-dir", type=str, default="data/ws_cache", help="Output parquet cache directory")
    parser.add_argument("--dates", nargs="+", default=["20260106", "20260107", "20260108"], help="Dates to process")
    parser.add_argument("--validate", action="store_true", help="Run MBP-10 cross-validation")
    args = parser.parse_args()

    spec = NQContractSpec()
    replayer = MBOReplayer(
        spec=spec,
        mbo_dir=Path(args.mbo_dir),
        mbp_dir=Path(args.mbp_dir) if args.mbp_dir else None,
        snap_interval_ns=NS_100MS,
    )

    print("=" * 80)
    print("  MBO Replayer — WorldState Cache Builder")
    print("=" * 80)

    paths = replayer.cache_range(args.dates, Path(args.output_dir))
    print(f"\nCached {len(paths)} days")

    if args.validate and args.mbp_dir:
        print("\n--- MBP-10 Cross-Validation ---")
        for date_str in args.dates:
            result = validate_against_mbp10(replayer, Path(args.mbp_dir), date_str)
            print(f"  [{date_str}] {result}")
