#!/usr/bin/env python
# -*- coding: utf-8 -*-
import logging
import numpy as np
import pandas as pd
from datetime import datetime
from quanttrader.data.tick_event import TickType
from quanttrader.order.order_event import OrderEvent
from quanttrader.order.order_type import OrderType
from quanttrader.strategy.strategy_base import StrategyBase

_logger = logging.getLogger("qtlive")

class SupertrendATRStrategy(StrategyBase):
    """
    Supertrend Strategy with K-Means ATR Optimization
    Based on the logic from supertrend_atr.py
    """
    def __init__(self):
        super(SupertrendATRStrategy, self).__init__()
        
        # Strategy Parameters
        self.pLen = 10      # ATR Period
        self.pFact = 3.0    # Multiplier
        self.wN = 100       # Window for K-Means
        self.iterMx = 20    # K-Means max iterations
        self.useK5 = True   # Use optimized ATR
        
        # Bar construction
        self.start_time = pd.Timestamp(datetime.now().strftime("%Y-%m-%d 00:00:00"), tz="UTC")
        self.df_bar = pd.DataFrame(
            columns=["Open", "High", "Low", "Close", "Volume"],
        )
        self.df_bar_idx = -1
        
        # State tracking
        self.st_line = []
        self.st_side = [] # -1 for Up, 1 for Down
        self.l0_arr = []
        self.u0_arr = []
        self.current_pos = 0
        
        self.last_bid = -1
        self.last_ask = -1
        
        _logger.info("SupertrendATRStrategy initiated")

    def calculate_atr(self, df, length):
        """計算標準 ATR (SMA 實現)"""
        if len(df) < length:
            return pd.Series([np.nan] * len(df))
            
        high = df['High']
        low = df['Low']
        close = df['Close']
        
        tr1 = high - low
        tr2 = (high - close.shift(1)).abs()
        tr3 = (low - close.shift(1)).abs()
        
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        atr = tr.rolling(window=length).mean()
        return atr

    def get_kmeans_centers(self, window_data, seeds, iter_mx):
        """K-Means 核心邏輯"""
        centers = np.array(seeds, dtype=float)
        
        for _ in range(iter_mx):
            prev_centers = centers.copy()
            groups = [[] for _ in range(len(centers))]
            
            for z in window_data:
                distances = np.abs(z - centers)
                idx = np.argmin(distances)
                groups[idx].append(z)
                
            for i in range(len(centers)):
                if len(groups[i]) > 0:
                    centers[i] = np.mean(groups[i])
            
            if np.array_equal(centers, prev_centers):
                break
        return centers

    def on_fill(self, fill_event):
        super().on_fill(fill_event)
        _logger.info(
            f"SupertrendATRStrategy order filled. oid {fill_event.order_id}, price {fill_event.fill_price}, size {fill_event.fill_size}"
        )

    def on_tick(self, tick_event):
        super().on_tick(tick_event)
        k = tick_event
        
        if k.tick_type == TickType.BID:
            self.last_bid = k.bid_price_L1
        elif k.tick_type == TickType.ASK:
            self.last_ask = k.ask_price_L1
        elif k.tick_type == TickType.TRADE:
            # Bar construction logic
            minutes = int((k.timestamp - self.start_time).total_seconds() / 60)
            
            if minutes == self.df_bar_idx:
                # Update current bar
                self.df_bar.at[minutes, "High"] = max(self.df_bar.at[minutes, "High"], k.price)
                self.df_bar.at[minutes, "Low"] = min(self.df_bar.at[minutes, "Low"], k.price)
                self.df_bar.at[minutes, "Close"] = k.price
                self.df_bar.at[minutes, "Volume"] += k.size
            else:
                # New bar
                self.df_bar.at[minutes, "Open"] = k.price
                self.df_bar.at[minutes, "High"] = k.price
                self.df_bar.at[minutes, "Low"] = k.price
                self.df_bar.at[minutes, "Close"] = k.price
                self.df_bar.at[minutes, "Volume"] = k.size
                self.df_bar_idx = minutes
                
                # If a new bar is completed, we can run the strategy logic
                self.run_logic(k)

    def run_logic(self, k):
        df = self.df_bar.dropna().copy()
        if len(df) < self.wN + self.pLen:
            return

        # 1. Calculate ATR
        df['atr_raw'] = self.calculate_atr(df, self.pLen)
        
        # 2. K-Means (only for the latest bar for efficiency)
        if self.useK5:
            last_window = df['atr_raw'].tail(self.wN).values
            if np.isnan(last_window).any():
                a_use = df['atr_raw'].iloc[-1]
            else:
                hi_a = np.max(last_window)
                lo_a = np.min(last_window)
                s_ratios = [0.80, 0.70, 0.50, 0.25, 0.10]
                seeds = [lo_a + (hi_a - lo_a) * s for s in s_ratios]
                centers = self.get_kmeans_centers(last_window, seeds, self.iterMx)
                current_atr = df['atr_raw'].iloc[-1]
                best_idx = np.argmin(np.abs(current_atr - centers))
                a_use = centers[best_idx]
        else:
            a_use = df['atr_raw'].iloc[-1]

        # 3. SuperTrend Core Logic
        hl2 = (df['High'].iloc[-1] + df['Low'].iloc[-1]) / 2
        u0 = hl2 + self.pFact * a_use
        l0 = hl2 - self.pFact * a_use
        
        # Initialization if first run
        if len(self.st_line) == 0:
            self.l0_arr.append(l0)
            self.u0_arr.append(u0)
            self.st_line.append(u0)
            self.st_side.append(1) # Default to down
            return

        l_prev = self.l0_arr[-1]
        u_prev = self.u0_arr[-1]
        close_prev = df['Close'].iloc[-2]
        
        # Dynamic adjustment
        l0 = l0 if (l0 > l_prev or close_prev < l_prev) else l_prev
        u0 = u0 if (u0 < u_prev or close_prev > u_prev) else u_prev
        
        self.l0_arr.append(l0)
        self.u0_arr.append(u0)
        
        # Direction
        st_prev = self.st_line[-1]
        side = 0
        
        if st_prev == u_prev:
            side = -1 if df['Close'].iloc[-1] > u0 else 1
        else:
            side = 1 if df['Close'].iloc[-1] < l0 else -1
            
        self.st_side.append(side)
        self.st_line.append(l0 if side == -1 else u0)
        
        # 4. Signal and Execution
        symbol = self.symbols[0] if self.symbols else None
        if not symbol:
            return
            
        self.current_pos = int(self._position_manager.get_position_size(symbol))
        
        if side == -1: # Up Trend -> Long
            if self.current_pos <= 0:
                o = OrderEvent()
                o.full_symbol = symbol
                o.order_type = OrderType.MARKET
                o.order_size = 1 - self.current_pos
                _logger.info(f"SupertrendATR Long: Price={k.price}, Pos={self.current_pos}")
                self.place_order(o)
        elif side == 1: # Down Trend -> Short
            if self.current_pos >= 0:
                o = OrderEvent()
                o.full_symbol = symbol
                o.order_type = OrderType.MARKET
                o.order_size = -1 - self.current_pos
                _logger.info(f"SupertrendATR Short: Price={k.price}, Pos={self.current_pos}")
                self.place_order(o)