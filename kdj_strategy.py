#!/usr/bin/env python
# -*- coding: utf-8 -*-
import logging
from datetime import datetime

import numpy as np
import pandas as pd
import pandas_ta as ta

from quanttrader.data.tick_event import TickType
from quanttrader.order.order_event import OrderEvent
from quanttrader.order.order_type import OrderType
from quanttrader.strategy.strategy_base import StrategyBase

_logger = logging.getLogger("qtlive")


class KDJStrategy(StrategyBase):
    """
    KDJ Strategy
    1. Market Inertia (EMA Trend)
    2. Momentum (MACD)
    3. Stochastic (KDJ)
    """

    def __init__(self):
        super(KDJStrategy, self).__init__()
        today = datetime.today()
        # Define trading hours (adjust as needed, following the reference strategy pattern)
        self.start_time = today.replace(
            hour=9, minute=0, second=0, microsecond=0
        )
        self.end_time = today.replace(hour=16, minute=15, second=0, microsecond=0)
        
        minutes = int(
            (self.end_time - self.start_time).seconds / 60
        )
        
        # Initialize bar storage
        self.df_bar = pd.DataFrame(
            index=range(minutes),
            columns=["Open", "High", "Low", "Close", "Volume"],
        )
        self.df_bar_idx = -1

        self.current_pos = 0
        
        # Strategy Parameters
        self.ema_len = 20
        self.macd_fast = 12
        self.macd_slow = 26
        self.macd_signal = 9
        self.kdj_k = 9
        self.kdj_d = 3
        
        # Minimum bars to start calculation
        self.min_bars = 30 
        
        _logger.info("KDJStrategy initiated")

    def on_tick(self, tick_event):
        super().on_tick(tick_event)

        k = tick_event
        
        # Skip Bid/Ask ticks for bar construction, but keep structure if needed later
        if k.tick_type == TickType.BID:
            return
        if k.tick_type == TickType.ASK:
            return

        # Time fencing
        if k.timestamp < self.start_time:
            return
        if k.timestamp >= self.end_time:
            return

        minutes = int((k.timestamp - self.start_time).seconds / 60)

        # Bar Construction
        if minutes == self.df_bar_idx:  # Update current bar
            self.df_bar["High"].iloc[minutes] = max(
                self.df_bar["High"].iloc[minutes], k.price
            )
            self.df_bar["Low"].iloc[minutes] = min(
                self.df_bar["Low"].iloc[minutes], k.price
            )
            self.df_bar["Close"].iloc[minutes] = k.price
            self.df_bar["Volume"].iloc[minutes] += k.size
        else:  # Create new bar
            self.df_bar["Open"].iloc[minutes] = k.price
            self.df_bar["High"].iloc[minutes] = k.price
            self.df_bar["Low"].iloc[minutes] = k.price
            self.df_bar["Close"].iloc[minutes] = k.price
            self.df_bar["Volume"].iloc[minutes] = k.size
            self.df_bar_idx = minutes

        # Check if enough data
        df_calc = self.df_bar.dropna().copy()
        if len(df_calc) < self.min_bars:
            return

        # Prepare for pandas_ta (prefers lowercase usually)
        df_calc.columns = [c.lower() for c in df_calc.columns]
        
        # 1. Market Inertia - EMA Trend
        df_calc['EMA_trend'] = ta.ema(df_calc['close'], length=self.ema_len)
        
        # 2. Momentum - MACD
        macd = ta.macd(df_calc['close'], fast=self.macd_fast, slow=self.macd_slow, signal=self.macd_signal)
        # pandas_ta returns columns like: MACD_12_26_9, MACDh_12_26_9, MACDs_12_26_9
        hist_col = f'MACDh_{self.macd_fast}_{self.macd_slow}_{self.macd_signal}'
        
        # 3. Stochastic - KDJ
        stoch = ta.stoch(df_calc['high'], df_calc['low'], df_calc['close'], k=self.kdj_k, d=self.kdj_d)
        k_col = f'STOCHk_{self.kdj_k}_{self.kdj_d}_3'
        d_col = f'STOCHd_{self.kdj_k}_{self.kdj_d}_3'

        if macd is None or stoch is None:
            return

        # Helper to join results
        df_calc = pd.concat([df_calc, macd, stoch], axis=1)

        # Get the latest state
        curr = df_calc.iloc[-1]
        
        try:
            close_price = curr['close']
            ema_val = curr['EMA_trend']
            macd_hist_val = curr[hist_col]
            k_val = curr[k_col]
            d_val = curr[d_col]
        except KeyError as e:
            # Indicators might not be available yet
            return

        if np.isnan(ema_val) or np.isnan(macd_hist_val) or np.isnan(k_val) or np.isnan(d_val):
            return

        # --- Logic Conditions ---
        
        # Long Conditions
        cond_long_trend = close_price > ema_val
        cond_long_macd = macd_hist_val > 0
        cond_long_kdj = k_val > d_val
        
        # Short Conditions
        cond_short_trend = close_price < ema_val
        cond_short_macd = macd_hist_val < 0
        cond_short_kdj = k_val < d_val
        
        # --- Execution ---
        if cond_long_trend and cond_long_macd and cond_long_kdj:
            if self.current_pos <= 0:
                o = OrderEvent()
                if self.symbols:
                    o.full_symbol = self.symbols[0]
                o.order_type = OrderType.MARKET
                o.order_size = 1 - self.current_pos
                _logger.info(
                    f"KDJStrategy Long: Time={k.timestamp}, Price={k.price}, EMA={ema_val:.2f}, Hist={macd_hist_val:.2f}, K/D={k_val:.2f}/{d_val:.2f}"
                )
                self.current_pos = 1
                self.place_order(o)
                
        elif cond_short_trend and cond_short_macd and cond_short_kdj:
            if self.current_pos >= 0:
                o = OrderEvent()
                if self.symbols:
                    o.full_symbol = self.symbols[0]
                o.order_type = OrderType.MARKET
                o.order_size = -1 - self.current_pos
                _logger.info(
                    f"KDJStrategy Short: Time={k.timestamp}, Price={k.price}, EMA={ema_val:.2f}, Hist={macd_hist_val:.2f}, K/D={k_val:.2f}/{d_val:.2f}"
                )
                self.current_pos = -1
                self.place_order(o)
