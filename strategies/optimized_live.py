"""
Overlay strategy example: a base signal plus VWAP, sentiment and IV-rank overlays

Shows how the layers fit together. The live configuration is not published:
the base signal selection, position counts, volatility target and overlay
weights below are neutral placeholders, and the overlays are off by default.
No performance figure is attached to this file.
"""
import numpy as np
import pandas as pd
from qf.strategy import BaseStrategy
from qf.optimizer import build_combo_signal, vol_target_scale, drawdown_scale


class OptimizedLiveStrategy(BaseStrategy):
    """
    Layered signal example with placeholder parameters.

    Signal generation pipeline:
      1. Base signal: a named combination if `base_combo` is given, otherwise
         the momentum + quality composite
      2. VWAP filter: discount long signals trading below VWAP
      3. News sentiment overlay
      4. IV rank overlay
      5. Dynamic sizing: volatility target + drawdown control
    """
    name = "Overlay example (placeholder parameters)"
    description = "Base signal + VWAP / sentiment / IV-rank overlays. Placeholder parameters, not a live configuration"

    # Placeholders. Position counts, exposure and weighting use BaseStrategy defaults.
    target_vol: float = 0.10
    max_leverage: float = 1.0
    dd_control: bool = True

    # Overlays are neutral by default: a penalty of 1.0 and weights of 0.0 change nothing.
    vwap_filter_enabled: bool = False
    vwap_penalty: float = 1.0
    sentiment_overlay_weight: float = 0.0
    iv_rank_overlay_weight: float = 0.0

    def __init__(self, alpaca_api=None, base_combo=None, target_vol=0.10,
                 long_n=20, short_n=20):
        """
        Parameters
        ----------
        alpaca_api : TradingClient, optional
            Data connection for the VWAP and news hooks
        base_combo : str, optional
            Name of a combination in `qf.optimizer`; None uses the composite
        target_vol : float
            Annualized volatility target
        long_n, short_n : int
            Number of long and short positions
        """
        self.alpaca_api = alpaca_api
        self.base_combo = base_combo
        self.target_vol = target_vol
        self.long_n = long_n
        self.short_n = short_n
        self._returns_history = []
        self._pv_history = []

    def generate_signal(self, data):
        """Build the base signal, then apply each overlay."""
        signal = self._build_base_signal(data)
        signal = self._apply_vwap_filter(signal, data)
        signal = self._apply_sentiment_overlay(signal, data)
        signal = self._apply_iv_rank_overlay(signal, data)
        return signal

    def _build_base_signal(self, data):
        """Named combination if configured, otherwise the composite."""
        if self.base_combo is not None:
            return build_combo_signal(self.base_combo, data, verbose=False)
        from qf.signals import build_signal
        return build_signal(
            data['returns'], data['prices'], data['mktcap'], data.get('ccm_fund'),
            w_quality=0.20 if data.get('ccm_fund') is not None else 0.0,
            verbose=False,
        )

    def _apply_vwap_filter(self, signal, data):
        """
        VWAP过滤: 仅做多日内价格在VWAP之上的股票

        原理: 价格 > VWAP 表示买方主导, 趋势向上。
        对多头信号, 如果价格低于VWAP则惩罚信号值。
        """
        if not self.vwap_filter_enabled:
            return signal

        vwap_data = self._fetch_vwap_data(data)
        if vwap_data is None:
            return signal

        # 价格低于VWAP的股票, 多头信号打折
        last_date = signal.index[-1]
        if last_date not in data['prices'].index:
            return signal

        prices_row = data['prices'].loc[last_date]
        vwap_row = vwap_data

        for col in signal.columns:
            price = prices_row.get(col, np.nan)
            vwap = vwap_row.get(col, np.nan)
            if pd.notna(price) and pd.notna(vwap) and vwap > 0:
                if price < vwap:
                    # 价格低于VWAP, 按 vwap_penalty 折减多头信号
                    if signal.loc[last_date, col] > 0.5:
                        signal.loc[last_date, col] *= self.vwap_penalty

        return signal

    def _apply_sentiment_overlay(self, signal, data):
        """
        新闻情绪叠加: 正面新闻提升信号, 负面新闻压低信号

        情绪来源优先级:
          1. Alpaca news API (实盘)
          2. data字典中预计算的sentiment (回测)
          3. 无情绪数据时跳过
        """
        sentiment = self._fetch_sentiment(data)
        if sentiment is None:
            return signal

        last_date = signal.index[-1]
        weight = self.sentiment_overlay_weight

        for col in signal.columns:
            sent_score = sentiment.get(col, 0.0)
            if sent_score != 0.0:
                # 情绪分数 [-1, 1] 映射到信号调整
                # 正面情绪: 提升信号; 负面情绪: 压低信号
                adjustment = 1.0 + weight * sent_score
                signal.loc[last_date, col] *= adjustment

        return signal

    def _apply_iv_rank_overlay(self, signal, data):
        """
        IV Rank叠加: 低IV Rank = 市场恐慌低 = 更适合做多

        IV Rank 0-100, 低值表示当前隐含波动率相对历史较低。
        低IV Rank的股票获得信号加分 (期权便宜, 恐慌度低)。
        """
        iv_rank = self._fetch_iv_rank(data)
        if iv_rank is None:
            return signal

        last_date = signal.index[-1]
        weight = self.iv_rank_overlay_weight

        for col in signal.columns:
            ivr = iv_rank.get(col, 50.0)  # 默认中性
            # IV Rank 归一化到 [-1, 1]: 低IV=+1, 高IV=-1
            ivr_score = (50.0 - ivr) / 50.0
            adjustment = 1.0 + weight * ivr_score
            signal.loc[last_date, col] *= adjustment

        return signal

    def _fetch_vwap_data(self, data):
        """
        获取VWAP数据

        实盘: 通过Alpaca API获取日内VWAP
        回测: 使用 volume-weighted average 近似
        """
        if self.alpaca_api is not None:
            try:
                from alpaca.data.requests import StockBarsRequest
                from alpaca.data.timeframe import TimeFrame
                from alpaca.data.historical import StockHistoricalDataClient
                # 实盘模式下从Alpaca获取VWAP
                # 这里返回近似值: 用日内bar的vwap字段
                return None  # 需要data client, 后续扩展
            except Exception:
                pass

        # 回测/离线模式: 用成交量加权价格近似
        if 'volume' in data and 'prices' in data:
            try:
                prices = data['prices']
                volume = data['volume']
                last_date = prices.index[-1]
                # 简单近似: 最近5期的量价加权均值
                lookback = min(5, len(prices))
                recent_prices = prices.iloc[-lookback:]
                recent_vol = volume.iloc[-lookback:].fillna(0)
                total_vol = recent_vol.sum()
                total_vol = total_vol.replace(0, np.nan)
                vwap = (recent_prices * recent_vol).sum() / total_vol
                return vwap
            except Exception:
                pass

        return None

    def _fetch_sentiment(self, data):
        """
        获取新闻情绪数据

        实盘: 通过Alpaca news API获取
        回测: 使用data字典中的预计算情绪
        返回: dict {permno: score} where score in [-1, 1]
        """
        # 检查data中是否有预计算的情绪数据
        if 'sentiment' in data:
            return data['sentiment']

        # 实盘模式: 通过Alpaca获取新闻情绪
        if self.alpaca_api is not None:
            try:
                # Alpaca News API 返回新闻, 需要外部NLP打分
                # 这里预留接口, 返回None表示无情绪数据
                return None
            except Exception:
                pass

        return None

    def _fetch_iv_rank(self, data):
        """
        获取IV Rank数据

        IV Rank = (当前IV - 52周最低IV) / (52周最高IV - 52周最低IV) * 100
        返回: dict {permno: iv_rank} where iv_rank in [0, 100]
        """
        if 'iv_rank' in data:
            return data['iv_rank']

        # 用历史波动率近似IV Rank
        if 'returns' in data:
            try:
                returns = data['returns']
                if len(returns) < 12:
                    return None
                # 当前实现波动率 (6个月)
                current_vol = returns.iloc[-6:].std() * np.sqrt(12)
                # 52周(12个月) 最高/最低波动率
                rolling_vol = returns.rolling(6).std() * np.sqrt(12)
                vol_max = rolling_vol.iloc[-12:].max()
                vol_min = rolling_vol.iloc[-12:].min()
                vol_range = vol_max - vol_min
                vol_range = vol_range.replace(0, np.nan)
                iv_rank = ((current_vol - vol_min) / vol_range * 100).fillna(50)
                return iv_rank.to_dict()
            except Exception:
                pass

        return None

    def compute_position_scale(self, returns_history=None, pv_history=None):
        """
        Dynamic position scaling — volatility target + drawdown control

        Returns
        -------
        float
            Position scale factor
        """
        ret_hist = returns_history or self._returns_history
        pv_hist = pv_history or self._pv_history

        v_scale = vol_target_scale(
            ret_hist,
            target_vol=self.target_vol,
            lookback=6,
            max_leverage=self.max_leverage,
        )

        d_scale = 1.0
        if self.dd_control and len(pv_hist) >= 3:
            d_scale = drawdown_scale(pv_hist)

        return v_scale * d_scale

    def get_params(self) -> dict:
        """Return all strategy parameters"""
        params = super().get_params()
        params.update({
            'target_vol': self.target_vol,
            'max_leverage': self.max_leverage,
            'dd_control': self.dd_control,
            'vwap_filter': self.vwap_filter_enabled,
            'sentiment_weight': self.sentiment_overlay_weight,
            'iv_rank_weight': self.iv_rank_overlay_weight,
            'base_signal': self.base_combo or 'composite',
        })
        return params
