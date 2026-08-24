import pandas as pd
import numpy as np
import ta
import logging
import os
from typing import List, Dict
from exchange.mexc_client import MexcClient
from config.settings import settings

logger = logging.getLogger(__name__)

class DataCollector:
    def __init__(self, client: MexcClient):
        self.client = client

    def collect_data(self, num_candles: int = 200, timeframe: str = None, is_training: bool = False) -> pd.DataFrame:
        """
        ДОБАВЛЕН параметр is_training: включает диагностическое логирование
        (баланс классов, проверка минимального объёма данных), которое не
        нужно гонять каждую минуту в live-цикле, но важно видеть при обучении.
        """
        if timeframe is None:
            timeframe = settings.TRADE_TIMEFRAME
        symbol = self.client.symbol
        logger.info(f"Сбор {num_candles} свечей {symbol} {timeframe}...")

        candles = self.client.get_candles(limit=num_candles, interval=timeframe)
        if not candles:
            return pd.DataFrame()

        df = pd.DataFrame(candles)
        df["time"] = pd.to_datetime(df["time"], unit="ms")
        df = df.drop_duplicates(subset=["time"]).sort_values("time").reset_index(drop=True)
        price_cols = ['open', 'high', 'low', 'close', 'volume']
        df[price_cols] = df[price_cols].ffill().fillna(0)
        df = df.dropna(subset=price_cols)

        df = self._add_indicators(df)
        df = df.replace([np.inf, -np.inf], np.nan).dropna()
        logger.info(f"Обработано {len(df)} записей")

        if is_training:
            self._log_training_diagnostics(df)

        self._save_data(df)
        return df

    def _log_training_diagnostics(self, df: pd.DataFrame):
        """ДОБАВЛЕНО: баланс классов и проверка объёма данных перед обучением."""
        if df.empty or "signal" not in df.columns:
            return

        counts = df["signal"].value_counts().to_dict()
        total = len(df)
        minority = min(counts.values()) if counts else 0
        minority_ratio = minority / total if total > 0 else 0

        logger.info(f"Баланс классов signal: {counts} (всего {total} строк)")

        if minority_ratio < 0.05:
            logger.warning(
                f"⚠️ Сильный дисбаланс классов (минорный класс {minority_ratio:.1%} от выборки). "
                f"Accuracy на таких данных вводит в заблуждение — рассмотрите снижение "
                f"SIGNAL_THRESHOLD_PCT ({settings.SIGNAL_THRESHOLD_PCT}%) или увеличение "
                f"горизонта прогноза."
            )

        if total < settings.MIN_TRAINING_SAMPLES:
            logger.warning(
                f"⚠️ Собрано {total} валидных строк, что меньше MIN_TRAINING_SAMPLES="
                f"{settings.MIN_TRAINING_SAMPLES}. Модель на таком объёме данных будет "
                f"переобучаться, её сигналам нельзя доверять."
            )

    def _add_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        # Стандартные индикаторы (без изменений)
        df["ema_9"] = ta.trend.ema_indicator(df["close"], window=9)
        df["ema_21"] = ta.trend.ema_indicator(df["close"], window=21)
        df["rsi"] = ta.momentum.rsi(df["close"], window=14)
        macd = ta.trend.MACD(df["close"])
        df["macd"] = macd.macd()
        df["macd_signal"] = macd.macd_signal()
        df["macd_diff"] = macd.macd_diff()
        bb = ta.volatility.BollingerBands(df["close"])
        df["bb_upper"] = bb.bollinger_hband()
        df["bb_lower"] = bb.bollinger_lband()
        df["bb_middle"] = bb.bollinger_mavg()
        df["atr"] = ta.volatility.average_true_range(df["high"], df["low"], df["close"], window=14)
        df["volume_sma"] = df["volume"].rolling(window=20).mean()
        df["volatility"] = df["close"].pct_change().rolling(10).std()
        dm = ta.trend.ADXIndicator(df["high"], df["low"], df["close"], window=14)
        df["adx"] = dm.adx()
        stoch = ta.momentum.StochasticOscillator(df["high"], df["low"], df["close"], window=14, smooth_window=3)
        df["stoch_k"] = stoch.stoch()
        df["stoch_d"] = stoch.stoch_signal()
        df["williams_r"] = ta.momentum.WilliamsRIndicator(df["high"], df["low"], df["close"], lbp=14).williams_r()
        df["roc"] = ta.momentum.ROCIndicator(df["close"], window=12).roc()

        # Целевая переменная – прогноз движения цены на следующую свечу
        df["target"] = df["close"].shift(-1)
        df["price_change"] = (df["target"] - df["close"]) / df["close"]

        # ИЗМЕНЕНО: порог теперь настраивается через settings.SIGNAL_THRESHOLD_PCT
        # (было захардкожено 0.5%, что на 5-15m таймфрейме BTC — редкое событие
        # и вело к сильному дисбалансу классов и переобучению).
        threshold = settings.SIGNAL_THRESHOLD_PCT / 100.0
        df["signal"] = 0
        df.loc[df["price_change"] > threshold, "signal"] = 1

        return df

    def _save_data(self, df: pd.DataFrame):
        os.makedirs("storage", exist_ok=True)
        df.to_csv(os.path.join("storage", "historical_data.csv"), index=False)

    def load_data(self) -> pd.DataFrame:
        path = os.path.join("storage", "historical_data.csv")
        if os.path.exists(path):
            return pd.read_csv(path, parse_dates=['time'])
        return pd.DataFrame()