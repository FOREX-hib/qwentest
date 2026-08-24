import logging
import pandas as pd
from config.settings import settings

logger = logging.getLogger(__name__)

class TradingStrategy:
    def __init__(self):
        self.stop_loss_pct = settings.STOP_LOSS_PCT
        self.take_profit_pct = settings.TAKE_PROFIT_PCT
        self.min_confidence = settings.MIN_CONFIDENCE

    def generate_signal(self, prediction: dict) -> dict:
        confidence = prediction.get("confidence", 0.0)
        if confidence > 0.60:
            action = "buy"
        elif confidence < 0.40:
            action = "sell"
        else:
            action = "hold"
        return {"action": action, "confidence": confidence}

    def filter_by_trend(self, df: pd.DataFrame, side: str) -> bool:
        if df.empty or len(df) < 50:
            return True
        trend_col = None
        if 'ema_50' in df.columns:
            trend_col = 'ema_50'
        elif 'sma_50' in df.columns:
            trend_col = 'sma_50'
        else:
            return True
        last_price = df['close'].iloc[-1]
        trend_value = df[trend_col].iloc[-1]
        if side == 'buy' and last_price < trend_value:
            logger.debug(f"Фильтр тренда: buy отклонён (цена {last_price:.2f} < {trend_col} {trend_value:.2f})")
            return False
        if side == 'sell' and last_price > trend_value:
            logger.debug(f"Фильтр тренда: sell отклонён (цена {last_price:.2f} > {trend_col} {trend_value:.2f})")
            return False
        return True

    def calculate_position_size(self, balance: float, confidence: float) -> float:
        base = settings.TRADE_AMOUNT_USDT
        
        # Коррекция на уверенность
        if confidence > 0.8:
            mult = 1.5
        elif confidence > 0.6:
            mult = 1.0
        else:
            mult = 0.5
        
        size = base * mult
        
        # Компаундинг: увеличиваем размер на основе прибыли (безопасный рост)
        profit = balance - 100.0  # начальный баланс 100
        if profit > 0:
            # Каждые $10 прибыли дают +5% к размеру (безопасно)
            compound = 1.0 + (profit / 1000.0) * 0.5
            size = size * compound
        
        # Безопасность: не более 30% баланса
        risk_cap = balance * 0.3
        size = min(size, risk_cap)
        
        # Минимум $5 для значимости сделки (если баланс позволяет)
        if balance > 5.0:
            size = max(size, 5.0)
        else:
            size = max(size, 1.0)  # если баланс очень маленький
        
        return round(size, 2)