from pydantic_settings import BaseSettings
from pydantic import Field, validator
from typing import Optional

class Settings(BaseSettings):
    # --- MEXC API ---
    MEXC_API_KEY: str = Field(..., env="MEXC_API_KEY")
    MEXC_API_SECRET: str = Field(..., env="MEXC_API_SECRET")

    # --- Trading ---
    TRADE_SYMBOL: str = "BTCUSDT"
    MARKET_TYPE: str = "spot"
    TRADE_TIMEFRAME: str = "15m"
    TRADE_AMOUNT_USDT: float = 100.0

    # --- Risk ---
    STOP_LOSS_PCT: float = 1.0
    TAKE_PROFIT_PCT: float = 2.0
    MIN_CONFIDENCE: float = 0.50
    # ДОБАВЛЕНО: максимальное время удержания одной открытой позиции (часы).
    # Раньше при "застрявшем" сигнале (переобученная модель, низкая волатильность)
    # позиция могла висеть открытой бесконечно, блокируя новые сделки (в системе
    # разрешена только одна открытая позиция одновременно). Теперь по истечении
    # этого времени позиция закрывается принудительно, независимо от PnL.
    MAX_POSITION_HOLD_HOURS: float = 6.0

    # --- Model ---
    MIN_TRAINING_SAMPLES: int = 300
    RETRAIN_EVERY_HOURS: int = 24
    # ДОБАВЛЕНО: сколько свечей запрашивать для live-цикла предсказания.
    # Должно быть заметно больше самого широкого скользящего окна из
    # enhanced_analyzer.py (sma_200 = 200 периодов), иначе эти признаки
    # всегда будут NaN/0 на инференсе, даже если были валидны при обучении.
    LIVE_CANDLES_COUNT: int = 300
    # ДОБАВЛЕНО: сколько свечей запрашивать для полного (пере)обучения модели.
    # Ранее этот параметр не был явным: bot_engine.py хардкодил 5000, но
    # mexc_client.get_candles() без пагинации фактически отдавал только то,
    # что помещалось в один запрос к бирже (максимум 1000 у MEXC).
    TRAIN_CANDLES_COUNT: int = 5000
    # ИЗМЕНЕНО: порог движения цены для таргета signal, в процентах.
    # Было захардкожено 0.5% в collector.py — на 5-15m таймфрейме BTC это
    # редкое событие, из-за чего класс "1" почти не встречался и появлялся
    # сильный дисбаланс классов (ложная 100% accuracy на маленькой выборке).
    SIGNAL_THRESHOLD_PCT: float = 0.15

    # --- System ---
    KEEPALIVE_URL: str = "https://www.google.com/generate_204"

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        protected_namespaces = ()

    @validator("MEXC_API_KEY", "MEXC_API_SECRET")
    def not_empty(cls, v):
        if not v:
            raise ValueError("API ключи не могут быть пустыми")
        return v

settings = Settings()