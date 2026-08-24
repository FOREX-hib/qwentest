import pandas as pd
import numpy as np
import logging

logger = logging.getLogger(__name__)

class EnhancedMarketAnalyzer:
    def get_comprehensive_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Добавляет дополнительные признаки, улучшающие модель:
        - SMA 50, 200
        - Отношение цены к SMA
        - Процентные изменения (1, 5, 10 периодов)
        - Объёмные индикаторы
        - Временные признаки (час, день недели)
        - Комбинированные признаки (разности EMA)

        ВАЖНО: для live-цикла на вход должно приходить не меньше
        settings.LIVE_CANDLES_COUNT свечей (см. bot_engine.py), иначе
        sma_200 (окно 200 периодов) физически не сможет посчитаться.
        """
        if df.empty:
            return df

        # Копируем, чтобы не изменять исходный DataFrame
        df = df.copy()

        # Проверяем наличие необходимых колонок
        required_cols = ['close', 'volume']
        for col in required_cols:
            if col not in df.columns:
                logger.warning(f"Колонка '{col}' отсутствует, пропускаем часть признаков")
                return df

        # 1. Долгосрочные скользящие средние
        df['sma_50'] = df['close'].rolling(window=50).mean()
        df['sma_200'] = df['close'].rolling(window=200).mean()

        # Отношение цены к SMA (если SMA не равна 0)
        for sma in ['sma_50', 'sma_200']:
            df[f'close_to_{sma}'] = df['close'] / df[sma].replace(0, np.nan)
            df[f'close_to_{sma}'] = df[f'close_to_{sma}'].replace([np.inf, -np.inf], np.nan)

        # 2. Процентные изменения
        for period in [1, 5, 10]:
            df[f'pct_change_{period}'] = df['close'].pct_change(periods=period)

        # 3. Объёмные индикаторы
        df['volume_sma_20'] = df['volume'].rolling(window=20).mean()
        df['volume_ratio'] = df['volume'] / df['volume_sma_20'].replace(0, np.nan)
        df['volume_ratio'] = df['volume_ratio'].replace([np.inf, -np.inf], np.nan)

        # 4. Временные признаки (если есть колонка 'time' типа datetime)
        if 'time' in df.columns and pd.api.types.is_datetime64_any_dtype(df['time']):
            df['hour'] = df['time'].dt.hour
            df['day_of_week'] = df['time'].dt.dayofweek  # 0=пн, 6=вс
            df['month'] = df['time'].dt.month
        else:
            # Если 'time' нет или не datetime, можно попробовать преобразовать
            if 'time' in df.columns:
                try:
                    df['time'] = pd.to_datetime(df['time'])
                    df['hour'] = df['time'].dt.hour
                    df['day_of_week'] = df['time'].dt.dayofweek
                    df['month'] = df['time'].dt.month
                except:
                    pass

        # 5. Комбинированные признаки (если существуют EMA)
        if 'ema_9' in df.columns and 'ema_21' in df.columns:
            df['ema_diff'] = df['ema_9'] - df['ema_21']
            df['ema_diff_pct'] = (df['ema_9'] - df['ema_21']) / df['ema_21'].replace(0, np.nan)
            df['ema_diff_pct'] = df['ema_diff_pct'].replace([np.inf, -np.inf], np.nan)

        # 6. Разница между ценой и EMA_9 (если есть)
        if 'ema_9' in df.columns:
            df['close_vs_ema9'] = df['close'] - df['ema_9']
            df['close_vs_ema9_pct'] = (df['close'] - df['ema_9']) / df['ema_9'].replace(0, np.nan)
            df['close_vs_ema9_pct'] = df['close_vs_ema9_pct'].replace([np.inf, -np.inf], np.nan)

        # 7. Если есть ATR, можно добавить нормализованную волатильность
        if 'atr' in df.columns:
            df['volatility_normalized'] = df['atr'] / df['close'].rolling(20).mean().replace(0, np.nan)
            df['volatility_normalized'] = df['volatility_normalized'].replace([np.inf, -np.inf], np.nan)

        # ИСПРАВЛЕНО: раньше здесь было df.ffill().bfill(), а bfill() тянет
        # значения ИЗ БУДУЩЕГО назад во времени и заполняет ими "разогревочные"
        # NaN в начале ряда (например, первые 199 строк для sma_200). Это
        # классическая утечка данных (data leakage) — модель училась на
        # признаках, которые физически не могли быть известны в момент
        # соответствующей свечи.
        #
        # ffill() безопасен (тянет значения ИЗ ПРОШЛОГО вперёд), а вот
        # финальные NaN нужно просто отбрасывать, а не заполнять из будущего.
        df = df.ffill()
        df = df.dropna()

        return df