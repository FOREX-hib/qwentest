import requests
import logging
import time
import numpy as np

logger = logging.getLogger(__name__)

class ExternalDataAnalyzer:
    def __init__(self):
        self.last_btc_price = 63000.0
        self.cache_time = 0

    def get_enriched_features(self, df):
        try:
            if time.time() - self.cache_time > 60:
                btc = self._fetch_btc_price()
                if btc:
                    self.last_btc_price = btc
                    self.cache_time = time.time()
            logger.info(f"Внешние факторы: BTC=${self.last_btc_price:.0f}")
            df['btc_price'] = self.last_btc_price
            df['btc_ratio'] = df['close'] / self.last_btc_price if self.last_btc_price != 0 else 0
            df['btc_ratio'] = df['btc_ratio'].replace([np.inf, -np.inf, np.nan], 0)
        except Exception as e:
            logger.warning(f"Ошибка внешних данных: {e}")
            df['btc_price'] = self.last_btc_price
            df['btc_ratio'] = 0.0
        return df

    def _fetch_btc_price(self):
        for url in [
            "https://api.binance.com/api/v3/ticker/price?symbol=BTCUSDT",
            "https://api.coingecko.com/api/v3/simple/price?ids=bitcoin&vs_currencies=usd"
        ]:
            try:
                resp = requests.get(url, timeout=3)
                if resp.status_code == 200:
                    data = resp.json()
                    return float(data.get('price') or data.get('bitcoin', {}).get('usd'))
            except:
                continue
        return None