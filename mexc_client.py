import requests
import hashlib
import hmac
import time
import logging
from typing import Optional, List, Dict
from config.settings import settings

logger = logging.getLogger(__name__)

class MexcClient:
    def __init__(self):
        self.api_key = settings.MEXC_API_KEY
        self.api_secret = settings.MEXC_API_SECRET
        self.symbol = settings.TRADE_SYMBOL.upper()
        self.base_url = "https://api.mexc.com/api/v3"
        self.session = requests.Session()
        self.session.headers.update({"X-MEXC-APIKEY": self.api_key})
        # ДОБАВЛЕНО: MEXC klines отдаёт максимум 1000 свечей за один запрос
        # (по умолчанию 500). Раньше это никак не учитывалось, и запрос
        # limit=5000 биржа молча обрезала до своего максимума.
        self.max_candles_per_request = 1000

    def _sign(self, payload: dict) -> dict:
        qs = "&".join([f"{k}={v}" for k, v in payload.items()])
        sig = hmac.new(self.api_secret.encode('utf-8'), qs.encode('utf-8'), hashlib.sha256).hexdigest()
        return {**payload, "signature": sig}

    def connect(self) -> bool:
        try:
            params = {"timestamp": int(time.time() * 1000)}
            resp = self.session.get(f"{self.base_url}/account", params=self._sign(params), timeout=10)
            if resp.status_code == 200:
                data = resp.json()
                usdt = 0.0
                for b in data['balances']:
                    if b['asset'] == 'USDT':
                        usdt = float(b['free'])
                        break
                logger.info(f"Подключено. Баланс USDT: ${usdt:.2f}")
                return True
            else:
                logger.error(f"Ошибка подключения: {resp.text}")
                return False
        except Exception as e:
            logger.error(f"Ошибка: {e}")
            return False

    def _fetch_klines_batch(self, interval: str, batch_limit: int, end_time: Optional[int] = None) -> List[Dict]:
        """Один запрос klines к MEXC. Возвращает свечи по возрастанию времени."""
        params = {"symbol": self.symbol, "interval": interval, "limit": batch_limit}
        if end_time is not None:
            params["endTime"] = end_time
        try:
            resp = requests.get(f"{self.base_url}/klines", params=params, timeout=30)
        except Exception as e:
            logger.error(f"Ошибка запроса свечей: {e}")
            return []
        if resp.status_code != 200:
            logger.error(f"Ошибка получения свечей: {resp.text}")
            return []
        raw = resp.json()
        result = []
        for c in raw:
            result.append({
                "time": int(c[0]),
                "open": float(c[1]),
                "high": float(c[2]),
                "low": float(c[3]),
                "close": float(c[4]),
                "volume": float(c[5])
            })
        return result

    def get_candles(self, limit: int = 100, interval: str = None) -> List[Dict]:
        """
        ИСПРАВЛЕНО: раньше limit просто пробрасывался в один HTTP-запрос,
        а биржа обрезала его до своего максимума (обычно 500-1000), поэтому
        запрошенные "5000 свечей" на деле превращались в несколько сотен.

        Теперь, если limit больше максимума одного запроса, данные докачиваются
        несколькими запросами подряд, двигаясь назад по времени через endTime,
        пока не наберётся нужное количество или у биржи не кончится история.
        """
        if interval is None:
            interval = settings.TRADE_TIMEFRAME

        all_candles: List[Dict] = []
        end_time: Optional[int] = None

        while len(all_candles) < limit:
            remaining = limit - len(all_candles)
            batch_limit = min(self.max_candles_per_request, remaining)

            batch = self._fetch_klines_batch(interval, batch_limit, end_time)
            if not batch:
                break

            oldest_time_in_batch = batch[0]["time"]

            # Защита от зацикливания, если биржа вернула тот же набор данных
            if end_time is not None and oldest_time_in_batch >= end_time:
                break

            all_candles = batch + all_candles

            # Пришло меньше, чем просили — у биржи больше нет истории
            if len(batch) < batch_limit:
                break

            end_time = oldest_time_in_batch - 1
            time.sleep(0.2)  # не долбим API запросами без пауз

        # Дедуп по времени, сортировка по возрастанию, обрезка до нужного limit
        dedup = {c["time"]: c for c in all_candles}
        sorted_candles = sorted(dedup.values(), key=lambda c: c["time"])
        if len(sorted_candles) > limit:
            sorted_candles = sorted_candles[-limit:]

        if len(sorted_candles) < limit:
            logger.warning(
                f"Запрошено {limit} свечей {self.symbol} {interval}, "
                f"получено только {len(sorted_candles)} (ограничение истории биржи)"
            )

        return sorted_candles

    def get_current_price(self) -> Optional[float]:
        try:
            resp = requests.get(f"{self.base_url}/ticker/price", params={"symbol": self.symbol}, timeout=10)
            if resp.status_code == 200:
                return float(resp.json()['price'])
        except:
            pass
        return None