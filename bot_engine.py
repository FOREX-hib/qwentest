import logging
import time
import threading
import requests
from datetime import datetime
from typing import Optional, Dict, Any

from exchange.mexc_client import MexcClient
from data.collector import DataCollector
from strategy.trading_strategy import TradingStrategy
from core.virtual_wallet import VirtualWallet
from data.external_data import ExternalDataAnalyzer
from data.enhanced_analyzer import EnhancedMarketAnalyzer
from config.settings import settings
from ml.model import EnsembleModel

logger = logging.getLogger(__name__)

class BotEngine:
    def __init__(self):
        self.client = MexcClient()
        self.collector = DataCollector(self.client)
        self.strategy = TradingStrategy()
        self.wallet = VirtualWallet(initial_balance=100.0)
        self.analyzer = ExternalDataAnalyzer()
        self.enhanced_analyzer = EnhancedMarketAnalyzer()
        self.model = EnsembleModel()
        self.is_running = False
        self.active_timeframe = settings.TRADE_TIMEFRAME
        self.last_retrain_time = None
        self._lock = threading.Lock()
        self._stop_event = threading.Event()

        # ДОБАВЛЕНО: хранение последней цены
        self.last_price = 0.0

        self.stats = {
            "last_signal": None,
            "last_prediction": None
        }

    def _enrich(self, data):
        """
        ДОБАВЛЕНО: единая точка обогащения данных внешними и расширенными
        признаками. Раньше initialize() обучал модель на "сырых" данных
        коллектора, а force_retrain()/_execute_trade_cycle() дополнительно
        прогоняли их через analyzer + enhanced_analyzer — то есть первое
        обучение и все последующие использовали РАЗНЫЙ набор фич. Теперь
        обогащение всегда выполняется одинаково.
        """
        enriched = self.analyzer.get_enriched_features(data)
        comprehensive = self.enhanced_analyzer.get_comprehensive_data(enriched)
        return comprehensive

    def initialize(self):
        if not self.client.connect():
            raise ConnectionError("Не удалось подключиться к MEXC API")
        if not self.model.load():
            logger.info("Обучение модели на исторических данных...")
            data = self.collector.collect_data(
                num_candles=settings.TRAIN_CANDLES_COUNT,
                timeframe=self.active_timeframe,
                is_training=True
            )
            if len(data) == 0:
                raise ValueError("Нет данных для обучения")
            if len(data) < settings.MIN_TRAINING_SAMPLES:
                raise ValueError(
                    f"Недостаточно данных для обучения: получено {len(data)} строк, "
                    f"требуется минимум {settings.MIN_TRAINING_SAMPLES} "
                    f"(settings.MIN_TRAINING_SAMPLES). Проверьте лимиты MEXC API, "
                    f"таймфрейм и глубину истории."
                )
            comprehensive = self._enrich(data)
            if 'signal' not in comprehensive.columns:
                raise ValueError("Колонка 'signal' потерялась при обогащении данных")
            self.model.train(comprehensive)
            self.last_retrain_time = datetime.now()
        else:
            logger.info("Модель загружена из файла")
        logger.info(f"Бот инициализирован | Баланс: ${self.wallet.balance:.2f}")

    def start(self):
        if self.is_running:
            return False
        self.is_running = True
        self._stop_event.clear()
        self.trade_thread = threading.Thread(target=self._trade_loop, daemon=True)
        self.trade_thread.start()
        self.keepalive_thread = threading.Thread(target=self._keepalive_loop, daemon=True)
        self.keepalive_thread.start()
        logger.info("Торговый цикл запущен")
        return True

    def stop(self):
        self.is_running = False
        self._stop_event.set()
        logger.info("Бот остановлен")

    def _keepalive_loop(self):
        while not self._stop_event.is_set():
            try:
                requests.get(settings.KEEPALIVE_URL, timeout=5)
            except:
                pass
            time.sleep(30)

    def _trade_loop(self):
        while not self._stop_event.is_set():
            try:
                self.check_retrain()
                self._execute_trade_cycle()
            except Exception as e:
                logger.error(f"Ошибка в цикле: {e}", exc_info=True)
            time.sleep(60)

    def check_retrain(self):
        now = datetime.now()
        if self.last_retrain_time is None:
            self.last_retrain_time = now
            return
        if (now - self.last_retrain_time).total_seconds() / 3600 >= settings.RETRAIN_EVERY_HOURS:
            logger.info("Плановое переобучение...")
            self.force_retrain()
            self.last_retrain_time = now

    def check_adaptive_timeframe(self, fresh_data):
        if len(fresh_data) < 20:
            return
        vol = fresh_data['close'].pct_change().tail(20).std()
        if vol < 0.001 and self.active_timeframe != '5m':
            logger.info(f"Низкая волатильность ({vol:.4f}) → переключение на 5m")
            self.active_timeframe = '5m'
        elif vol > 0.003 and self.active_timeframe != '15m':
            logger.info(f"Волатильность выросла ({vol:.4f}) → возврат на 15m")
            self.active_timeframe = '15m'

    def _execute_trade_cycle(self):
        # ИЗМЕНЕНО: было num_candles=100. Признак sma_200 в enhanced_analyzer
        # требует минимум 200 баров — на 100 барах он всегда был NaN/0, то есть
        # фактически не работал на инференсе, даже если участвовал в обучении.
        fresh_data = self.collector.collect_data(
            num_candles=settings.LIVE_CANDLES_COUNT,
            timeframe=self.active_timeframe
        )
        if len(fresh_data) == 0:
            logger.warning("Нет данных")
            return

        self.check_adaptive_timeframe(fresh_data)

        # Добавляем внешние и комплексные признаки (та же функция, что и при обучении)
        fresh_data = self._enrich(fresh_data)

        current_price = fresh_data.iloc[-1]["close"]
        # ДОБАВЛЕНО: сохраняем текущую цену
        self.last_price = current_price

        prediction = self.model.predict(fresh_data)
        confidence = prediction["confidence"]

        # УЛУЧШЕНИЕ: динамические пороги на основе волатильности (ATR)
        buy_threshold = 0.60
        sell_threshold = 0.40
        if 'atr' in fresh_data.columns and len(fresh_data) >= 50:
            current_atr = fresh_data['atr'].iloc[-1]
            avg_atr = fresh_data['atr'].tail(50).mean()
            if avg_atr > 0:
                vol_ratio = current_atr / avg_atr
                if vol_ratio > 1.2:
                    buy_threshold = 0.65
                    sell_threshold = 0.35
                elif vol_ratio < 0.8:
                    buy_threshold = 0.55
                    sell_threshold = 0.45

        # Определяем сырой сигнал на основе порогов
        if confidence > buy_threshold:
            raw_action = "buy"
        elif confidence < sell_threshold:
            raw_action = "sell"
        else:
            raw_action = "hold"

        # УЛУЧШЕНИЕ: фильтр по тренду
        if raw_action in ["buy", "sell"]:
            if not self.strategy.filter_by_trend(fresh_data, raw_action):
                raw_action = "hold"
                logger.debug(f"Сигнал {raw_action} отклонён фильтром тренда")

        signal = {"action": raw_action, "confidence": confidence}

        logger.info(f"Сигнал: {signal['action']} (conf: {confidence:.2%}) | Цена: ${current_price:.2f}")

        # Управление позициями (с блокировкой)
        with self._lock:
            open_positions = self.wallet.get_open_positions()
            now = datetime.now()
            for pos in open_positions[:]:  # копия
                entry = pos["entry_price"]
                side = pos["side"]
                if side == "buy":
                    pnl_pct = (current_price - entry) / entry
                else:  # sell
                    pnl_pct = (entry - current_price) / entry

                # ДОБАВЛЕНО: время удержания позиции
                try:
                    opened_at = datetime.fromisoformat(pos["timestamp"])
                    hold_hours = (now - opened_at).total_seconds() / 3600
                except (KeyError, ValueError):
                    hold_hours = 0

                if pnl_pct <= -settings.STOP_LOSS_PCT / 100:
                    logger.info(f"Стоп-лосс для {pos['id']} (PnL: {pnl_pct:.2%})")
                    self.wallet.close_position(pos["id"], current_price)
                elif pnl_pct >= settings.TAKE_PROFIT_PCT / 100:
                    logger.info(f"Тейк-профит для {pos['id']} (PnL: {pnl_pct:.2%})")
                    self.wallet.close_position(pos["id"], current_price)
                elif hold_hours >= settings.MAX_POSITION_HOLD_HOURS:
                    # ДОБАВЛЕНО: защита от "вечной" позиции, если ни SL, ни TP
                    # не сработали (например, цена стоит на месте, а модель
                    # уверенно держит один и тот же сигнал много циклов подряд).
                    # Пока позиция открыта, новую сделку открыть нельзя —
                    # без этой защиты бот может застрять навсегда.
                    logger.info(
                        f"Тайм-аут удержания для {pos['id']} "
                        f"({hold_hours:.1f}ч >= {settings.MAX_POSITION_HOLD_HOURS}ч, PnL: {pnl_pct:.2%})"
                    )
                    self.wallet.close_position(pos["id"], current_price)

            # Открытие новой, если нет открытых и сигнал не hold
            open_positions = self.wallet.get_open_positions()  # обновили после возможных закрытий выше
            if signal["action"] in ["buy", "sell"] and len(open_positions) == 0:
                balance = self.wallet.balance
                if balance > 0:
                    size = self.strategy.calculate_position_size(balance, confidence)
                    pos = self.wallet.open_position(signal["action"], current_price, size)
                    if pos:
                        logger.info(f"Открыта {signal['action']} на ${size:.2f}")

        # ИЗМЕНЕНО: сохраняем last_prediction только для торговых сигналов (не hold)
        if signal["action"] != "hold":
            self.stats["last_signal"] = signal
            self.stats["last_prediction"] = prediction
        # Если hold – не перезаписываем, чтобы сохранить последний торговый сигнал

    def get_status(self) -> dict:
        with self._lock:
            wallet_stats = self.wallet.get_stats()
            # ДОБАВЛЕНО: список открытых позиций с расчётом PnL на текущую цену
            open_positions = self.wallet.get_open_positions()
            # Добавляем текущую цену и PnL в каждую позицию
            for pos in open_positions:
                pos["current_price"] = self.last_price
                entry = pos["entry_price"]
                side = pos["side"]
                if side == "buy":
                    pos["pnl_pct"] = (self.last_price - entry) / entry if self.last_price else 0
                else:
                    pos["pnl_pct"] = (entry - self.last_price) / entry if self.last_price else 0
                pos["pnl_usdt"] = pos["amount_usdt"] * pos["pnl_pct"] if self.last_price else 0

            return {
                "is_running": self.is_running,
                "balance": wallet_stats["current_balance"],
                "initial_balance": wallet_stats["initial_balance"],
                "roi": wallet_stats["roi"],
                "total_trades": wallet_stats["total_trades"],
                "wins": wallet_stats["wins"],
                "losses": wallet_stats["losses"],
                "win_rate": wallet_stats["win_rate"],
                "total_pnl": wallet_stats["total_pnl"],
                # ИЗМЕНЕНО: теперь возвращаем список открытых позиций (вместо количества)
                "open_positions": open_positions,
                # ДОБАВЛЕНО: количество открытых позиций для удобства
                "open_positions_count": len(open_positions),
                "model_trained": self.model.is_trained,
                "last_signal": self.stats.get("last_signal"),
                "last_prediction": self.stats.get("last_prediction"),
                "last_retrain": self.last_retrain_time.isoformat() if self.last_retrain_time else None,
                "active_timeframe": self.active_timeframe,
                "trades": self.wallet.get_trade_history(),
                # ДОБАВЛЕНО: текущая цена
                "current_price": self.last_price
            }

    def force_retrain(self) -> dict:
        logger.info("Принудительное переобучение...")
        data = self.collector.collect_data(
            num_candles=settings.TRAIN_CANDLES_COUNT,
            timeframe=self.active_timeframe,
            is_training=True
        )
        if len(data) == 0:
            logger.error("Нет данных для переобучения")
            return {"trained": False}
        if len(data) < settings.MIN_TRAINING_SAMPLES:
            logger.warning(
                f"⚠️ Недостаточно данных для переобучения: {len(data)} < "
                f"{settings.MIN_TRAINING_SAMPLES}. Переобучение отменено, "
                f"используется текущая модель."
            )
            return {"trained": False, "reason": "insufficient_data", "samples": len(data)}

        comprehensive = self._enrich(data)
        if 'signal' in comprehensive.columns:
            self.model.train(comprehensive)
            self.last_retrain_time = datetime.now()
            return {"trained": True, "samples": len(comprehensive)}
        return {"trained": False}