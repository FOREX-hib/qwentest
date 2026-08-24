import logging
import json
import os
from datetime import datetime
import threading

logger = logging.getLogger(__name__)

class VirtualWallet:
    _id_counter = 0
    _lock = threading.Lock()

    def __init__(self, initial_balance: float = 100.0):
        self.balance = initial_balance
        self.initial_balance = initial_balance
        self.positions = []
        self.trade_history = []
        self.wallet_file = "storage/virtual_wallet.json"
        self._id_counter = 0
        self.load()

    def _next_id(self):
        with self._lock:
            self._id_counter += 1
            return self._id_counter

    def open_position(self, side: str, entry_price: float, amount_usdt: float) -> dict:
        if amount_usdt > self.balance:
            logger.error(f"Недостаточно средств: {self.balance:.2f} < {amount_usdt:.2f}")
            return None
        pos = {
            "id": self._next_id(),
            "side": side,
            "entry_price": entry_price,
            "amount_usdt": amount_usdt,
            "timestamp": datetime.now().isoformat(),
            "status": "open"
        }
        self.positions.append(pos)
        self.balance -= amount_usdt
        self.save()
        return pos

    def close_position(self, position_id: int, current_price: float) -> dict:
        pos = None
        for p in self.positions:
            if p["id"] == position_id and p["status"] == "open":
                pos = p
                break
        if not pos:
            logger.error(f"Позиция {position_id} не найдена")
            return None

        side = pos["side"]
        entry = pos["entry_price"]
        if side == "buy":
            pnl_pct = (current_price - entry) / entry
        else:
            pnl_pct = (entry - current_price) / entry
        pnl_usdt = pos["amount_usdt"] * pnl_pct
        self.balance += pos["amount_usdt"] + pnl_usdt
        if self.balance < 0:
            self.balance = 0
        pos["status"] = "closed"
        pos["exit_price"] = current_price
        pos["pnl_usdt"] = pnl_usdt
        pos["pnl_pct"] = pnl_pct
        pos["closed_at"] = datetime.now().isoformat()

        self.positions.remove(pos)
        self.trade_history.append(pos)
        self.save()
        return pos

    def get_open_positions(self) -> list:
        return [p for p in self.positions if p["status"] == "open"]

    def get_trade_history(self) -> list:
        return self.trade_history[-20:]

    def get_stats(self) -> dict:
        total = len(self.trade_history)
        wins = sum(1 for t in self.trade_history if t.get("pnl_usdt", 0) > 0)
        losses = sum(1 for t in self.trade_history if t.get("pnl_usdt", 0) < 0)
        total_pnl = sum(t.get("pnl_usdt", 0) for t in self.trade_history)
        win_rate = (wins / total * 100) if total > 0 else 0
        roi = ((self.balance - self.initial_balance) / self.initial_balance * 100) if self.initial_balance > 0 else 0
        return {
            "total_trades": total,
            "wins": wins,
            "losses": losses,
            "win_rate": win_rate,
            "total_pnl": total_pnl,
            "current_balance": self.balance,
            "initial_balance": self.initial_balance,
            "roi": roi
        }

    def save(self):
        os.makedirs("storage", exist_ok=True)
        with open(self.wallet_file, 'w', encoding='utf-8') as f:
            json.dump({
                "balance": self.balance,
                "initial_balance": self.initial_balance,
                "positions": self.positions,
                "trade_history": self.trade_history,
                "_id_counter": self._id_counter
            }, f, indent=2, ensure_ascii=False)

    def load(self):
        if os.path.exists(self.wallet_file):
            try:
                with open(self.wallet_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                self.balance = data.get("balance", self.initial_balance)
                self.initial_balance = data.get("initial_balance", self.initial_balance)
                self.positions = data.get("positions", [])
                self.trade_history = data.get("trade_history", [])
                self._id_counter = data.get("_id_counter", 0)
            except Exception as e:
                logger.error(f"Ошибка загрузки кошелька: {e}")