import sys
import threading
import time
import logging
from flask import Flask, render_template, jsonify, request
from config.settings import settings
from core.bot_engine import BotEngine

# ИСПРАВЛЕНО: на Windows консоль по умолчанию использует cp1251, а в логах
# (например ml/model.py) используются эмодзи (✅🧠🌲💾⚠️❌). Без UTF-8 это
# роняет логирование с UnicodeEncodeError на каждой такой строке (см.
# "--- Logging error ---" в bot.log) — само приложение не падает, но лог
# засоряется трейсбеками и реальные ошибки в нём легко потерять.
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

# Настройка логирования в файл
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("bot.log", encoding="utf-8"),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

app = Flask(__name__)
bot_engine = None
bot_thread = None

def start_bot():
    global bot_engine
    try:
        logger.info("Инициализация бота...")
        bot_engine = BotEngine()
        bot_engine.initialize()
        bot_engine.start()
        logger.info("Бот запущен")
    except Exception as e:
        logger.error(f"Ошибка запуска бота: {e}", exc_info=True)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/status')
def get_status():
    if bot_engine:
        try:
            return jsonify(bot_engine.get_status())
        except Exception as e:
            return jsonify({"error": str(e)}), 500
    return jsonify({"error": "Bot not running", "is_running": False}), 500

@app.route('/api/start', methods=['POST'])
def start_api():
    global bot_engine, bot_thread
    if bot_engine and bot_engine.is_running:
        return jsonify({"status": "already_running"})
    if bot_thread and bot_thread.is_alive():
        # если поток уже есть, но бот не запущен – перезапустим
        pass
    bot_thread = threading.Thread(target=start_bot, daemon=True)
    bot_thread.start()
    return jsonify({"status": "starting"})

@app.route('/api/stop', methods=['POST'])
def stop_api():
    global bot_engine
    if bot_engine:
        bot_engine.stop()
        return jsonify({"status": "stopped"})
    return jsonify({"status": "not_found"})

@app.route('/api/retrain', methods=['POST'])
def retrain_api():
    if bot_engine:
        try:
            result = bot_engine.force_retrain()
            return jsonify(result)
        except Exception as e:
            return jsonify({"error": str(e)}), 500
    return jsonify({"error": "Bot not running"}), 500

if __name__ == '__main__':
    # Автозапуск можно включить/отключить по желанию
    # start_bot()
    logger.info("Веб-панель: http://127.0.0.1:5000")
    app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)