import numpy as np
import pandas as pd
import logging
import os
import json
import joblib
import warnings

# Отключаем лишние варнинги TF
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2' 
warnings.filterwarnings("ignore")

try:
    import tensorflow as tf
    from tensorflow.keras.models import Sequential, load_model
    # УЛУЧШЕНИЕ: добавляем новые слои
    from tensorflow.keras.layers import LSTM, Dense, Dropout, Input, BatchNormalization, Bidirectional
    from tensorflow.keras.callbacks import EarlyStopping
    from tensorflow.keras.regularizers import l2
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False
    logging.warning("⚠️ TensorFlow не найден. Используется fallback.")

from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
# ДОБАВЛЕНО: честные метрики качества вместо голой accuracy + веса классов для LSTM
from sklearn.metrics import precision_recall_fscore_support
from sklearn.utils.class_weight import compute_class_weight

logger = logging.getLogger(__name__)

MODEL_DIR = "storage"
LSTM_MODEL_PATH = os.path.join(MODEL_DIR, "lstm_model.keras")
META_PATH = os.path.join(MODEL_DIR, "model_meta.json")
SCALER_PATH = os.path.join(MODEL_DIR, "scaler.pkl")

# Выше этого порога accuracy на финансовых данных считается подозрительной
SUSPICIOUS_ACCURACY_THRESHOLD = 0.97

class EnsembleModel:
    def __init__(self):
        self.lstm_model = None
        self.rf_model = None
        self.scaler = StandardScaler()
        self.imputer = SimpleImputer(strategy='median')
        
        self.is_trained = False
        self.feature_columns = []
        self.time_steps = 10
        
        if not TF_AVAILABLE:
            logger.error("❌ CRITICAL: TensorFlow не установлен!")

    def _prepare_data(self, df):
        """Очистка и подготовка данных"""
        # Проверка наличия целевой колонки
        if 'signal' not in df.columns:
            raise ValueError("❌ Колонка 'signal' не найдена в данных")
        
        # Исключаем нечисловые и целевые колонки
        exclude = ['time', 'target', 'price_change', 'signal', 'open', 'high', 'low', 'close', 'volume']
        features = [c for c in df.columns if c not in exclude and np.issubdtype(df[c].dtype, np.number)]
        
        if not features:
            raise ValueError("❌ Нет числовых признаков для обучения")
        
        self.feature_columns = features
        X = df[features].values
        y = df['signal'].values
        
        # Проверка значений target
        unique_values = np.unique(y)
        if not set(unique_values).issubset({0, 1}):
            logger.warning(f"⚠️ Target содержит не только 0 и 1: {unique_values}")
            # Приводим к бинарному виду
            y = (y > 0.5).astype(int)

        # ДОБАВЛЕНО: логирование баланса классов. Это ключевая диагностика —
        # accuracy на несбалансированных данных вводит в заблуждение (модель
        # может показывать 100%, просто всегда предсказывая класс большинства).
        y_int = y.astype(int)
        counts = np.bincount(y_int, minlength=2)
        total = len(y_int)
        if total > 0:
            minority_ratio = counts.min() / total
            logger.info(
                f"Баланс классов перед обучением: 0={counts[0]} ({counts[0] / total:.1%}), "
                f"1={counts[1]} ({counts[1] / total:.1%}), всего {total} строк"
            )
            if minority_ratio < 0.05:
                logger.warning(
                    f"⚠️ Сильный дисбаланс классов (минорный класс {minority_ratio:.1%}). "
                    f"Ориентируйтесь на precision/recall для класса-меньшинства, "
                    f"а не на общую accuracy."
                )
        
        # Проверка на NaN/Inf
        if np.isnan(X).any() or np.isinf(X).any():
            logger.warning("⚠️ Обнаружены NaN/Inf в данных, применяем imputation")
        
        # Imputation & Scaling
        X = self.imputer.fit_transform(X)
        X = self.scaler.fit_transform(X)
        
        return X, y

    # УЛУЧШЕННАЯ АРХИТЕКТУРА LSTM (сохранён интерфейс метода)
    def create_lstm_model(self, input_shape):
        """
        Архитектура нейросети с улучшениями:
        - Bidirectional LSTM для учёта контекста в обе стороны
        - BatchNormalization для стабилизации обучения
        - L2-регуляризация для снижения переобучения
        - Больше нейронов и dropout
        """
        model = Sequential([
            Input(shape=input_shape),
            Bidirectional(LSTM(128, return_sequences=True)),
            BatchNormalization(),
            Dropout(0.3),
            Bidirectional(LSTM(64)),
            BatchNormalization(),
            Dropout(0.3),
            Dense(32, activation='relu', kernel_regularizer=l2(0.001)),
            Dropout(0.2),
            Dense(1, activation='sigmoid')
        ])
        model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
        return model

    def _create_sequences(self, X, y):
        """Создание последовательностей для LSTM"""
        X_seq, y_seq = [], []
        for i in range(self.time_steps, len(X)):
            X_seq.append(X[i-self.time_steps:i])
            y_seq.append(y[i])
        
        if not X_seq:
            logger.warning("⚠️ Недостаточно данных для создания последовательностей")
            return np.array([]), np.array([])
        
        return np.array(X_seq), np.array(y_seq)

    def fit(self, df, y=None):
        """Обучение модели"""
        if not TF_AVAILABLE:
            logger.error("❌ TensorFlow не доступен для обучения")
            return
        
        logger.info("🧠 Начало обучения модели...")
        
        # Подготовка данных
        if isinstance(df, pd.DataFrame):
            X, y = self._prepare_data(df)
        else:
            X, y = df, y
            X = self.imputer.fit_transform(X)
            X = self.scaler.fit_transform(X)
        
        # Разделение на train/val для оценки (shuffle=False — важно для
        # временных рядов, иначе получим утечку данных между train и val)
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=0.2, random_state=42, shuffle=False
        )
        
        # 1. Обучение LSTM
        logger.info(f"🧠 Обучение LSTM (Sequence: {self.time_steps})...")
        
        X_train_seq, y_train_seq = self._create_sequences(X_train, y_train)
        X_val_seq, y_val_seq = self._create_sequences(X_val, y_val)
        
        if len(X_train_seq) > 0:
            # ДОБАВЛЕНО: предупреждение о слишком малом объёме обучающих
            # последовательностей — большая Bidirectional LSTM на таком
            # объёме легко переобучается.
            if len(X_train_seq) < 200:
                logger.warning(
                    f"⚠️ Только {len(X_train_seq)} обучающих последовательностей у LSTM — "
                    f"модель такого размера на таком объёме данных легко переобучается, "
                    f"доверяйте её сигналам с осторожностью."
                )

            self.lstm_model = self.create_lstm_model((X_train_seq.shape[1], X_train_seq.shape[2]))
            
            early_stop = EarlyStopping(
                monitor='val_loss', 
                patience=5, 
                restore_best_weights=True,
                verbose=0
            )

            # ДОБАВЛЕНО: веса классов для LSTM (раньше балансировка была
            # только у RandomForest через class_weight='balanced', LSTM
            # обучался без учёта дисбаланса классов вообще).
            unique_train_classes = np.unique(y_train_seq)
            class_weight_dict = None
            if len(unique_train_classes) > 1:
                weights = compute_class_weight(
                    class_weight='balanced', classes=unique_train_classes, y=y_train_seq
                )
                class_weight_dict = dict(zip(unique_train_classes.tolist(), weights.tolist()))
            else:
                logger.warning(
                    "⚠️ В обучающей выборке LSTM присутствует только один класс — "
                    "модель не сможет научиться различать buy/sell."
                )
            
            history = self.lstm_model.fit(
                X_train_seq, y_train_seq,
                validation_data=(X_val_seq, y_val_seq) if len(X_val_seq) > 0 else None,
                epochs=30,
                batch_size=32,
                verbose=0,
                callbacks=[early_stop],
                class_weight=class_weight_dict
            )
            
            # Оценка на валидации
            if len(X_val_seq) > 0:
                loss, accuracy = self.lstm_model.evaluate(X_val_seq, y_val_seq, verbose=0)
                # ДОБАВЛЕНО: precision/recall/F1 — честнее accuracy при дисбалансе классов
                y_pred_lstm = (self.lstm_model.predict(X_val_seq, verbose=0) > 0.5).astype(int).ravel()
                precision, recall, f1, _ = precision_recall_fscore_support(
                    y_val_seq, y_pred_lstm, average='binary', zero_division=0
                )
                logger.info(
                    f"✅ LSTM обучена. Val Accuracy: {accuracy:.2%} | "
                    f"Precision: {precision:.2%} | Recall: {recall:.2%} | F1: {f1:.2%}"
                )
                if accuracy >= SUSPICIOUS_ACCURACY_THRESHOLD:
                    logger.warning(
                        f"⚠️ Подозрительно высокая точность LSTM (>={SUSPICIOUS_ACCURACY_THRESHOLD:.0%}). "
                        f"На финансовых данных это почти всегда признак дисбаланса классов "
                        f"или нехватки данных для валидации, а не реального качества модели."
                    )
            else:
                logger.info("✅ LSTM обучена (без валидации)")
        else:
            logger.warning("⚠️ Недостаточно данных для LSTM.")

        # 2. Обучение RF (используем те же данные для ансамбля)
        logger.info("🌲 Обучение Random Forest...")
        self.rf_model = RandomForestClassifier(
            n_estimators=100, 
            max_depth=10, 
            random_state=42,
            class_weight='balanced'
        )
        
        # Для RF используем все данные (без последовательностей)
        self.rf_model.fit(X_train, y_train)
        
        # Оценка RF
        rf_score = self.rf_model.score(X_val, y_val)
        # ДОБАВЛЕНО: precision/recall/F1 для RF
        y_pred_rf = self.rf_model.predict(X_val)
        precision_rf, recall_rf, f1_rf, _ = precision_recall_fscore_support(
            y_val, y_pred_rf, average='binary', zero_division=0
        )
        logger.info(
            f"✅ Random Forest обучен. Val Accuracy: {rf_score:.2%} | "
            f"Precision: {precision_rf:.2%} | Recall: {recall_rf:.2%} | F1: {f1_rf:.2%}"
        )
        if rf_score >= SUSPICIOUS_ACCURACY_THRESHOLD:
            logger.warning(
                f"⚠️ Подозрительно высокая точность Random Forest (>={SUSPICIOUS_ACCURACY_THRESHOLD:.0%}). "
                f"Перепроверьте баланс классов и объём данных, прежде чем доверять сигналам."
            )

        self.is_trained = True
        self.save()
        logger.info("✅ Модель успешно обучена и сохранена")

    def predict(self, df):
        """Предсказание"""
        if not self.is_trained or not TF_AVAILABLE:
            logger.warning("⚠️ Модель не обучена или TF недоступен")
            return {"action": "hold", "confidence": 0.5}

        try:
            # Проверка входных данных
            if not isinstance(df, pd.DataFrame):
                logger.error("❌ Входные данные должны быть DataFrame")
                return {"action": "hold", "confidence": 0.5}
            
            # Проверка наличия колонок
            missing = set(self.feature_columns) - set(df.columns)
            if missing:
                logger.error(f"❌ Пропущены колонки: {missing}")
                return {"action": "hold", "confidence": 0.5}

            # Извлечение признаков
            X_live = df[self.feature_columns].values
            
            # Проверка на NaN/Inf
            if np.isnan(X_live).any() or np.isinf(X_live).any():
                logger.warning("⚠️ Обнаружены NaN/Inf в данных, применяем imputation")
                X_live = np.nan_to_num(X_live, nan=0.0, posinf=1e6, neginf=-1e6)
            
            # Imputation & Scaling
            X_live = self.imputer.transform(X_live)
            X_live = self.scaler.transform(X_live)

            # --- LSTM Prediction ---
            lstm_prob = 0.5
            if self.lstm_model and len(X_live) >= self.time_steps:
                try:
                    seq = X_live[-self.time_steps:]
                    seq = seq.reshape((1, self.time_steps, seq.shape[1]))
                    lstm_prob = self.lstm_model.predict(seq, verbose=0)[0][0]
                    # Проверка на корректность
                    if np.isnan(lstm_prob) or np.isinf(lstm_prob):
                        lstm_prob = 0.5
                except Exception as e:
                    logger.error(f"❌ Ошибка LSTM предсказания: {e}")
                    lstm_prob = 0.5
            
            # --- RF Prediction ---
            rf_prob = 0.5
            if self.rf_model and len(X_live) > 0:
                try:
                    last_row = X_live[-1:].reshape(1, -1)
                    rf_probs = self.rf_model.predict_proba(last_row)
                    if rf_probs.shape[1] > 1:
                        rf_prob = rf_probs[0][1]
                    else:
                        rf_prob = rf_probs[0][0]
                    # Проверка на корректность
                    if np.isnan(rf_prob) or np.isinf(rf_prob):
                        rf_prob = 0.5
                except Exception as e:
                    logger.error(f"❌ Ошибка RF предсказания: {e}")
                    rf_prob = 0.5

            # --- Ensemble Logic ---
            # Если LSTM не обучился, используем только RF
            if self.lstm_model is None:
                final_prob = rf_prob
            else:
                final_prob = (0.7 * lstm_prob) + (0.3 * rf_prob)
            
            # Клиппинг для безопасности
            final_prob = np.clip(final_prob, 0.0, 1.0)
            
            # Определение действия (исправлено на buy/sell)
            if final_prob > 0.60:
                return {
                    "action": "buy",
                    "confidence": float(final_prob),
                    "probability": float(final_prob)
                }
            elif final_prob < 0.40:
                return {
                    "action": "sell",
                    "confidence": float(1 - final_prob),
                    "probability": float(final_prob)
                }
            else:
                return {
                    "action": "hold",
                    "confidence": 0.5,
                    "probability": float(final_prob)
                }

        except Exception as e:
            logger.error(f"❌ Ошибка предсказания: {e}", exc_info=True)
            return {"action": "hold", "confidence": 0.5}

    def save(self):
        """Сохранение модели"""
        try:
            os.makedirs(MODEL_DIR, exist_ok=True)
            
            if self.lstm_model:
                self.lstm_model.save(LSTM_MODEL_PATH)
                logger.info("💾 LSTM модель сохранена")
            
            # Сохраняем RF, Scaler, Imputer
            if self.rf_model:
                joblib.dump({
                    'rf': self.rf_model,
                    'scaler': self.scaler,
                    'imputer': self.imputer
                }, SCALER_PATH)
                logger.info("💾 Scaler и Imputer сохранены")

            meta = {
                "feature_columns": self.feature_columns,
                "time_steps": self.time_steps,
                "is_trained": self.is_trained
            }
            with open(META_PATH, 'w') as f:
                json.dump(meta, f, indent=2)
            
            logger.info("💾 Метаданные сохранены")
            
        except Exception as e:
            logger.error(f"❌ Ошибка сохранения модели: {e}")

    def load(self):
        """Загрузка модели"""
        if not os.path.exists(LSTM_MODEL_PATH) or not os.path.exists(META_PATH):
            logger.warning("⚠️ Файлы модели не найдены")
            return False
        
        try:
            # Load Meta
            with open(META_PATH, 'r') as f:
                meta = json.load(f)
                self.feature_columns = meta.get('feature_columns', [])
                self.time_steps = meta.get('time_steps', 10)
                self.is_trained = meta.get('is_trained', False)

            # Load LSTM
            if TF_AVAILABLE and os.path.exists(LSTM_MODEL_PATH):
                try:
                    self.lstm_model = load_model(LSTM_MODEL_PATH)
                    logger.info("✅ LSTM модель загружена")
                except Exception as e:
                    logger.error(f"❌ Ошибка загрузки LSTM: {e}")
                    self.lstm_model = None
            
            # Load Others
            if os.path.exists(SCALER_PATH):
                try:
                    data = joblib.load(SCALER_PATH)
                    self.rf_model = data.get('rf')
                    self.scaler = data.get('scaler')
                    self.imputer = data.get('imputer')
                    
                    if self.rf_model:
                        logger.info("✅ Random Forest модель загружена")
                    if self.scaler:
                        logger.info("✅ Scaler загружен")
                    if self.imputer:
                        logger.info("✅ Imputer загружен")
                        
                except Exception as e:
                    logger.error(f"❌ Ошибка загрузки scaler: {e}")
                    return False
            
            # Проверка успешности загрузки
            if self.rf_model and self.scaler and self.imputer:
                self.is_trained = True
                logger.info("✅ Модель успешно загружена")
                return True
            else:
                logger.warning("⚠️ Модель загружена не полностью")
                return False
                
        except Exception as e:
            logger.error(f"❌ Ошибка загрузки модели: {e}", exc_info=True)
            return False

    def train(self, df):
        """Алиас для совместимости с bot_engine"""
        return self.fit(df)

    def predict_proba(self, df):
        """Возвращает вероятности для каждого класса"""
        result = self.predict(df)
        if result['action'] == 'buy':
            return {'class_0': 1 - result['probability'], 'class_1': result['probability']}
        elif result['action'] == 'sell':
            return {'class_0': result['probability'], 'class_1': 1 - result['probability']}
        else:
            return {'class_0': 0.5, 'class_1': 0.5}

    def get_feature_importance(self):
        """Возвращает важность признаков из Random Forest"""
        if self.rf_model and hasattr(self.rf_model, 'feature_importances_'):
            importance = self.rf_model.feature_importances_
            return dict(zip(self.feature_columns, importance))
        return None