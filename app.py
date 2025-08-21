from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np
import json
import os
import joblib
import xgboost as xgb
import lightgbm as lgb # 雖然您主要要求XGBoost，但LightGBM仍是高效模型，可保留或移除
from collections import defaultdict
import random # 依然保留random用於模擬數據，但不會在啟動時自動生成

# 移除 TensorFlow 和 Keras 相關導入，因為不再使用 LSTM 模型
# import tensorflow as tf
# from tensorflow.keras.models import Model, load_model
# from tensorflow.keras.layers import Input, LSTM, Dense, concatenate, Dropout
# from tensorflow.keras.utils import to_categorical

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.utils.class_weight import compute_class_weight

app = Flask(__name__)

# ====== CORS 配置 (保持兼容CodePen子域名) ======
CORS(app, origins=[
    "https://cdpn.io",
    "https://*.codepen.io", # 涵蓋所有 CodePen 子域名
    "http://localhost:*",
    "http://127.0.0.1:*"
], methods=["GET", "POST", "DELETE", "OPTIONS"], allow_headers=["Content-Type", "Authorization"])


# 全域變數 - 模型和標籤編碼器
# ml_model_lstm = None # 移除 LSTM 模型變數
ml_model_xgboost = None
ml_model_lightgbm = None # 根據您的需求，您可以選擇移除此行及相關的LightGBM代碼
ml_label_encoder = None
feature_scaler = None

# 模型檔案路徑
# MODEL_FILE_LSTM = 'baccarat_ml_model_lstm.h5' # 移除 LSTM 模型檔案路徑
MODEL_FILE_XGBOOST = 'baccarat_ml_model_xgboost.json'
MODEL_FILE_LIGHTGBM = 'baccarat_ml_model_lightgbm.txt' # 如果不使用LightGBM，此行可移除
MODEL_FILE_ENCODER = 'baccarat_ml_label_encoder.joblib'
MODEL_FILE_SCALER = 'baccarat_ml_feature_scaler.joblib'

LOOK_BACK = 10 # 增加回溯步長以捕捉更多模式，用於基礎序列特徵
game_history_backend = [] # 用於模擬後端歷史數據的全局變量，現在不再自動初始化虛擬數據

# --- 馬可夫鏈模型 ---
MARKOV_LOOK_BACK = 3 # 調整馬可夫鏈的回溯深度，可根據數據量調整
markov_chain_model = defaultdict(lambda: defaultdict(int))

def update_markov_chain(history_data):
    """根據歷史數據更新馬可夫鏈模型。"""
    global markov_chain_model
    markov_chain_model = defaultdict(lambda: defaultdict(int)) # 每次訓練前重置

    if len(history_data) < MARKOV_LOOK_BACK + 1:
        return

    for i in range(len(history_data) - MARKOV_LOOK_BACK):
        current_state = tuple(history_data[i : i + MARKOV_LOOK_BACK]) # 使用 tuple 作為狀態鍵
        next_state = history_data[i + MARKOV_LOOK_BACK]
        markov_chain_model[current_state][next_state] += 1

def predict_markov_chain(history_slice):
    """使用馬可夫鏈模型預測下一個結果的機率。"""
    if len(history_slice) < MARKOV_LOOK_BACK:
        return {'B': 1/3, 'P': 1/3, 'T': 1/3} # 數據不足時返回均等機率

    current_state = tuple(history_slice[-MARKOV_LOOK_BACK:])
    
    if current_state not in markov_chain_model:
        return {'B': 1/3, 'P': 1/3, 'T': 1/3} # 未知狀態返回均等機率

    transitions = markov_chain_model[current_state]
    total_transitions = sum(transitions.values())

    if total_transitions == 0:
        return {'B': 1/3, 'P': 1/3, 'T': 1/3}

    probabilities = {
        outcome: count / total_transitions
        for outcome, count in transitions.items()
    }

    # 確保所有結果都有機率，如果沒有則補 0
    for outcome in ['B', 'P', 'T']:
        if outcome not in probabilities:
            probabilities[outcome] = 0.0

    return probabilities

# --- 百家樂俚語特徵工程函數 (新增！) ---
def is_pattern_long_run(history_slice, min_len=5):
    """判斷是否為「長龍」：連續出現相同結果（B或P）。"""
    if len(history_slice) < min_len:
        return 0
    last_outcome = history_slice[-1]
    if last_outcome == 'T': # 和局不計入長龍
        return 0
    
    count = 0
    for i in range(1, len(history_slice) + 1):
        if history_slice[-i] == last_outcome:
            count += 1
        else:
            break
    return 1 if count >= min_len else 0 # 返回是否為長龍 (1或0)

def is_pattern_single_jump(history_slice, min_len=4):
    """判斷是否為「單跳」：B P B P 或 P B P B。"""
    if len(history_slice) < min_len:
        return 0
    
    is_single_jump = True
    for i in range(1, min_len):
        if history_slice[-i] == history_slice[-(i+1)]:
            is_single_jump = False
            break
    # 確保沒有T
    if 'T' in history_slice[-min_len:]:
        is_single_jump = False
            
    return 1 if is_single_jump else 0

def is_pattern_double_jump(history_slice, min_len=6):
    """判斷是否為「雙跳」：B B P P B B 或 P P B B P P。"""
    if len(history_slice) < min_len:
        return 0
    
    # 模式: X X Y Y X X ...
    # 檢查最近6個結果是否符合 A A B B A A
    pattern = history_slice[-min_len:]
    if len(pattern) != min_len: return 0

    if pattern[0] == pattern[1] and \
       pattern[2] == pattern[3] and \
       pattern[4] == pattern[5] and \
       pattern[0] == pattern[4] and \
       pattern[1] == pattern[5] and \
       pattern[0] != pattern[2] and \
       'T' not in pattern:
        return 1
    return 0

def is_pattern_two_in_a_row_one_off(history_slice, min_len=6):
    """判斷是否為「一房兩廳」：B B P B B P 或 P P B P P B。"""
    if len(history_slice) < min_len:
        return 0

    pattern = history_slice[-min_len:]
    if len(pattern) != min_len: return 0

    # 檢查是否為 A A B A A B
    if pattern[0] == pattern[1] and \
       pattern[0] == pattern[3] and \
       pattern[0] == pattern[4] and \
       pattern[2] == pattern[5] and \
       pattern[0] != pattern[2] and \
       'T' not in pattern:
        return 1
    return 0


# --- 特徵工程函數 (包含百家樂俚語特徵) ---
def encode_result_for_ml(result):
    """將 B, P, T 編碼為 One-Hot 格式。"""
    if result == 'B': return [1, 0, 0]
    if result == 'P': return [0, 1, 0]
    if result == 'T': return [0, 0, 1]
    return [0, 0, 0]

def numerical_encode_result(result):
    """將 B, P, T 編碼為數值用於統計計算。"""
    if result == 'B': return 1
    if result == 'P': return -1
    if result == 'T': return 0
    return 0

def get_outcome_ratios(history_slice, outcome_type):
    """計算特定結果的比例。"""
    if not history_slice:
        return 0.0
    count = history_slice.count(outcome_type)
    return count / len(history_slice)

def get_recent_trend(history_slice, window=10):
    """計算最近窗口的趨勢。"""
    if len(history_slice) < window:
        return 0.0
    
    recent = history_slice[-window:]
    b_count = recent.count('B')
    p_count = recent.count('P')
    
    if b_count + p_count == 0:
        return 0.0
    return (b_count - p_count) / (b_count + p_count)

def get_streak_length(history_slice):
    """計算當前連勝長度。"""
    if not history_slice:
        return 0
    
    current = history_slice[-1]
    if current not in ['B', 'P']:
        return 0
        
    streak = 1
    for i in range(2, len(history_slice) + 1):
        if history_slice[-i] == current:
            streak += 1
        else:
            break
    return streak

def get_gap_since_last(history_slice, outcome):
    """計算距離上一次出現特定結果的局數。"""
    if outcome not in history_slice:
        return len(history_slice) # 如果從未出現過，返回整個歷史長度
    
    for i in range(len(history_slice) - 1, -1, -1):
        if history_slice[i] == outcome:
            return len(history_slice) - i - 1
    return len(history_slice) # 不應該到達這裡，但作為回退

def prepare_simplified_features(history_data, look_back=LOOK_BACK):
    """準備簡化的特徵集，包含百家樂俚語特徵。"""
    if len(history_data) < look_back:
        return None
    
    features = []
    
    # 1. 最近序列的 one-hot 編碼（扁平化）
    recent_sequence = history_data[-look_back:]
    encoded_sequence_flat = [] 
    for res in recent_sequence:
        encoded_sequence_flat.extend(encode_result_for_ml(res))
    features.extend(encoded_sequence_flat) 
    
    # 2. 整體比例特徵
    features.append(get_outcome_ratios(history_data, 'B'))
    features.append(get_outcome_ratios(history_data, 'P'))
    features.append(get_outcome_ratios(history_data, 'T'))
    
    # 3. 近期趨勢（最近10局）
    features.append(get_recent_trend(history_data, 10))
    
    # 4. 當前連勝長度
    features.append(get_streak_length(history_data))
    
    # 5. 距離上次出現各結果的局數（標準化）
    total_games = len(history_data)
    features.append(get_gap_since_last(history_data, 'B') / (total_games if total_games > 0 else 1.0))
    features.append(get_gap_since_last(history_data, 'P') / (total_games if total_games > 0 else 1.0))
    features.append(get_gap_since_last(history_data, 'T') / (total_games if total_games > 0 else 1.0))
    
    # 6. 最近5局的B/P比例
    recent_5 = history_data[-5:] if len(history_data) >= 5 else history_data
    features.append(get_outcome_ratios(recent_5, 'B'))
    features.append(get_outcome_ratios(recent_5, 'P'))

    # 7. 新增百家樂俚語模式特徵 (使用更長的回溯窗口確保能識別模式)
    # 考慮最近30局的歷史來判斷這些模式，以提供足夠上下文
    long_history_for_patterns = history_data[-30:]
    features.append(is_pattern_long_run(long_history_for_patterns, min_len=5)) # 長龍
    features.append(is_pattern_single_jump(long_history_for_patterns, min_len=4)) # 單跳
    features.append(is_pattern_double_jump(long_history_for_patterns, min_len=6)) # 雙跳 (BBPPBB)
    features.append(is_pattern_two_in_a_row_one_off(long_history_for_patterns, min_len=6)) # 一房兩廳 (BBPBBP)
    
    return np.array(features)

def prepare_training_data(history_data, look_back=LOOK_BACK):
    """準備訓練 LightGBM 和 XGBoost 的數據。"""
    X_features = []
    y = []
    
    local_label_encoder = LabelEncoder()
    local_label_encoder.fit(['B', 'P', 'T'])

    # 訓練模型至少需要的歷史數據量，確保可以提取特徵和標籤
    min_required_history = max(look_back + 1, 30) # 至少需要 LOOK_BACK + 1 才能有第一組特徵和標籤，且考慮模式識別需要更多數據
    if len(history_data) < min_required_history:
        print(f"訓練歷史數據不足 ({len(history_data)} 筆紀錄)。最低要求: {min_required_history}。")
        return np.array([]), np.array([]), local_label_encoder

    for i in range(len(history_data) - look_back):
        current_context = history_data[:i + look_back]
        features = prepare_simplified_features(current_context, look_back)
        
        if features is not None:
            X_features.append(features)
            y.append(local_label_encoder.transform([history_data[i + look_back]])[0])
    
    if not X_features:
        return np.array([]), np.array([]), local_label_encoder
        
    y_labels = np.array(y)
    
    return np.array(X_features), y_labels, local_label_encoder

# --- 模型架構定義 (只保留XGBoost和LightGBM) ---
def build_lightgbm_model(num_features, num_classes):
    """建立 LightGBM 模型。"""
    model = lgb.LGBMClassifier(
        objective='multiclass',
        num_class=num_classes,
        n_estimators=100,
        learning_rate=0.1,
        max_depth=5,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1,
        verbosity=-1
    )
    return model

def build_xgboost_model(num_features, num_classes):
    """建立 XGBoost 模型。"""
    model = xgb.XGBClassifier(
        objective='multi:softprob',
        num_class=num_classes,
        eval_metric='mlogloss',
        use_label_encoder=False,
        n_estimators=100,
        learning_rate=0.1,
        max_depth=5,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42
    )
    return model

# --- 模型訓練和保存 ---
def train_and_save_models(history_data):
    """訓練並保存 LightGBM 和 XGBoost 模型。"""
    global ml_model_lightgbm, ml_model_xgboost, ml_label_encoder, feature_scaler
    
    min_required_history = max(LOOK_BACK + 1, 30) # 訓練至少需要30局才能識別俚語模式
    if len(history_data) < min_required_history:
        return False, f"訓練數據不足 ({len(history_data)} 筆紀錄)。最低要求: {min_required_history}。"

    X_features, y_labels, current_label_encoder = prepare_training_data(history_data, LOOK_BACK)
    
    if len(X_features) == 0:
        return False, "訓練數據不足，無法有效訓練。"

    ml_label_encoder = current_label_encoder

    # 數據標準化：訓練時重新 fit_transform
    feature_scaler = StandardScaler()
    X_features_scaled = feature_scaler.fit_transform(X_features)
    
    # 計算類別權重
    unique_classes = np.unique(y_labels)
    all_possible_classes = np.array(ml_label_encoder.transform(['B', 'P', 'T']))
    combined_classes = np.unique(np.concatenate((unique_classes, all_possible_classes)))

    class_weights = compute_class_weight(
        class_weight='balanced',
        classes=combined_classes,
        y=y_labels
    )
    class_weight_dict = dict(zip(combined_classes, class_weights))
    sample_weights_array = np.array([class_weight_dict[label] for label in y_labels])

    num_classes = len(ml_label_encoder.classes_)

    # --- 訓練和保存 LightGBM 模型 ---
    print("開始訓練 LightGBM 模型...")
    try:
        lgb_model = build_lightgbm_model(X_features_scaled.shape[1], num_classes)
        lgb_model.fit(X_features_scaled, y_labels, sample_weight=sample_weights_array)
        lgb_model.booster_.save_model(MODEL_FILE_LIGHTGBM)
        ml_model_lightgbm = lgb_model
        print("LightGBM 模型已成功訓練並保存。")
    except Exception as e:
        print(f"LightGBM 模型訓練失敗: {e}")
        ml_model_lightgbm = None

    # --- 訓練和保存 XGBoost 模型 ---
    print("開始訓練 XGBoost 模型...")
    try:
        xgb_model = build_xgboost_model(X_features_scaled.shape[1], num_classes)
        xgb_model.fit(X_features_scaled, y_labels, sample_weight=sample_weights_array)
        xgb_model.save_model(MODEL_FILE_XGBOOST)
        ml_model_xgboost = xgb_model
        print("XGBoost 模型已成功訓練並保存。")
    except Exception as e:
        print(f"XGBoost 模型訓練失敗: {e}")
        ml_model_xgboost = None
    
    # 保存 LabelEncoder 和 Scaler
    try:
        joblib.dump(current_label_encoder, MODEL_FILE_ENCODER)
        joblib.dump(feature_scaler, MODEL_FILE_SCALER)
        print("標籤編碼器和特徵縮放器已成功保存。")
    except Exception as e:
        print(f"組件保存失敗: {e}")

    # 更新馬可夫鏈模型
    update_markov_chain(history_data)
    print("馬可夫鏈模型已更新。")

    if ml_model_lightgbm is not None or ml_model_xgboost is not None:
        return True, "模型已成功訓練並載入。"
    else:
        return False, "模型訓練失敗，沒有模型成功載入。"

# --- 模型載入 ---
def load_ml_models():
    """載入模型和組件。"""
    global ml_model_lightgbm, ml_model_xgboost, ml_label_encoder, feature_scaler
    
    # 載入 LabelEncoder
    try:
        if os.path.exists(MODEL_FILE_ENCODER):
            ml_label_encoder = joblib.load(MODEL_FILE_ENCODER)
            print("標籤編碼器已成功載入。")
        else:
            print("未找到標籤編碼器檔案。初始化一個。")
            ml_label_encoder = LabelEncoder()
            ml_label_encoder.fit(['B', 'P', 'T'])
    except Exception as e:
        print(f"載入標籤編碼器失敗: {e}")
        ml_label_encoder = LabelEncoder()
        ml_label_encoder.fit(['B', 'P', 'T'])

    # 載入特徵縮放器
    try:
        if os.path.exists(MODEL_FILE_SCALER):
            feature_scaler = joblib.load(MODEL_FILE_SCALER)
            print("特徵縮放器已成功載入。")
        else:
            print("未找到特徵縮放器檔案。初始化一個。")
            feature_scaler = StandardScaler()
    except Exception as e:
        print(f"載入特徵縮放器失敗: {e}")
        feature_scaler = StandardScaler()

    # 載入 LightGBM 模型
    try:
        if os.path.exists(MODEL_FILE_LIGHTGBM):
            ml_model_lightgbm = lgb.Booster(model_file=MODEL_FILE_LIGHTGBM)
            print("LightGBM 模型已成功載入。")
        else:
            ml_model_lightgbm = None
    except Exception as e:
        print(f"載入 LightGBM 模型失敗: {e}")
        ml_model_lightgbm = None

    # 載入 XGBoost 模型
    try:
        if os.path.exists(MODEL_FILE_XGBOOST):
            ml_model_xgboost = xgb.XGBClassifier(use_label_encoder=False, eval_metric='mlogloss')
            ml_model_xgboost.load_model(MODEL_FILE_XGBOOST)
            print("XGBoost 模型已成功載入。")
        else:
            ml_model_xgboost = None
    except Exception as e:
        print(f"載入 XGBoost 模型失敗: {e}")
        ml_model_xgboost = None
    
    return ml_model_lightgbm is not None or ml_model_xgboost is not None

@app.before_first_request
def load_models_on_startup():
    """在 Flask 應用程式處理第一個請求前載入所有模型。
       現在不會自動生成虛擬數據進行初始訓練。
    """
    print("Loading ML models on startup...")
    # 檢查模型文件是否存在，如果存在則載入，否則不進行任何自動訓練
    if os.path.exists(MODEL_FILE_LIGHTGBM) or os.path.exists(MODEL_FILE_XGBOOST):
        load_ml_models()
        print("現有模型已成功載入。")
    else:
        print("未找到任何模型檔案。應用程式將等待歷史數據輸入後進行訓練。")


# --- 預測邏輯 ---
def predict_next_outcome(history_data):
    """使用多個模型預測下一個結果，並選擇最佳結果。"""
    if ml_label_encoder is None:
        return "標籤編碼器尚未準備好。"

    # 對於樹模型和馬可夫鏈的最低歷史數據要求
    min_predict_history_tree_models = max(LOOK_BACK, 30) # 樹模型預測需要足夠數據來提取俚語特徵
    min_predict_history_markov = MARKOV_LOOK_BACK # 馬可夫鏈所需的最低歷史數據

    results = {} # 儲存各模型的預測結果和信心度

    # --- 馬可夫鏈預測 (始終最快，作為 fallback 或補充) ---
    if len(history_data) >= min_predict_history_markov:
        markov_probs = predict_markov_chain(history_data)
        markov_pred_outcome = max(markov_probs, key=markov_probs.get)
        markov_confidence = markov_probs[markov_pred_outcome]
        results['markov'] = {
            "prediction": markov_pred_outcome,
            "probabilities": markov_probs,
            "confidence": markov_confidence,
            "source": "markov"
        }

    # --- 簡化特徵提取 (適用於 LightGBM 和 XGBoost) ---
    features_scaled = None
    # 只有當歷史數據滿足樹模型最低要求時，才嘗試準備特徵
    if len(history_data) >= min_predict_history_tree_models:
        try:
            features = prepare_simplified_features(history_data)
            # deepseak修正：確保 features 不為 None 且 feature_scaler 已載入/初始化 AND 縮放器已 fit
            if features is not None and feature_scaler is not None and hasattr(feature_scaler, 'n_features_in_') and feature_scaler.n_features_in_ is not None:
                features_scaled = feature_scaler.transform([features])
            else:
                print("Warning: 特徵準備失敗或縮放器未準備好或未訓練，跳過樹模型預測。")
        except Exception as e:
            print(f"特徵準備或縮放失敗: {e}")
    else:
        print(f"歷史數據不足 ({len(history_data)} 筆) 以準備樹模型特徵。最低要求: {min_predict_history_tree_models}。")


    # --- LightGBM 預測 ---
    if ml_model_lightgbm is not None and features_scaled is not None:
        try:
            # deepseak修正：移除 num_iteration 參數，因為 lgb.Booster 的 predict 方法不需要此參數
            lgb_probs = ml_model_lightgbm.predict(features_scaled) 
            lgb_predicted_label_index = np.argmax(lgb_probs)
            lgb_predicted_outcome = ml_label_encoder.inverse_transform([lgb_predicted_label_index])[0]
            
            lgb_outcome_probabilities = {
                ml_label_encoder.inverse_transform([i])[0]: float(lgb_probs[0][i])
                for i in range(len(lgb_probs[0]))
            }
            results['lightgbm'] = {
                "prediction": lgb_predicted_outcome,
                "probabilities": lgb_outcome_probabilities,
                "confidence": float(lgb_probs[0][lgb_predicted_label_index]),
                "source": "lightgbm"
            }
        except Exception as e:
            print(f"LightGBM 預測錯誤: {e}")

    # --- XGBoost 預測 ---
    if ml_model_xgboost is not None and features_scaled is not None:
        try:
            xgb_probs = ml_model_xgboost.predict_proba(features_scaled)[0]
            xgb_predicted_label_index = np.argmax(xgb_probs)
            xgb_predicted_outcome = ml_label_encoder.inverse_transform([xgb_predicted_label_index])[0]
            
            xgb_outcome_probabilities = {
                ml_label_encoder.inverse_transform([i])[0]: float(xgb_probs[i])
                for i in range(len(xgb_probs))
            }
            results['xgboost'] = {
                "prediction": xgb_predicted_outcome,
                "probabilities": xgb_outcome_probabilities,
                "confidence": float(xgb_probs[xgb_predicted_label_index]),
                "source": "xgboost"
            }
        except Exception as e:
            print(f"XGBoost 預測錯誤: {e}")

    # --- 模型選擇邏輯 ---
    best_result = None
    
    # 優先選擇信心度最高的樹模型 (XGBoost 或 LightGBM)
    candidate_tree_models = []
    if 'lightgbm' in results and results['lightgbm']['confidence'] > 0.35: # 設置閾值，確保不是低信心度預測
        candidate_tree_models.append(results['lightgbm'])
    if 'xgboost' in results and results['xgboost']['confidence'] > 0.35: # 設置閾值
        candidate_tree_models.append(results['xgboost'])

    if candidate_tree_models:
        best_result = max(candidate_tree_models, key=lambda x: x['confidence'])
    
    # 如果樹模型無有效結果或信心度不足，退回馬可夫鏈
    if best_result is None or best_result['confidence'] < 0.4: # 閾值調整為0.4
        if 'markov' in results:
            best_result = results['markov']
        else:
            # 如果連馬可夫鏈都沒有（數據不足等情況），則觀望
            default_probabilities = {'B': 1/3, 'P': 1/3, 'T': 1/3}
            return {
                "prediction": "觀望",
                "probabilities": default_probabilities,
                "confidence": 1/3,
                "source": "fallback"
            }
    
    # 最終判斷是否觀望，並返回完整的預測結果
    if best_result['prediction'] == "觀望" or best_result['confidence'] < 0.4: # 再次檢查是否觀望，或信心度低於0.4
         return {
            "prediction": "觀望",
            "probabilities": best_result['probabilities'],
            "confidence": best_result['confidence'],
            "source": best_result['source']
        }

    return best_result


# --- Flask 路由 ---
@app.route('/')
def home():
    """根路徑，提供API的基本資訊和使用說明"""
    return jsonify({
        "message": "Baccarat Prediction API is running",
        "endpoints": {
            "GET /": "This homepage",
            "GET /status": "Check model status",
            "POST /predict": "Predict next outcome (requires JSON with 'history')",
            "POST /train": "Train model with new data (requires JSON with 'history')",
            "POST /recommendation": "Get betting recommendation (requires JSON with 'history')",
            "GET /api/history": "Get current game history",
            "POST /api/history": "Save game history",
            "DELETE /api/history": "Clear game history",
            "GET /stats": "Get quick statistics"
        },
        "usage_example": {
            "predict": {"history": ["B", "P", "B", "T", "P"]}
        }
    })

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        if not data:
            return jsonify({"error": "請提供 JSON 數據"}), 400
            
        history = data.get('history', [])
        history = [h.upper() for h in history]

        if not history:
            return jsonify({"error": "請提供歷史數據。"}), 400

        prediction_result = predict_next_outcome(history)

        if isinstance(prediction_result, str): # 如果 predict_next_outcome 返回的是錯誤訊息字串
            return jsonify({"error": prediction_result}), 400
        
        return jsonify(prediction_result)
    except Exception as e:
        print(f"predict 路由發生錯誤: {e}")
        return jsonify({"error": f"伺服器錯誤: {str(e)}"}), 500

@app.route('/train', methods=['POST'])
def train_model_endpoint():
    try:
        data = request.get_json()
        if not data:
            return jsonify({"error": "請提供 JSON 數據"}), 400

        history = data.get('history', [])
        history = [h.upper() for h in history]

        if not history:
            return jsonify({"error": "請提供歷史數據。"}), 400

        success, message = train_and_save_models(history)
        if success:
            return jsonify({"message": message}), 200
        else:
            return jsonify({"error": message}), 500
    except Exception as e:
        print(f"train 路由發生錯誤: {e}")
        return jsonify({"error": f"伺服器錯誤: {str(e)}"}), 500

# 歷史記錄 API 路由
@app.route('/api/history', methods=['GET', 'POST', 'DELETE'])
def handle_history_api():
    global game_history_backend # 假設有一個全局變量來模擬數據庫
    
    try:
        if request.method == 'POST':
            data = request.get_json()
            if not data:
                return jsonify({"error": "請提供 JSON 數據"}), 400
            game_history_backend = data
            # 每次歷史記錄更新，都重新訓練所有模型，包括馬可夫鏈
            # deepseak修正：只有當有足夠的數據時才觸發訓練
            min_train_history = max(LOOK_BACK + 1, 30)
            if len(game_history_backend) >= min_train_history:
                train_and_save_models(game_history_backend)
                print(f"Received history from frontend: {len(game_history_backend)} records. Models re-trained.")
            else:
                # 即使數據不足以訓練樹模型，也要更新馬可夫鏈
                update_markov_chain(game_history_backend)
                print(f"Received history from frontend: {len(game_history_backend)} records. Not enough for tree models, Markov chain updated.")

            return jsonify({"message": "History saved and models updated successfully", "records": len(game_history_backend)}), 200
        elif request.method == 'GET':
            return jsonify(game_history_backend), 200 # deepseak修正：簡化全局變量檢查
        elif request.method == 'DELETE':
            game_history_backend = []
            # 清除歷史後，也要觸發模型重設/重新初始訓練
            # 這裡重新執行 load_models_on_startup 會觸發虛擬數據訓練如果模型不存在
            load_models_on_startup() 
            print("History cleared from backend, models re-initialized.")
            return jsonify({"message": "History cleared and models re-initialized successfully"}), 200
        return jsonify({"error": "Method not allowed"}), 405
    except Exception as e:
        print(f"/api/history 路由發生錯誤: {e}")
        return jsonify({"error": f"伺服器錯誤: {str(e)}"}), 500


@app.route('/status', methods=['GET'])
def status():
    try:
        model_xgboost_loaded = ml_model_xgboost is not None
        model_lightgbm_loaded = ml_model_lightgbm is not None
        encoder_loaded = ml_label_encoder is not None
        scaler_loaded = feature_scaler is not None # 檢查 Scaler 載入狀態

        return jsonify({
            "xgboost_model_loaded": model_xgboost_loaded,
            "lightgbm_model_loaded": model_lightgbm_loaded,
            "encoder_loaded": encoder_loaded,
            "scaler_loaded": scaler_loaded, # 新增 Scaler 狀態
            "xgboost_model_file_exists": os.path.exists(MODEL_FILE_XGBOOST),
            "lightgbm_model_file_exists": os.path.exists(MODEL_FILE_LIGHTGBM),
            "encoder_file_exists": os.path.exists(MODEL_FILE_ENCODER),
            "scaler_file_exists": os.path.exists(MODEL_FILE_SCALER),
            "look_back_length": LOOK_BACK,
            "current_history_length": len(game_history_backend)
        })
    except Exception as e:
        print(f"status 路由發生錯誤: {e}")
        return jsonify({"error": f"伺服器錯誤: {str(e)}"}), 500


@app.route('/recommendation', methods=['POST'])
def get_recommendation():
    """提供下注建議，考慮風險和回報。"""
    try:
        data = request.get_json()
        if not data:
            return jsonify({"error": "請提供 JSON 數據"}), 400

        history = data.get('history', [])
        history = [h.upper() for h in history]
        
        if not history:
            return jsonify({"error": "請提供歷史數據。"}), 400
        
        prediction_result = predict_next_outcome(history)
        
        if isinstance(prediction_result, str): # 如果 predict_next_outcome 返回的是錯誤訊息字串
            return jsonify({"error": prediction_result}), 400
        
        prediction = prediction_result["prediction"]
        probabilities = prediction_result["probabilities"]
        confidence = prediction_result["confidence"]
        source_model = prediction_result.get("source", "unknown") # 來源模型

        # 這裡的推薦和下注金額邏輯與 predict_next_outcome 保持一致，確保後端決定最終推薦語和金額
        if prediction == "觀望" or confidence < 0.4:
            recommendation = "建議觀望，市場不明確"
            bet_amount = "不下注"
        elif confidence < 0.6:
            recommendation = f"輕度看好 {prediction} (來源: {source_model})，但風險較高"
            bet_amount = "小注"
        elif confidence < 0.8:
            recommendation = f"中度看好 {prediction} (來源: {source_model})"
            bet_amount = "中等注碼"
        else:
            recommendation = f"強烈看好 {prediction} (來源: {source_model})"
            bet_amount = "大注"

        return jsonify({
            "prediction": prediction,
            "probabilities": probabilities,
            "confidence": confidence,
            "recommendation": recommendation,
            "bet_amount": bet_amount,
            "source_model": source_model # 增加來源模型訊息
        })
    except Exception as e:
        print(f"recommendation 路由發生錯誤: {e}")
        return jsonify({"error": f"伺服器錯誤: {str(e)}"}), 500

@app.route('/stats', methods=['GET'])
def get_stats():
    """快速統計接口"""
    try:
        total = len(game_history_backend)
        banker_count = game_history_backend.count('B')
        player_count = game_history_backend.count('P')
        tie_count = game_history_backend.count('T')
        
        return jsonify({
            "total_games": total,
            "banker_wins": banker_count,
            "player_wins": player_count,
            "ties": tie_count,
            "banker_ratio": round(banker_count / total, 3) if total > 0 else 0,
            "player_ratio": round(player_count / total, 3) if total > 0 else 0,
            "tie_ratio": round(tie_count / total, 3) if total > 0 else 0
        })
    except Exception as e:
        print(f"stats 路由發生錯誤: {e}")
        return jsonify({"error": f"伺服器錯誤: {str(e)}"}), 500

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=False)