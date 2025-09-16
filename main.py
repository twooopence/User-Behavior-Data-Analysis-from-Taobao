import traceback

from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd
import numpy as np

# 1. 加载保存的模型资产
# model_assets = joblib.load('model_bundle.pkl')
# model = model_assets['model']
# feature_names = model_assets['feature_names']
# threshold = model_assets.get('threshold', 0.5) # 默认0.5
model = joblib.load('xgb_user_purchase_model.pkl')

try:
    model = joblib.load('xgb_user_purchase_model.pkl')
except Exception as e:
    print("Error loading model:", e)
    raise e

# 2. 定义输入数据的格式（JSON Schema）
class PredictionInput(BaseModel):
    # 这里定义你需要接收的特征字段和类型
    # 例如: user_id: int, click_count: int, ...
    # 为了灵活性，我们可以接收一个特征字典
    user_id: int

# 3. 创建 FastAPI 应用
app = FastAPI(title="用户购买预测API", version="1.0")

# 4. 定义一个根路径，用于健康检查
@app.get("/")
def read_root():
    return {"message": "User Purchase Prediction API is Alive!"}

# 5. 定义预测端点
@app.post("/predict")
def predict(input_data: PredictionInput):
    """
    接收 user_id，从 CSV 文件中获取特征，并进行预测。
    """
    try:
        user_id = input_data.user_id

        # 1. 安全地加载文件，并处理文件不存在的情况
        try:
            df = pd.read_csv('./features.csv')
            print(df.info())
        except FileNotFoundError:
            # 返回一个清晰的错误信息，而不是 Internal Server Error
            print("Error: feature.csv 文件未找到。请检查文件路径。")
            return {"error": "Internal Server Error: 无法找到特征数据文件。"}

        # 2. 确保 user_id 列是正确的类型，以便进行比较
        # 这一步非常重要，可以避免类型不匹配的错误
        if df['user_id'].dtype != 'int64':
            df['user_id'] = pd.to_numeric(df['user_id'], errors='coerce')

        # 3. 过滤数据，并检查结果是否为空
        feature = df[df['user_id'] == user_id]

        if feature.empty:
            # 如果找不到该用户，返回一个明确的错误信息
            print(f"Error: 在特征数据中未找到 user_id: {user_id}")
            return {"error": f"未找到 user_id: {user_id} 的数据。"}

        # 4. 准备模型输入数据
        # 假设训练时只使用了 'feature_1', 'feature_2', ... 这些列
        # 确保你的特征列名列表与训练时一致
        feature_names = [col for col in feature.columns if col not in ['user_id', 'label']]

        # 重新索引 DataFrame 以确保列顺序与训练时一致，这非常重要！
        input_df = feature.reindex(columns=feature_names, fill_value=0)

        # 5. 执行预测
        prediction = model.predict(input_df)

        # 6. 返回预测结果
        return {
            "prediction": prediction.tolist(),  # 将 numpy 数组转换为列表以便序列化
            "message": "Success"
        }

    except Exception as e:
        # 打印详细的异常信息到控制台，便于调试
        print("处理请求时发生异常:", str(e))
        traceback.print_exc()

        # 返回一个通用的错误信息，避免向用户暴露内部细节
        return {"error": "Internal Server Error"}
# 若要运行，在终端执行: uvicorn main:app --reload