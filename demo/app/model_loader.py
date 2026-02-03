import os
import joblib
import pandas as pd
import numpy as np

class ChurnPredictor:
    def __init__(self, model_path=None):
        """加载优化后的XGBoost模型和所有编码器"""
        if model_path is None:
            model_path = os.path.join(os.path.dirname(__file__), '..', 'models', 'optimized_xgb_churn_model.pkl')
        
        model_data = joblib.load(model_path)
        
        if isinstance(model_data, dict):
            self.model = model_data.get('model')
            self.label_encoders = model_data.get('label_encoders', {})
            self.feature_columns = model_data.get('feature_columns', [])
            self.scaler = model_data.get('scaler')
        else:
            self.model = model_data
            self.label_encoders = {}
            self.feature_columns = []
            self.scaler = None
        
        self.BUSINESS_THRESHOLD = 0.45
        
        self.feature_defaults = {
            'gender': 'Male',
            'SeniorCitizen': 0,
            'Partner': 'Yes',
            'Dependents': 'No',
            'tenure': 12,
            'PhoneService': 'Yes',
            'MultipleLines': 'No',
            'InternetService': 'DSL',
            'OnlineSecurity': 'No',
            'OnlineBackup': 'No',
            'DeviceProtection': 'No',
            'TechSupport': 'No',
            'StreamingTV': 'No',
            'StreamingMovies': 'No',
            'Contract': 'Month-to-month',
            'PaperlessBilling': 'Yes',
            'PaymentMethod': 'Electronic check',
            'MonthlyCharges': 70.0,
            'TotalCharges': 2000.0
        }
        
        if not self.feature_columns:
            self.feature_columns = [
                'gender', 'SeniorCitizen', 'Partner', 'Dependents', 'tenure',
                'PhoneService', 'MultipleLines', 'InternetService', 'OnlineSecurity',
                'OnlineBackup', 'DeviceProtection', 'TechSupport', 'StreamingTV',
                'StreamingMovies', 'Contract', 'PaperlessBilling', 'PaymentMethod',
                'MonthlyCharges', 'TotalCharges'
            ]
        
        self.core_features = {
            'Contract': ['Month-to-month', 'One year', 'Two year'],
            'OnlineSecurity': ['No', 'Yes', 'No internet service'],
            'TechSupport': ['No', 'Yes', 'No internet service'],
            'InternetService': ['DSL', 'Fiber optic', 'No'],
            'tenure': [0, 72]
        }

    def _encode_categorical_features(self, input_dict):
        """将分类特征编码为数值（使用训练时保存的编码器）"""
        encoded_dict = {}
        
        for feature, value in input_dict.items():
            if feature in self.label_encoders:
                le = self.label_encoders[feature]
                try:
                    if str(value) in le.classes_:
                        encoded_value = le.transform([str(value)])[0]
                    else:
                        encoded_value = 0
                except Exception as e:
                    print(f"警告：编码特征 {feature} 时出错: {e}")
                    encoded_value = 0
                encoded_dict[feature] = encoded_value
            elif feature in ['tenure', 'MonthlyCharges', 'TotalCharges', 'SeniorCitizen']:
                try:
                    encoded_dict[feature] = float(value)
                except:
                    encoded_dict[feature] = 0.0
            else:
                encoded_dict[feature] = value
        
        return encoded_dict

    def _prepare_input_dataframe(self, input_dict):
        """准备模型所需的DataFrame"""
        complete_input = self.feature_defaults.copy()
        complete_input.update(input_dict)
        
        encoded_input = self._encode_categorical_features(complete_input)
        
        input_df = pd.DataFrame([encoded_input])
        
        for col in self.feature_columns:
            if col not in input_df.columns:
                if col in ['gender', 'Partner', 'Dependents', 'PhoneService', 'PaperlessBilling']:
                    input_df[col] = 1
                elif col in ['SeniorCitizen', 'MultipleLines', 'OnlineBackup', 
                           'DeviceProtection', 'StreamingTV', 'StreamingMovies']:
                    input_df[col] = 0
                elif col == 'PaymentMethod':
                    input_df[col] = 0
                elif col in ['MonthlyCharges', 'TotalCharges']:
                    input_df[col] = self.feature_defaults[col]
                elif col == 'tenure':
                    input_df[col] = 12
                else:
                    input_df[col] = 0
        
        input_df = input_df[self.feature_columns]
        
        numerical_cols = ['tenure', 'MonthlyCharges', 'TotalCharges', 'SeniorCitizen']
        for col in numerical_cols:
            if col in input_df.columns:
                input_df[col] = pd.to_numeric(input_df[col], errors='coerce')
                input_df[col] = input_df[col].fillna(self.feature_defaults.get(col, 0))
        
        return input_df, complete_input

    def predict(self, input_data: dict) -> dict:
        """
        核心预测函数
        """
        processed_df, original_features = self._prepare_input_dataframe(input_data)
        
        churn_probability = self.model.predict_proba(processed_df)[0][1]
        
        churn_prediction = churn_probability >= self.BUSINESS_THRESHOLD
        
        risk_info = self._assess_risk(churn_probability, original_features)
        
        return {
            'churn_prediction': bool(churn_prediction),
            'churn_probability': round(float(churn_probability), 4),
            **risk_info,
            'threshold_used': self.BUSINESS_THRESHOLD
        }
    
    def _assess_risk(self, prob, features):
        """根据概率和特征组合，生成丰富的风险解读"""
        if prob >= 0.7:
            level, action, color = "⚡ 紧急高风险", "立即电话挽留", "#dc3545"
        elif prob >= 0.5:
            level, action, color = "⚠️ 高风险", "24小时专员介入", "#fd7e14"
        elif prob >= 0.35:
            level, action, color = "📈 中风险", "推送定向优惠", "#ffc107"
        elif prob >= 0.2:
            level, action, color = "📉 关注中", "下次营销时重点关怀", "#0dcaf0"
        else:
            level, action, color = "✅ 低风险", "常规维护与交叉销售", "#198754"
        
        risk_factors = []
        factor_details = []
        
        if features.get('Contract') == 'Month-to-month':
            risk_factors.append("月度合同")
            factor_details.append("**月度合同**客户的流失率是年度合同的**3-5倍**。这是最大的风险点。")
        
        if features.get('OnlineSecurity') == 'No' and features.get('InternetService') != 'No':
            risk_factors.append("无在线安全")
            factor_details.append("**未订阅在线安全服务**，表明对增值服务付费意愿低，或对安全感知不足。")
        
        if features.get('TechSupport') == 'No' and features.get('InternetService') != 'No':
            risk_factors.append("无技术支持")
            factor_details.append("**缺少技术支持**，遇到问题时容易不满且无处求助，加速流失。")
        
        if features.get('InternetService') == 'Fiber optic':
            risk_factors.append("光纤用户")
            factor_details.append("**光纤用户**对网络质量期望极高，且市场竞争激烈，容易被竞争对手以更高带宽吸引。")
        
        tenure_val = features.get('tenure', 12)
        if isinstance(tenure_val, str):
            try:
                tenure_val = float(tenure_val)
            except:
                tenure_val = 12
        
        if tenure_val < 12:
            risk_factors.append("新客户")
            factor_details.append(f"**在网仅{tenure_val}个月**，处于磨合期，忠诚度尚未建立。")
        
        ltv_loss = 0
        monthly_charges = features.get('MonthlyCharges', 70)
        if isinstance(monthly_charges, str):
            try:
                monthly_charges = float(monthly_charges)
            except:
                monthly_charges = 70
        
        if prob > 0.35:
            ltv_loss = monthly_charges * 12 * prob
        
        return {
            'risk_level': level,
            'recommended_action': action,
            'risk_color': color,
            'predicted_ltv_loss': round(ltv_loss, 2),
            'key_risk_factors': risk_factors,
            'risk_factor_details': factor_details,
            'key_features': {
                'Contract': features.get('Contract', 'Unknown'),
                'tenure': features.get('tenure', 12),
                'InternetService': features.get('InternetService', 'Unknown'),
                'OnlineSecurity': features.get('OnlineSecurity', 'Unknown'),
                'TechSupport': features.get('TechSupport', 'Unknown')
            }
        }

    def get_estimated_ltv(self, tenure):
        """
        根据在网时长估算客户终身价值
        """
        monthly_fee = 70
        remaining_months = max(1, 72 - tenure)
        estimated_ltv = monthly_fee * remaining_months
        return int(estimated_ltv)
