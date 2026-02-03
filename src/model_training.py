"""
模型训练模块

该模块负责机器学习模型的训练、评估和优化
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import (
    accuracy_score, recall_score, precision_score,
    f1_score, roc_auc_score, classification_report,
    confusion_matrix, roc_curve, precision_recall_curve
)
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestClassifier, AdaBoostClassifier,
    GradientBoostingClassifier, ExtraTreesClassifier, VotingClassifier
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.naive_bayes import GaussianNB
from xgboost import XGBClassifier
from catboost import CatBoostClassifier
import joblib
from typing import Dict, Tuple, List, Optional
import os


class ModelTrainer:
    """模型训练器类"""

    def __init__(self, random_state: int = 42):
        """
        
        初始化模型训练器

        Args:
            random_state: 随机种子
        """
        self.random_state = random_state
        self.models = {}
        self.best_model = None
        self.best_model_name = None
        self.best_score = 0

    def split_data(
        self,
        df: pd.DataFrame,
        target_col: str = 'Churn',
        test_size: float = 0.3,
        stratify: bool = True
    ) -> Tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]:
        """
        
        划分训练集和测试集

        Args:
            df: 数据集
            target_col: 目标列名
            test_size: 测试集比例
            stratify: 是否分层抽样

        Returns:
            X_train, X_test, y_train, y_test
        """
        X = df.drop(columns=[target_col])
        y = df[target_col].values

        stratify_param = y if stratify else None

        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=test_size,
            random_state=self.random_state,
            stratify=stratify_param
        )

        return X_train, X_test, y_train, y_test

    def train_multiple_models(
        self,
        X_train: pd.DataFrame,
        y_train: np.ndarray,
        X_test: pd.DataFrame,
        y_test: np.ndarray,
        model_names: List[str] = None
    ) -> Dict:
        """
        
        训练多个模型并比较性能

        Args:
            X_train: 训练集特征
            y_train: 训练集标签
            X_test: 测试集特征
            y_test: 测试集标签
            model_names: 要训练的模型名称列表

        Returns:
            包含所有模型性能的字典
        """
        if model_names is None:
            model_names = [
                'KNN', 'SVM', 'RandomForest', 'LogisticRegression',
                'DecisionTree', 'AdaBoost', 'GradientBoosting',
                'XGBoost', 'CatBoost'
            ]

        results = {}

        for model_name in model_names:
            try:
                model = self._create_model(model_name)
                model.fit(X_train, y_train)
                y_pred = model.predict(X_test)

                metrics = self._calculate_metrics(y_test, y_pred, model, X_test)
                results[model_name] = {
                    'model': model,
                    'metrics': metrics
                }

                if metrics['accuracy'] > self.best_score:
                    self.best_score = metrics['accuracy']
                    self.best_model = model
                    self.best_model_name = model_name

                print(f"{model_name} - Accuracy: {metrics['accuracy']:.4f}, "
                      f"Recall: {metrics['recall']:.4f}, "
                      f"F1: {metrics['f1']:.4f}")

            except Exception as e:
                print(f"训练 {model_name} 时出错: {e}")

        self.models = results
        return results

    def _create_model(self, model_name: str):
        """
        
        创建模型实例

        Args:
            model_name: 模型名称

        Returns:
            模型实例
        """
        models_config = {
            'KNN': KNeighborsClassifier(n_neighbors=11, n_jobs=1),
            'SVM': SVC(random_state=self.random_state, probability=True),
            'RandomForest': RandomForestClassifier(
                n_estimators=500, oob_score=True, n_jobs=-1,
                random_state=self.random_state, max_features="sqrt",
                max_leaf_nodes=30
            ),
            'LogisticRegression': LogisticRegression(random_state=self.random_state),
            'DecisionTree': DecisionTreeClassifier(random_state=self.random_state),
            'AdaBoost': AdaBoostClassifier(random_state=self.random_state),
            'GradientBoosting': GradientBoostingClassifier(random_state=self.random_state),
            'XGBoost': XGBClassifier(
                random_state=self.random_state,
                eval_metric='logloss',
                use_label_encoder=False
            ),
            'CatBoost': CatBoostClassifier(
                random_state=self.random_state,
                verbose=False
            )
        }

        if model_name not in models_config:
            raise ValueError(f"不支持的模型: {model_name}")

        return models_config[model_name]

    def _calculate_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        model,
        X_test: pd.DataFrame
    ) -> Dict:
        """
        
        计算模型评估指标

        Args:
            y_true: 真实标签
            y_pred: 预测标签
            model: 训练好的模型
            X_test: 测试集特征

        Returns:
            包含评估指标的字典
        """
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'recall': recall_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred),
            'f1': f1_score(y_true, y_pred)
        }

        try:
            y_pred_proba = model.predict_proba(X_test)[:, 1]
            metrics['roc_auc'] = roc_auc_score(y_true, y_pred_proba)
        except:
            metrics['roc_auc'] = 0.0

        return metrics

    def optimize_xgboost(
        self,
        X_train: pd.DataFrame,
        y_train: np.ndarray,
        X_test: pd.DataFrame,
        y_test: np.ndarray,
        scoring: str = 'recall'
    ) -> Tuple[XGBClassifier, Dict]:
        """
        
        使用网格搜索优化XGBoost模型

        Args:
            X_train: 训练集特征
            y_train: 训练集标签
            X_test: 测试集特征
            y_test: 测试集标签
            scoring: 评估指标

        Returns:
            优化后的模型和评估结果
        """
        xgb = XGBClassifier(
            random_state=self.random_state,
            eval_metric='logloss',
            use_label_encoder=False
        )

        param_grid = {
            'max_depth': [3, 5, 7],
            'learning_rate': [0.01, 0.1],
            'scale_pos_weight': [1, 2, 3]
        }

        grid_search = GridSearchCV(
            xgb, param_grid, cv=3,
            scoring=scoring, n_jobs=-1
        )
        grid_search.fit(X_train, y_train)

        best_model = grid_search.best_estimator_
        y_pred = best_model.predict(X_test)

        metrics = self._calculate_metrics(y_test, y_pred, best_model, X_test)

        return best_model, {
            'best_params': grid_search.best_params_,
            'best_score': grid_search.best_score_,
            'test_metrics': metrics
        }

    def create_voting_classifier(
        self,
        X_train: pd.DataFrame,
        y_train: np.ndarray
    ) -> VotingClassifier:
        """
        
        创建投票分类器

        Args:
            X_train: 训练集特征
            y_train: 训练集标签

        Returns:
            训练好的投票分类器
        """
        clf1 = GradientBoostingClassifier(random_state=self.random_state)
        clf2 = LogisticRegression(random_state=self.random_state)
        clf3 = AdaBoostClassifier(random_state=self.random_state)

        eclf = VotingClassifier(
            estimators=[
                ('gbc', clf1),
                ('lr', clf2),
                ('abc', clf3)
            ],
            voting='soft'
        )

        eclf.fit(X_train, y_train)
        return eclf

    def find_optimal_threshold(
        self,
        y_true: np.ndarray,
        y_pred_proba: np.ndarray,
        target_recall: float = 0.75
    ) -> Tuple[float, float, float]:
        """
        
        寻找最佳分类阈值

        Args:
            y_true: 真实标签
            y_pred_proba: 预测概率
            target_recall: 目标召回率

        Returns:
            最佳阈值、对应的精确率、召回率
        """
        precisions, recalls, thresholds = precision_recall_curve(
            y_true, y_pred_proba
        )

        for i, recall in enumerate(recalls):
            if recall >= target_recall:
                return thresholds[i], precisions[i], recall

        return thresholds[-1], precisions[-1], recalls[-1]

    def save_model(
        self,
        model,
        model_path: str,
        label_encoders: Dict = None,
        feature_columns: List[str] = None,
        scaler = None
    ):
        """
        
        保存模型及相关信息

        Args:
            model: 要保存的模型
            model_path: 保存路径
            label_encoders: 标签编码器字典
            feature_columns: 特征列名列表
            scaler: 数值标准化器
        """
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        
        model_data = {
            'model': model,
            'label_encoders': label_encoders if label_encoders else {},
            'feature_columns': feature_columns if feature_columns else [],
            'scaler': scaler
        }
        
        joblib.dump(model_data, model_path)
        print(f"模型及相关信息已保存至: {model_path}")

    def load_model(self, model_path: str):
        """
        
        加载模型

        Args:
            model_path: 模型路径

        Returns:
            加载的模型数据字典
        """
        model_data = joblib.load(model_path)
        print(f"模型已从 {model_path} 加载")
        
        if isinstance(model_data, dict):
            return model_data
        else:
            return {'model': model_data, 'label_encoders': {}, 'feature_columns': [], 'scaler': None}

    def get_feature_importance(self, model, feature_names: List[str]) -> pd.DataFrame:
        """
        
        获取特征重要性

        Args:
            model: 训练好的模型
            feature_names: 特征名称列表

        Returns:
            包含特征重要性的DataFrame
        """
        if hasattr(model, 'feature_importances_'):
            importance = model.feature_importances_
        elif hasattr(model, 'coef_'):
            importance = np.abs(model.coef_[0])
        else:
            raise ValueError("该模型不支持特征重要性分析")

        df_importance = pd.DataFrame({
            'feature': feature_names,
            'importance': importance
        })
        df_importance = df_importance.sort_values('importance', ascending=False)

        return df_importance