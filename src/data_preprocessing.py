"""
数据预处理模块

该模块负责数据加载、清洗和预处理工作
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from typing import Tuple, Dict, List


class DataPreprocessor:
    """数据预处理器类"""

    def __init__(self, data_path: str = None):
        """

        
        初始化数据预处理器

        Args:
            data_path: 数据文件路径
        """
        self.data_path = data_path
        self.df = None
        self.label_encoders = {}
        self.scaler = None

    def load_data(self, data_path: str = None) -> pd.DataFrame:
        """
        
        加载数据

        Args:
            data_path: 数据文件路径，如果为None则使用初始化时的路径

        Returns:
            加载的DataFrame
        """
        if data_path:
            self.data_path = data_path

        if not self.data_path:
            raise ValueError("数据路径未指定")

        self.df = pd.read_csv(self.data_path)
        return self.df

    def clean_data(self) -> pd.DataFrame:
        """
        
        清洗数据

        Returns:
            清洗后的DataFrame
        """
        if self.df is None:
            raise ValueError("数据未加载，请先调用load_data()")

        if 'customerID' in self.df.columns:
            self.df = self.df.drop(['customerID'], axis=1)

        self.df['TotalCharges'] = pd.to_numeric(self.df.TotalCharges, errors='coerce')

        self.df.drop(labels=self.df[self.df['tenure'] == 0].index, axis=0, inplace=True)

        self.df["SeniorCitizen"] = self.df["SeniorCitizen"].map({0: "No", 1: "Yes"})

        return self.df

    def encode_categorical_features(self, df: pd.DataFrame = None) -> pd.DataFrame:
        """
        
        编码分类特征

        Args:
            df: 要编码的DataFrame，如果为None则使用self.df

        Returns:
            编码后的DataFrame
        """
        if df is None:
            df = self.df

        if df is None:
            raise ValueError("数据未加载，请先调用load_data()")

        def object_to_int(series):
            """将对象类型转换为整数编码"""
            if series.dtype == 'object':
                le = LabelEncoder()
                encoded = le.fit_transform(series)
                self.label_encoders[series.name] = le
                return encoded
            return series

        df_encoded = df.apply(lambda x: object_to_int(x))
        return df_encoded

    def scale_numerical_features(
        self,
        df: pd.DataFrame,
        numerical_cols: List[str] = None
    ) -> Tuple[pd.DataFrame, StandardScaler]:
        """
        
        标准化数值特征

        Args:
            df: 要标准化的DataFrame
            numerical_cols: 数值特征列名列表

        Returns:
            标准化后的DataFrame和StandardScaler对象
        """
        if numerical_cols is None:
            numerical_cols = ['tenure', 'MonthlyCharges', 'TotalCharges']

        self.scaler = StandardScaler()
        df_scaled = df.copy()
        df_scaled[numerical_cols] = self.scaler.fit_transform(df[numerical_cols])

        return df_scaled, self.scaler

    def get_feature_importance(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        
        计算特征相关性

        Args:
            df: DataFrame

        Returns:
            相关性矩阵
        """
        corr = df.apply(lambda x: pd.factorize(x)[0]).corr()
        return corr

    def get_data_summary(self) -> Dict:
        """
        
        获取数据摘要信息

        Returns:
            包含数据摘要的字典
        """
        if self.df is None:
            raise ValueError("数据未加载，请先调用load_data()")

        return {
            'shape': self.df.shape,
            'columns': self.df.columns.tolist(),
            'dtypes': self.df.dtypes.to_dict(),
            'missing_values': self.df.isnull().sum().to_dict(),
            'describe': self.df.describe().to_dict()
        }

    def save_processed_data(
        self,
        df: pd.DataFrame,
        filename: str = 'processed_data.csv',
        output_dir: str = None
    ) -> str:
        """
        
        保存预处理后的数据

        Args:
            df: 要保存的DataFrame
            filename: 输出文件名
            output_dir: 输出目录，如果为None则使用默认的data/processed目录

        Returns:
            保存的文件完整路径
        """
        import os

        if output_dir is None:
            output_dir = os.path.join(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                'data', 'processed'
            )

        os.makedirs(output_dir, exist_ok=True)

        output_path = os.path.join(output_dir, filename)
        df.to_csv(output_path, index=False)

        print(f"✅ 数据已保存到: {output_path}")
        return output_path


def load_and_preprocess_data(
    data_path: str,
    clean: bool = True,
    encode: bool = False
) -> pd.DataFrame:
    """
    
    便捷函数：加载和预处理数据

    Args:
        data_path: 数据文件路径
        clean: 是否清洗数据
        encode: 是否编码分类特征

    Returns:
        处理后的DataFrame
    """
    preprocessor = DataPreprocessor(data_path)
    df = preprocessor.load_data()

    if clean:
        df = preprocessor.clean_data()

    if encode:
        df = preprocessor.encode_categorical_features(df)

    return df