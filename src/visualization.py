"""
数据可视化模块

该模块负责数据探索和模型评估的可视化
"""

import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np
from typing import List, Optional
import warnings
from sklearn.metrics import confusion_matrix

warnings.filterwarnings('ignore')

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False


class DataVisualizer:
    """数据可视化类"""

    def __init__(self):
        """初始化可视化器"""
        pass

    def plot_missing_values(self, df: pd.DataFrame):
        """
        
        绘制缺失值矩阵

        Args:
            df: DataFrame
        """
        try:
            import missingno as msno
            msno.matrix(df)
            plt.title("缺失值分布")
            plt.show()
        except ImportError:
            print("请安装missingno库: pip install missingno")

    def plot_distribution(
        self,
        df: pd.DataFrame,
        columns: List[str],
        figsize: tuple = (12, 4)
    ):
        """
        
        绘制特征分布图

        Args:
            df: DataFrame
            columns: 要绘制的列名列表
            figsize: 图形大小
        """
        n_cols = len(columns)
        fig, axes = plt.subplots(1, n_cols, figsize=figsize)

        if n_cols == 1:
            axes = [axes]

        for i, col in enumerate(columns):
            sns.histplot(df[col], ax=axes[i], kde=True)
            axes[i].set_title(f'{col} 分布')
            axes[i].set_xlabel(col)
            axes[i].set_ylabel('频数')

        plt.tight_layout()
        plt.show()

    def plot_correlation_heatmap(self, df: pd.DataFrame, figsize: tuple = (12, 10)):
        """
        
        绘制相关性热力图

        Args:
            df: DataFrame
            figsize: 图形大小
        """
        corr = df.apply(lambda x: pd.factorize(x)[0]).corr()
        mask = np.triu(np.ones_like(corr, dtype=bool))

        plt.figure(figsize=figsize)
        sns.heatmap(
            corr,
            mask=mask,
            annot=True,
            linewidths=.2,
            cmap='coolwarm',
            vmin=-1,
            vmax=1,
            fmt='.2f'
        )
        plt.title('特征相关性热力图')
        plt.tight_layout()
        plt.show()

    def plot_pie_chart(
        self,
        labels: List[str],
        values: List[int],
        title: str = "饼图",
        hole: float = 0
    ):
        """
        
        绘制饼图

        Args:
            labels: 标签列表
            values: 值列表
            title: 图表标题
            hole: 中心孔大小（0-1）
        """
        fig = go.Figure(data=[go.Pie(
            labels=labels,
            values=values,
            hole=hole
        )])
        fig.update_layout(title_text=f"<b>{title}</b>")
        fig.show()

    def plot_bar_chart(
        self,
        df: pd.DataFrame,
        x_col: str,
        y_col: str = None,
        color_col: str = None,
        title: str = "柱状图",
        barmode: str = None
    ):
        """
        
        绘制柱状图

        Args:
            df: DataFrame
            x_col: x轴列名
            y_col: y轴列名
            color_col: 颜色分组列名
            title: 图表标题
            barmode: 柱状图模式
        """
        fig = px.histogram(
            df,
            x=x_col,
            y=y_col,
            color=color_col,
            barmode=barmode,
            title=f"<b>{title}</b>"
        )
        fig.update_layout(width=700, height=500, bargap=0.1)
        fig.show()

    def plot_kde_comparison(
        self,
        df: pd.DataFrame,
        feature: str,
        target_col: str,
        figsize: tuple = (10, 6)
    ):
        """
        
        绘制核密度估计对比图

        Args:
            df: DataFrame
            feature: 特征列名
            target_col: 目标列名
            figsize: 图形大小
        """
        plt.figure(figsize=figsize)

        unique_targets = df[target_col].unique()
        colors = ['Red', 'Blue', 'Green', 'Orange']
        labels = []

        for i, target in enumerate(unique_targets):
            data = df[feature][df[target_col] == target]
            ax = sns.kdeplot(
                data,
                color=colors[i % len(colors)],
                shade=True,
                label=target
            )
            labels.append(target)

        plt.legend(labels, loc='upper right')
        plt.ylabel('密度')
        plt.xlabel(feature)
        plt.title(f'{feature} 按 {target_col} 的分布')
        plt.show()

    def plot_box_plot(
        self,
        df: pd.DataFrame,
        x_col: str,
        y_col: str,
        title: str = "箱线图"
    ):
        """
        
        绘制箱线图

        Args:
            df: DataFrame
            x_col: x轴列名
            y_col: y轴列名
            title: 图表标题
        """
        fig = px.box(df, x=x_col, y=y_col)
        fig.update_yaxes(title_text=y_col)
        fig.update_xaxes(title_text=x_col)
        fig.update_layout(
            autosize=True,
            width=750,
            height=600,
            title_font=dict(size=25, family='Courier'),
            title=f'<b>{title}</b>'
        )
        fig.show()


class ModelEvaluator:
    """模型评估可视化类"""

    def __init__(self):
        """初始化评估器"""
        pass

    def plot_confusion_matrix(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        class_names: List[str] = None,
        figsize: tuple = (6, 5)
    ):
        """
        
        绘制混淆矩阵

        Args:
            y_true: 真实标签
            y_pred: 预测标签
            class_names: 类别名称
            figsize: 图形大小
        """
        cm = confusion_matrix(y_true, y_pred)

        plt.figure(figsize=figsize)
        sns.heatmap(
            cm,
            annot=True,
            fmt='d',
            cmap='Blues',
            xticklabels=class_names,
            yticklabels=class_names
        )
        plt.xlabel('预测标签')
        plt.ylabel('真实标签')
        plt.title('混淆矩阵')
        plt.show()

    def plot_roc_curve(
        self,
        y_true: np.ndarray,
        y_pred_proba: np.ndarray,
        model_name: str = "模型"
    ):
        """
        
        绘制ROC曲线

        Args:
            y_true: 真实标签
            y_pred_proba: 预测概率
            model_name: 模型名称
        """
        from sklearn.metrics import roc_curve, auc

        fpr, tpr, thresholds = roc_curve(y_true, y_pred_proba)
        roc_auc = auc(fpr, tpr)

        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, color='darkorange', lw=2,
                label=f'{model_name} (AUC = {roc_auc:.2f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('假正例率 (False Positive Rate)')
        plt.ylabel('真正例率 (True Positive Rate)')
        plt.title('ROC曲线')
        plt.legend(loc="lower right")
        plt.show()

    def plot_precision_recall_curve(
        self,
        y_true: np.ndarray,
        y_pred_proba: np.ndarray
    ):
        """
        
        绘制精确率-召回率曲线

        Args:
            y_true: 真实标签
            y_pred_proba: 预测概率
        """
        from sklearn.metrics import precision_recall_curve, average_precision_score

        precision, recall, _ = precision_recall_curve(y_true, y_pred_proba)
        avg_precision = average_precision_score(y_true, y_pred_proba)

        plt.figure(figsize=(8, 6))
        plt.plot(recall, precision, color='blue', lw=2,
                label=f'PR曲线 (AP = {avg_precision:.2f})')
        plt.xlabel('召回率 (Recall)')
        plt.ylabel('精确率 (Precision)')
        plt.title('精确率-召回率曲线')
        plt.legend(loc="lower left")
        plt.show()

    def plot_feature_importance(
        self,
        feature_importance: pd.DataFrame,
        top_n: int = 10,
        figsize: tuple = (10, 6)
    ):
        """
        
        绘制特征重要性

        Args:
            feature_importance: 包含特征重要性的DataFrame
            top_n: 显示前N个特征
            figsize: 图形大小
        """
        top_features = feature_importance.head(top_n)

        plt.figure(figsize=figsize)
        plt.barh(top_features['feature'], top_features['importance'])
        plt.xlabel('重要性')
        plt.ylabel('特征')
        plt.title(f'Top {top_n} 特征重要性')
        plt.gca().invert_yaxis()
        plt.tight_layout()
        plt.show()

    def plot_model_comparison(
        self,
        results: dict,
        metric: str = 'accuracy',
        figsize: tuple = (12, 6)
    ):
        """
        
        绘制模型性能对比

        Args:
            results: 模型结果字典
            metric: 要对比的指标
            figsize: 图形大小
        """
        model_names = list(results.keys())
        scores = [results[name]['metrics'][metric] for name in model_names]

        plt.figure(figsize=figsize)
        bars = plt.bar(model_names, scores)
        plt.xlabel('模型')
        plt.ylabel(metric.capitalize())
        plt.title(f'模型 {metric.capitalize()} 对比')
        plt.xticks(rotation=45)

        for bar in bars:
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.3f}',
                    ha='center', va='bottom')

        plt.tight_layout()
        plt.show()

    def print_classification_report(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        target_names: List[str] = None
    ):
        """
        
        打印分类报告

        Args:
            y_true: 真实标签
            y_pred: 预测标签
            target_names: 类别名称
        """
        from sklearn.metrics import classification_report

        print("\n" + "="*50)
        print("分类性能详情")
        print("="*50)
        print(classification_report(y_true, y_pred, target_names=target_names))