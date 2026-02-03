"""
客户流失预测模型训练主程序

该程序整合数据预处理、模型训练和评估的完整流程
"""

import os
import sys
import argparse
import pandas as pd
import numpy as np

from data_preprocessing import DataPreprocessor
from model_training import ModelTrainer
from visualization import DataVisualizer, ModelEvaluator


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='客户流失预测模型训练')
    parser.add_argument('--data-path', type=str,
                       default='./data/raw/Telco-Customer-Churn.csv',
                       help='数据文件路径')
    parser.add_argument('--output-dir', type=str,
                       default='./demo/models',
                       help='模型输出目录')
    parser.add_argument('--visualize', action='store_true',
                       help='是否生成可视化图表')
    parser.add_argument('--optimize', action='store_true',
                       help='是否进行超参数优化')
    parser.add_argument('--target-recall', type=float, default=0.75,
                       help='目标召回率（用于阈值优化）')

    args = parser.parse_args()

    print("="*60)
    print("客户流失预测模型训练")
    print("="*60)

    data_path = args.data_path
    output_dir = args.output_dir

    if not os.path.exists(data_path):
        print(f"错误：数据文件不存在: {data_path}")
        sys.exit(1)

    print(f"\n1. 加载数据...")
    print(f"   数据路径: {data_path}")

    preprocessor = DataPreprocessor(data_path)
    df = preprocessor.load_data()
    print(f"   数据形状: {df.shape}")

    print(f"\n2. 数据清洗...")
    df_clean = preprocessor.clean_data()
    print(f"   清洗后数据形状: {df_clean.shape}")

    print(f"\n3. 编码分类特征...")
    df_encoded = preprocessor.encode_categorical_features(df_clean)
    print(f"   编码完成")

    if args.visualize:
        print(f"\n4. 数据可视化...")
        visualizer = DataVisualizer()
        
        print("   - 绘制缺失值分布")
        visualizer.plot_missing_values(df_clean)
        
        print("   - 绘制数值特征分布")
        numerical_cols = ['tenure', 'MonthlyCharges', 'TotalCharges']
        visualizer.plot_distribution(df_encoded, numerical_cols)
        
        print("   - 绘制特征相关性热力图")
        visualizer.plot_correlation_heatmap(df_encoded)

    print(f"\n5. 划分训练集和测试集...")
    trainer = ModelTrainer(random_state=42)
    X_train, X_test, y_train, y_test = trainer.split_data(
        df_encoded,
        target_col='Churn',
        test_size=0.3,
        stratify=True
    )
    print(f"   训练集: {X_train.shape}")
    print(f"   测试集: {X_test.shape}")

    print(f"\n6. 训练多个模型...")
    model_names = [
        'KNN', 'SVM', 'RandomForest', 'LogisticRegression',
        'DecisionTree', 'AdaBoost', 'GradientBoosting'
    ]
    results = trainer.train_multiple_models(
        X_train, y_train, X_test, y_test, model_names
    )

    print(f"\n7. 模型性能对比...")
    print(f"   最佳模型: {trainer.best_model_name}")
    print(f"   最佳准确率: {trainer.best_score:.4f}")

    if args.visualize:
        print(f"\n8. 模型评估可视化...")
        evaluator = ModelEvaluator()
        
        print("   - 绘制模型性能对比")
        evaluator.plot_model_comparison(results, metric='accuracy')
        
        best_model = trainer.best_model
        y_pred = best_model.predict(X_test)
        
        print("   - 绘制混淆矩阵")
        evaluator.plot_confusion_matrix(
            y_test, y_pred,
            class_names=['未流失', '流失']
        )
        
        try:
            y_pred_proba = best_model.predict_proba(X_test)[:, 1]
            print("   - 绘制ROC曲线")
            evaluator.plot_roc_curve(
                y_test, y_pred_proba,
                model_name=trainer.best_model_name
            )
            
            print("   - 绘制精确率-召回率曲线")
            evaluator.plot_precision_recall_curve(y_test, y_pred_proba)
        except:
            print("   - 该模型不支持概率预测")

    print(f"\n9. XGBoost模型优化...")
    if args.optimize:
        print("   执行网格搜索...")
        best_xgb, xgb_results = trainer.optimize_xgboost(
            X_train, y_train, X_test, y_test, scoring='recall'
        )
        print(f"   最佳参数: {xgb_results['best_params']}")
        print(f"   最佳召回率: {xgb_results['best_score']:.4f}")
        
        final_model = best_xgb
        model_name = 'optimized_xgb'
    else:
        print("   使用默认参数训练XGBoost...")
        from xgboost import XGBClassifier
        xgb_model = XGBClassifier(
            random_state=42,
            eval_metric='logloss',
            use_label_encoder=False
        )
        xgb_model.fit(X_train, y_train)
        final_model = xgb_model
        model_name = 'xgb'

    print(f"\n10. 模型评估...")
    y_pred_final = final_model.predict(X_test)
    evaluator = ModelEvaluator()
    evaluator.print_classification_report(
        y_test, y_pred_final,
        target_names=['未流失', '流失']
    )

    print(f"\n11. 寻找最佳分类阈值...")
    try:
        y_pred_proba = final_model.predict_proba(X_test)[:, 1]
        best_threshold, precision, recall = trainer.find_optimal_threshold(
            y_test, y_pred_proba, target_recall=args.target_recall
        )
        print(f"   目标召回率: {args.target_recall:.0%}")
        print(f"   推荐阈值: {best_threshold:.3f}")
        print(f"   对应精确率: {precision:.2%}")
        print(f"   对应召回率: {recall:.2%}")
    except:
        print("   阈值优化失败")

    print(f"\n12. 特征重要性分析...")
    try:
        feature_importance = trainer.get_feature_importance(
            final_model, X_train.columns.tolist()
        )
        print("\n   Top 10 特征重要性:")
        print(feature_importance.head(10).to_string(index=False))
        
        if args.visualize:
            print("   - 绘制特征重要性")
            evaluator.plot_feature_importance(feature_importance, top_n=10)
    except:
        print("   特征重要性分析失败")

    print(f"\n13. 保存模型...")
    os.makedirs(output_dir, exist_ok=True)
    model_path = os.path.join(output_dir, f'{model_name}_churn_model.pkl')
    trainer.save_model(
        final_model, 
        model_path,
        label_encoders=preprocessor.label_encoders,
        feature_columns=X_train.columns.tolist(),
        scaler=preprocessor.scaler
    )

    print(f"\n{'='*60}")
    print("训练完成！")
    print(f"{'='*60}")
    print(f"\n模型已保存至: {model_path}")
    print(f"\n使用以下命令启动Web应用:")
    print(f"  cd demo/app")
    print(f"  streamlit run main.py")


if __name__ == '__main__':
    main()