<<<<<<< HEAD
# 电信客户流失预测系统

<div align="center">

![Python](https://img.shields.io/badge/python-3.8+-blue.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)
![Status](https://img.shields.io/badge/status-active-success.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-red.svg)

**基于机器学习的智能客户流失预测与风险评估系统**

[功能演示](#功能演示) • [快速开始](#快速开始) • [项目结构](#项目结构) • [模型性能](#模型性能) • [技术栈](#技术栈)

</div>

---

## 项目概述

本项目是一个完整的端到端机器学习项目，旨在通过分析电信客户的历史行为数据，构建高精度的预测模型来识别可能流失的客户，并提供个性化的挽留策略建议。

### 业务价值

- **流失预测**：准确识别高风险客户，提前采取挽留措施
- **风险分析**：深入分析流失驱动因素，为业务决策提供数据支持
- **策略建议**：基于客户特征生成个性化的挽留策略
- **成本优化**：精准投放挽留资源，降低客户流失成本

### 核心特性

- 🎯 **高精度预测**：基于XGBoost模型，测试集准确率达80%+
- 📊 **交互式可视化**：Streamlit驱动的Web界面，实时风险评估
- 🔍 **特征重要性分析**：识别关键风险驱动因素
- 💡 **智能策略推荐**：基于业务规则生成个性化挽留方案
- 🚀 **快速部署**：模块化设计，易于集成到现有系统

---

## 功能演示

### 1. 客户流失风险评估

系统仅需5个核心特征即可生成高精度的流失风险评估：

- **合同类型**：月度/年度/两年期合同
- **在网时长**：客户使用服务的月数
- **互联网服务类型**：光纤/DSL/无互联网
- **在线安全服务**：是否订阅在线安全
- **技术支持服务**：是否享受技术支持

### 2. 风险等级划分

系统根据流失概率将客户分为5个风险等级：

| 风险等级 | 流失概率范围 | 建议行动 |
|---------|-------------|---------|
| 🚨 紧急高风险 | ≥ 70% | 立即电话挽留 |
| ⚠️ 高风险 | 50% - 70% | 24小时专员介入 |
| 📈 中风险 | 35% - 50% | 推送定向优惠 |
| 📉 关注中 | 20% - 35% | 下次营销重点关怀 |
| ✅ 低风险 | < 20% | 常规维护与交叉销售 |

### 3. 个性化挽留策略

系统自动生成针对性的挽留策略：

- **合约升级计划**：针对月度合同客户，提供转年约优惠
- **增值服务体验**：免费开通在线安全和技术支持服务
- **服务质量保障**：为光纤用户提供网络质量专项检测
- **客户价值维护**：基于LTV估算，制定差异化投入策略

---

## 快速开始

### 环境要求

- Python 3.8+
- pip 包管理器

### 安装步骤

1. **克隆仓库**

```bash
git clone https://github.com/LuckLiang1/customer-churn-prediction.git
cd customer-churn-prediction
```

2. **创建虚拟环境（推荐）**

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Linux/Mac
source venv/bin/activate
```

3. **安装依赖**

```bash
pip install -r requirements.txt
```

4. **运行Web应用**

```bash
cd demo/app
streamlit run main.py
```

应用将在浏览器中自动打开：`http://localhost:8501`

### 使用Jupyter Notebook

如果你想探索数据分析和模型训练过程：

```bash
jupyter notebook notebooks/customer-churn-prediction.ipynb
```

---

## 项目结构

```
customer-churn-prediction/
├── data/                          # 数据目录
│   ├── raw/                       # 原始数据
│   │   └── Telco-Customer-Churn.csv
│   └── processed/                 # 预处理后的数据
│       ├── Telco-Customer-Churn.csv
│       └── Telco-Customer-Churn_1.csv
├── demo/                          # 部署应用
│   ├── app/                       # Streamlit应用
│   │   ├── main.py                # Web界面主程序
│   │   └── model_loader.py        # 模型加载和预测逻辑
│   └── models/                    # 训练好的模型
│       └── optimized_xgb_churn_model.pkl
├── notebooks/                     # Jupyter笔记本
│   └── customer-churn-prediction.ipynb
├── src/                           # 源代码
│   ├── __init__.py                # 包初始化文件
│   ├── data_preprocessing.py       # 数据预处理模块
│   ├── model_training.py           # 模型训练模块
│   ├── visualization.py            # 可视化模块
│   └── train_model.py             # 训练主程序
├── requirements.txt                # 项目依赖
├── README.md                       # 项目说明文档
└── .gitignore                      # Git忽略文件
```

---

## 模型性能

### 模型对比

| 模型 | 准确率 | 召回率 | F1分数 | ROC-AUC |
|-----|-------|-------|--------|---------|
| XGBoost (优化后) | 0.71 | 0.83 | 0.60 | 0.83 |
| 随机森林 | 0.79 | 0.55 | 0.65 | 0.83 |
| 逻辑回归 | 0.78 | 0.52 | 0.63 | 0.81 |
| SVM | 0.77 | 0.50 | 0.61 | 0.80 |
| KNN | 0.76 | 0.48 | 0.59 | 0.78 |

### 特征重要性 Top 5

1. **Contract（合同类型）** - 影响权重：43%
2. **TechSupport（技术支持）** - 影响权重：12%
3. **OnlineSecurity（在线安全）** - 影响权重：9%
4. **TotalCharges（总费用）** - 影响权重：7%
5. **tenure（在网时长）** - 影响权重：7%

前5个特征累计贡献约78%的预测能力

### 业务洞察

- 月度合同客户的流失率是两年期合同的**5倍**
- 在网时长<12个月的新客户流失风险显著高于老客户
- 光纤用户对服务质量要求高，流失率相对较高
- 缺乏技术支持和在线安全服务的客户更容易流失

---

## 技术栈

### 数据处理与分析
- **Pandas** - 数据处理和分析
- **NumPy** - 数值计算
- **Missingno** - 缺失值可视化

### 机器学习
- **Scikit-learn** - 传统机器学习算法
- **XGBoost** - 梯度提升决策树
- **CatBoost** - 类别特征优化的梯度提升

### 可视化
- **Matplotlib** - 基础绘图
- **Seaborn** - 统计可视化
- **Plotly** - 交互式图表

### Web应用
- **Streamlit** - 快速构建数据应用

### 模型管理
- **Joblib** - 模型序列化

---

## 数据说明

### 数据集来源

本项目使用Kaggle公开数据集：[Telco Customer Churn](https://www.kaggle.com/blastchar/telco-customer-churn)

### 数据集规模

- **样本数量**：7,043条客户记录
- **特征数量**：20个特征（包括目标变量）
- **流失比例**：26.5% (1,869/7,043)

### 特征说明

| 特征名 | 类型 | 说明 |
|-------|------|------|
| customerID | 字符串 | 客户唯一标识 |
| gender | 分类 | 性别 |
| SeniorCitizen | 分类 | 是否为老年公民 |
| Partner | 分类 | 是否有伴侣 |
| Dependents | 分类 | 是否有家属 |
| tenure | 数值 | 在网时长（月） |
| PhoneService | 分类 | 是否有电话服务 |
| MultipleLines | 分类 | 是否有多条线路 |
| InternetService | 分类 | 互联网服务类型 |
| OnlineSecurity | 分类 | 是否有在线安全 |
| OnlineBackup | 分类 | 是否有在线备份 |
| DeviceProtection | 分类 | 是否有设备保护 |
| TechSupport | 分类 | 是否有技术支持 |
| StreamingTV | 分类 | 是否有电视流媒体 |
| StreamingMovies | 分类 | 是否有电影流媒体 |
| Contract | 分类 | 合同类型 |
| PaperlessBilling | 分类 | 是否无纸化账单 |
| PaymentMethod | 分类 | 付款方式 |
| MonthlyCharges | 数值 | 月费用 |
| TotalCharges | 数值 | 总费用 |
| Churn | 目标变量 | 是否流失 |

---


### 使用模块化代码训练模型

项目提供了模块化的代码结构，便于维护和扩展：

```bash
# 使用训练脚本（推荐）
cd src
python train_model.py --help

# 基本训练
python train_model.py

# 带可视化的训练
python train_model.py --visualize

# 带超参数优化的训练
python train_model.py --optimize --visualize

# 指定数据路径和输出目录
python train_model.py \
    --data-path ./data/raw/Telco-Customer-Churn.csv \
    --output-dir ./demo/models \
    --optimize \
    --visualize
```

### 在Python中使用模块

```python
from src.data_preprocessing import DataPreprocessor
from src.model_training import ModelTrainer
from src.visualization import DataVisualizer, ModelEvaluator

# 数据预处理
preprocessor = DataPreprocessor('./data/raw/Telco-Customer-Churn.csv')
df = preprocessor.load_data()
df_clean = preprocessor.clean_data()
df_encoded = preprocessor.encode_categorical_features(df_clean)

# 模型训练
trainer = ModelTrainer(random_state=42)
X_train, X_test, y_train, y_test = trainer.split_data(df_encoded)
results = trainer.train_multiple_models(X_train, y_train, X_test, y_test)

# 模型评估
evaluator = ModelEvaluator()
best_model = trainer.best_model
y_pred = best_model.predict(X_test)
evaluator.print_classification_report(y_test, y_pred, target_names=['未流失', '流失'])
```

---

### 传统部署

1. **安装依赖**

```bash
pip install -r requirements.txt
```

2. **运行应用**

```bash
cd demo/app
streamlit run main.py --server.port 8501
```

3. **访问应用**

打开浏览器访问：`http://localhost:8501`

---


## 后续改进方向

- [ ] 添加A/B测试验证
- [ ] 加入更多客户行为数据
- [ ] 尝试集成学习
- [ ] 加入模型版本管理


---


<div align="center">

**如果这个项目对你有帮助，请给一个⭐️ Star！**

</div>
=======
# customer-churn-prediction
>>>>>>> 69b56fd9b67201b6b2dcbcb0b29a344930b293f5
