import pandas as pd
import glob
import os
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

def train():
    # 1. 寻找最新的数据文件
    list_of_files = glob.glob('pose_data_*.csv') 
    if not list_of_files:
        print("未找到数据文件！请先运行 work.py 进行数据采集。")
        return
    
    latest_file = max(list_of_files, key=os.path.getctime)
    print(f"正在加载数据文件: {latest_file}")

    # 2. 加载数据
    df = pd.read_csv(latest_file)
    
    # 检查数据量
    print(f"原始数据条数: {len(df)}")
    if len(df) < 50:
        print("数据量太少，建议采集更多数据（至少几百帧）后再训练。")
        # 也可以选择继续，但效果可能不好
    
    # 特征与标签
    # 使用 HeadTilt, ShoulderTilt, NeckRatio 作为特征
    X = df[['HeadTilt', 'ShoulderTilt', 'NeckRatio']]
    y = df['Label']

    # 3. 划分训练集和测试集
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # 4. 训练模型 (随机森林)
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train, y_train)

    # 5. 验证模型
    y_pred = clf.predict(X_test)
    
    print("\n--- 模型评估报告 ---")
    print(classification_report(y_test, y_pred, target_names=['Good', 'Bad']))
    
    print("\n--- 混淆矩阵 ---")
    print(confusion_matrix(y_test, y_pred))

    # 6. 保存模型
    model_filename = 'posture_model.pkl'
    joblib.dump(clf, model_filename)
    print(f"\n模型已保存为: {model_filename}")
    print("现在你可以在 work.py 中加载这个模型来替代死板的规则了！")

    # 7. 特征重要性分析
    feature_importance = pd.DataFrame({
        'feature': X.columns,
        'importance': clf.feature_importances_
    }).sort_values('importance', ascending=False)
    
    print("\n--- 特征重要性 (Research Value) ---")
    print(feature_importance)
    
    # 简单的可视化
    try:
        plt.figure(figsize=(10,6))
        sns.barplot(x='importance', y='feature', data=feature_importance)
        plt.title('Feature Importance for Posture Classification')
        plt.tight_layout()
        plt.show()
    except:
        print("无法显示图表，可能是缺少绘图库支持。")

if __name__ == "__main__":
    train()
