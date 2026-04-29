import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

# 1. ファイルの読み込み
base_dir = os.path.dirname(os.path.abspath(__file__))
base_dir = base_dir + '/results/発表用データ/'
bert_df = pd.read_csv(base_dir + 'BERT_スコアまとめ_min_max_integer_20260428_191213.csv')
base_df = pd.read_csv(base_dir + 'correct_generated_answers_gpt-4.1-2025-04-14_instruct_10_ll_320260428_190537_ベース1回2回め.csv')
tuned_df = pd.read_csv(base_dir + 'correct_generated_answers_DYoRbZQE_instruct_10_ll_320260428_192655_チューンド1回3回め.csv')

# 2. データの統合と整合性チェック
# カラム名を「正解スコア」から「Human Judgment」に変更
bert_df = bert_df.rename(columns={'正解スコア': 'Human Judgment'})
# 他の2つのファイルから「1」の列を抜き出し
merged_df = bert_df.copy()
merged_df['Base_1'] = base_df.iloc[:, 2]  # インデックス2が「1」の列
merged_df['Tuned_1'] = tuned_df.iloc[:, 2]

# valueの値と正解スコアの一致確認
check_base = (bert_df['Human Judgment'] == base_df['value']).all()
check_tuned = (bert_df['Human Judgment'] == tuned_df['value']).all()
print(f"Baseのvalue一致確認: {check_base}")
print(f"Tunedのvalue一致確認: {check_tuned}")

# まとめたCSVを保存
merged_df.to_csv(base_dir + 'merged_BERT_LLM_scores.csv', index=False)

# 3. 可視化設定
labels = [0, 1, 2, 3, 4, 5]
models = [
    'MPNet-Base', 
    'Paraphrase-MPNet-Base', 
    'Paraphrase-MPNet-Influence', 
    'Base_1', 
    'Tuned_1'
]

# --- ヒートマップ1: スコア分布図 ---
plt.figure(figsize=(12, 8))
# データの傾向を見やすくするため、最初の50サンプル程度を可視化（全量の場合は head() を外してください）
#sns.heatmap(merged_df.head(50), annot=True, cmap="YlGnBu", cbar_kws={'label': 'Score'})
sns.heatmap(merged_df, annot=False, cmap="YlGnBu", cbar_kws={'label': 'Score'})
plt.xticks(rotation=45, ha='right')
plt.title("Score Distribution Heatmap (First 50 samples)")
plt.xlabel("Columns")
plt.ylabel("Sample Index")
plt.tight_layout()
plt.show()

# --- ヒートマップ2: 各モデルの混同行列 ---
fig, axes = plt.subplots(2, 3, figsize=(18, 10))
axes = axes.flatten()

for i, model in enumerate(models):
    cm = confusion_matrix(merged_df['Human Judgment'], merged_df[model], labels=labels)
    
    sns.heatmap(
        cm, 
        annot=True, 
        fmt="d", 
        cmap="Blues", 
        xticklabels=labels, 
        yticklabels=labels, 
        ax=axes[i]
    )
    axes[i].set_title(f"Confusion Matrix: {model}")
    axes[i].set_xlabel("Predicted")
    axes[i].set_ylabel("True")

# 余ったサブプロット（6つ目）を非表示にする
if len(models) < len(axes):
    axes[-1].axis('off')

plt.tight_layout()
plt.show()