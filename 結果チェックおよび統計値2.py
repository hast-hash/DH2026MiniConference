import pandas as pd
import numpy as np
import os

# 1. ファイルの読み込み
base_dir = os.path.dirname(os.path.abspath(__file__))
#file_path = os.path.join(base_dir, 'results', 'correct_generated_answers_DYoRbZQE_instruct_10_ll_320260428_151700＿チューンド5回2回めtemperature確認用.csv')
#file_path = os.path.join(base_dir, 'results/発表用データ', 'correct_generated_answers_DYoRbZQE_instruct_10_ll_320260428_192655_チューンド1回3回め.csv')
file_path = os.path.join(base_dir, 'results/発表用データ', 'correct_generated_answers_gpt-4.1-2025-04-14_instruct_10_ll_320260428_190537_ベース1回2回め.csv')

df = pd.read_csv(file_path, index_col=0)

# --- 修正ポイント: 数字の列名を自動ですべて抽出 ---
# 列名が数字（'1', '10', '100'など）であるものをすべて探し、数値順にソート
trial_cols = sorted([col for col in df.columns if col.isdigit()], key=int)

# --- A. 試行回数間で異なる値があるか確認 ---
print(f"### 試行間の不一致確認 ###")
print(f"検出された試行数: {len(trial_cols)} ({', '.join(trial_cols)})")

# 試行が2回以上ある場合のみチェック
if len(trial_cols) >= 2:
    # ユニークな値が1より大きい（＝不一致がある）行を特定
    diff_mask = df[trial_cols].nunique(axis=1) > 1
    different_rows = df[diff_mask]

    if not different_rows.empty:
        print(f"全 {len(df)} 行中、{len(different_rows)} 行で試行結果が異なります。")
        print("不一致が発生している最初の5行:")
        print(different_rows.head())
    else:
        print("すべての試行で値が完全一致しています。")
else:
    print("試行が1回のみ（または未検出）のため、比較チェックをスキップします。")

print("-" * 30)

# --- B. 統計関数 ---
def get_accuracy(correct_answers, generated_answers):
    total = len(correct_answers)
    correct = sum(1 for a, b in zip(correct_answers, generated_answers) if a == b)
    accuracy = correct / total if total > 0 else 0
    print(f"Total: {total}, Correct: {correct}, Accuracy: {accuracy:.4f}")
    return total, correct, accuracy

def get_correlation2(correct_answers, generated_answers):
    s1 = pd.Series(correct_answers)
    s2 = pd.Series(generated_answers)
    p_corr = s1.corr(s2, method='pearson')
    s_corr = s1.corr(s2, method='spearman')
    print(f"Pearson: {p_corr:.4f}, Spearman: {s_corr:.4f}")
    return p_corr, s_corr

# --- C. 実行 (value と 存在する最初の試行を比較) ---
if len(trial_cols) > 0:
    first_trial = trial_cols[0]
    print(f"### 統計レポート (value vs 試行{first_trial}) ###")
    y_true = df['value'].tolist()
    y_pred = df[first_trial].tolist()

    get_accuracy(y_true, y_pred)
    get_correlation2(y_true, y_pred)
else:
    print("エラー: 試行データ（数字の列名）が見つかりませんでした。")