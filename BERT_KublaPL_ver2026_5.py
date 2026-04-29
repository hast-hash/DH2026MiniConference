# -*- coding: utf-8 -*-
import pandas as pd
import numpy as np
import os
import time
import torch
from typing import List, Dict
from sentence_transformers import SentenceTransformer
from scipy.stats import pearsonr, spearmanr
from huggingface_hub import hf_hub_download
import warnings

warnings.filterwarnings('ignore')

class GlobalModelComparator:
    def __init__(self, data_dir: str = "./", use_huggingface: bool = True):
        self.data_dir = data_dir
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.hf_token = os.environ.get("HUGGINGFACE_TOKEN")
        
        self.models_config = {
            "MPNet-Base": "sentence-transformers/all-mpnet-base-v2",
            "Paraphrase-MPNet-Base": "sentence-transformers/paraphrase-mpnet-base-v2",
            "Paraphrase-MPNet-Influence": "hast2/2025-paraphrase_mpnet_influence_v1"
        }
        
        self.raw_similarities = {} 

    def load_data(self, repo_id: str, filename: str) -> pd.DataFrame:
        print(f"データをロード中: {filename}...")
        filepath = hf_hub_download(repo_id=repo_id, filename=filename, repo_type="dataset", token=self.hf_token)
        df = pd.read_csv(filepath)
        df = df.rename(columns={'textA': 'sentence1', 'textB': 'sentence2', 'value': 'score'})
        return df

    def calculate_all(self, df: pd.DataFrame):
        s1 = df['sentence1'].tolist()
        s2 = df['sentence2'].tolist()

        for name, path in self.models_config.items():
            print(f"\n[実行] {name}")
            model = SentenceTransformer(path, device=self.device, token=self.hf_token)
            
            emb1 = model.encode(s1, convert_to_tensor=True, show_progress_bar=True)
            emb2 = model.encode(s2, convert_to_tensor=True, show_progress_bar=True)
            
            cos_sim = torch.nn.functional.cosine_similarity(emb1, emb2)
            self.raw_similarities[name] = cos_sim.cpu().numpy()
            
            del model, emb1, emb2
            if torch.cuda.is_available(): torch.cuda.empty_cache()

    def get_scaled_scores(self, method: str) -> Dict[str, np.ndarray]:
        all_vals = np.concatenate(list(self.raw_similarities.values()))
        g_min, g_max, g_mean = np.min(all_vals), np.max(all_vals), np.mean(all_vals)
        
        scaled = {}
        for name, scores in self.raw_similarities.items():
            s = 5 * (scores - g_min) / (g_max - g_min)
            
            if method == "min_max":
                pass
            elif method == "min_max_integer":
                s = np.rint(s).astype(int)
            elif method == "sigmoid":
                s = 5 / (1 + np.exp(-10 * (scores - g_mean)))
            else: # linear
                s = (scores + 1) * 2.5
            
            scaled[name] = np.clip(s, 0, 5)
        return scaled

    # 追加: 正解数と正確性を計算するメソッド
    def get_accuracy_metrics(self, correct_answers, generated_answers):
        total = len(generated_answers)
        correct = np.sum(np.array(correct_answers) == np.array(generated_answers))
        accuracy = correct / total if total > 0 else 0
        return total, correct, accuracy

    def save_detailed_csv(self, df_base: pd.DataFrame, scaled_dict: Dict[str, np.ndarray], method: str):
        output_df = df_base[['score']].copy()
        output_df.columns = ['正解スコア']
        
        for name, scores in scaled_dict.items():
            output_df[name] = scores
            
        os.makedirs(os.path.join(self.data_dir, "results"), exist_ok=True)
        ts = time.strftime("%Y%m%d_%H%M%S")
        filename = f"BERT_スコアまとめ_{method}_{ts}.csv"
        path = os.path.join(self.data_dir, "results", filename)
        
        output_df.to_csv(path, index=False, encoding='utf-8-sig')
        print(f"\n✓ 詳細CSVを保存しました: {path}")
        return path

def main():
    repo_id = "hast2/KublaPL"
    filename = "2.0.0/STSdataset_KublaPL_3.csv"
    method = "min_max_integer"
    
    comparator = GlobalModelComparator()
    
    try:
        df_eval = comparator.load_data(repo_id, filename)
        comparator.calculate_all(df_eval)
        scaled_scores = comparator.get_scaled_scores(method)
        csv_path = comparator.save_detailed_csv(df_eval, scaled_scores, method)
        
        # 簡易サマリー表示（更新版）
        print("\n" + "="*115)
        print(f"結果サマリー (スケーリング手法: {method})")
        # ヘッダーに Correct と Accuracy を追加
        header = f"{'Model Name':<28} | {'Pearson r':<10} | {'Correct/Total':<15} | {'Accuracy':<10} | {'Raw Min/Max':<15}"
        print(header)
        print("-" * 115)
        
        for name, scores in scaled_scores.items():
            # 相関係数
            p_r, _ = pearsonr(scores, df_eval['score'].values)
            
            # 正答数と正確性の計算
            total, correct, accuracy = comparator.get_accuracy_metrics(df_eval['score'].values, scores)
            
            # スケーリング前の値
            raw_vals = comparator.raw_similarities[name]
            r_min, r_max = np.min(raw_vals), np.max(raw_vals)
            
            # まとめて表示
            metrics_str = f"{correct}/{total}"
            print(f"{name:<28} | {p_r:.4f}     | {metrics_str:<15} | {accuracy:.2%}   | {r_min:.3f} / {r_max:.3f}")
            
    except Exception as e:
        print(f"エラー: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()