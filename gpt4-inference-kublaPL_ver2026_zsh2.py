# -*- coding: utf-8 -*-
"""
Created on Fri Dec  6 10:52:22 2024

@author: hast
"""
#入力ファイル
#dataset_test.csv
#STSdataset_KublaPL.csv
#gpt4-inference-base
#
# 実行例（zshターミナルから）：
#   python gpt4-inference-kublaPL_ver2025_base_zsh.py --mode cli
# Spyderから実行する場合は --mode を省略するか --mode gui を指定

# ライブラリインポート
import sys
import os
import argparse

parser = argparse.ArgumentParser()
parser.add_argument('--mode', default='gui') # デフォルトをSpyder用に設定
args = parser.parse_args()
# ここで確実に表示させる
print(f"DEBUG: Selected mode is -> {args.mode}")
if args.mode == "cli":
    is_spyder=False
    print("zsh（ターミナル）から起動されました。CLI向けの処理を開始します。")
elif args.mode == "gui":
    is_spyder=True
    print("Spyderから起動されました。GUI向けの処理を開始します。")
else:
    is_spyder=True

if is_spyder:
    import subprocess
    # Pythonの中からpipを呼び出す正しい書き方
    subprocess.check_call([sys.executable, "-m", "pip", "install", "tiktoken"])

import pandas as pd
from openai import OpenAI
import openai
import json
import tiktoken
import time
import numpy as np
from huggingface_hub import hf_hub_download
import re
from datetime import datetime

##########################
##########################
##########################
#Baseモデル、ファインチューニングモデルを変更する場合
#model_list, model_id, finetune_switch=Trueを変更
#
###########################
###########################
###########################


#繰り返し回数
repeating=1

model_name = "gpt-4.1-2025-04-14" # 利用するモデル、gpt-4.1
temperature=0.0001

model_list={
    "Aa503MQm": 2,
    "AaAFWhDl": 1,
    "AcClOjXY": 1,
    "AcChZ40H": 3,
    "AcDNkmWm": 4,
    "AcDNd6gU": 5,
    "AcLPVcba": 6,
    "AcLKD3w8": 7,
    "gpt4": 8,
    "gpt-4.1-2025-04-14": 10,
    "gpt4-2": 9,
    "CkAYyMLC": 6,
    "CkIxhJkT": 10,
    "DYoRbZQE": 10,

}
#model_id = "AZW6sVDi" #30件 instruct prompt 1 最初
#model_id = "AZzePe9t" #30件 instruct prompt 2
#model_id = "Aa503MQm" #404件 instruct prompt 2
#model_id = "AaAFWhDl" #404件 instruct prompt 1
#model_id = "AcClOjXY" #404件 instruct prompt 1 no sentencebert valuefloat
#model_id = "AcChZ40H" #404件 instruct prompt 3 no sentencebert valuefloat
#model_id = "AcDNkmWm" #404件 instruct prompt 4 rating
#model_id = "AcDNd6gU" #404件 instruct prompt 5 rating
#model_id = "AcLPVcba" #404件 instruct prompt 6 show how you think
#model_id = "AcLKD3w8" #404件 instruct prompt 7 show how you think
#model_id = "gpt4-2" #404件 instruct prompt 9 same as 7 0-5 increase 1
model_id = "DYoRbZQE" #404件 instruct prompt 8 same as 6 0-5 increase 1
#model_id = "gpt-4.1-2025-04-14"

#instruct prompt number
instruct_prompt_number=model_list[model_id]
#batch lines: number of lines included in one batch for evaluation file
batch_lines=3 #used for evaluation file name
#fine-tuned switch if True use fine-tuned model
#finetune_switch=True
finetune_switch=True

instruct_prompt_dataset=[
    ["",""],
    ["You are a rater who evaluates the influence relationships of literary texts. You will be provided with two English literary texts. TEXTB is thought to have influenced TEXTA. Your task is to assign a score for the degree of influence within the range 0-5 in increments of 1. 5 is considered to be the most influential.",""],
    ["You are a rater who evaluates the influence relationships or document similarity of literary texts. You will be provided with two English literary texts. TEXTB is supposed to have influenced TEXTA. Your task is to first create word embeddings of the two texts, then to compare these two word embeddings, and finally to assign a score to the result of the comparison, the degree of influence, within the range 0 to 5 in increments of 1. 5 is considered the most influential.",""],
    ["You are a rater who evaluates the influence relationships or document similarity of literary texts. You will be provided with two English literary texts. TEXTB is supposed to have influenced TEXTA. Your task is to first create word embeddings of the two texts, then to compare these two word embeddings, and finally to assign a score to the result of the comparison, the degree of influence, within the range 0 to 5.0 in increments of 0.1. 5.0 is considered the most influential. You should show only final score and do not show any other text.",""],
    ["You are a rater who evaluates the influence relationships of literary texts. You will be provided with two English literary texts. TEXTB is thought to have influenced TEXTA. Your task is to assign a score for the degree of influence within the range of 0 to 5 in increments of 1. 5 is considered to be the most influential. You should only show the final score and not any other text. Use the following rating criteria. Rating criteria- 5: Critics mentioned and strongly influenced - citation 4: Critics mentioned and moderately influenced – source, borrowing, repeating the same theme, self-citation, precedent example 3: Critics mentioned and somewhat influenced – association, source 2: Influence mentioned but not admitted – source text A and influenced text B but different lines critic mentioned – e.g. Kubla Khan’s text but in different lines and Paradise Lost 1: Influence may not exist – Influence not mentioned, but the same or similar taste author’s texts – e.g. Coleridge and Wordsworth 0: No influence – not mentioned.",""],
    ["You are a rater who evaluates literary texts' influence relationships or document similarity. You will be provided with two English literary texts. TEXTB is supposed to have influenced TEXTA. Your task is first to create word embeddings of the two texts, then to compare these two-word embeddings, and finally to assign a score to the result of the comparison, the degree of influence, within the range 0 to 5 in increments of 1. 5 is considered the most influential. You should only show the final score and not any other text. Use the following rating criteria. Rating criteria- 5: Critics mentioned and strongly influenced - citation 4: Critics mentioned and moderately influenced – source, borrowing, repeating the same theme, self-citation, precedent example 3: Critics mentioned and somewhat influenced – association, source 2: Influence mentioned but not admitted – source text A and influenced text B but different lines critic mentioned – e.g. Kubla Khan’s text but in different lines and Paradise Lost 1: Influence may not exist – Influence not mentioned, but the same or similar taste author’s texts – e.g. Coleridge and Wordsworth 0: No influence – not mentioned.",""],
    ["You are a rater who evaluates the influence relationships of literary texts. You will be provided with two English literary texts. TEXTB is thought to have influenced TEXTA. Your task is to assign a score for the degree of influence within the range of 0 to 5 in increments of 1. 5 is considered to be the most influential. You should show how you think step by step and show the final score with the tag <Final Score>. Use the following rating criteria. Rating criteria- 5: Critics mentioned and strongly influenced - citation 4: Critics mentioned and moderately influenced – source, borrowing, repeating the same theme, self-citation, precedent example 3: Critics mentioned and somewhat influenced – association, source 2: Influence mentioned but not admitted – source text A and influenced text B but different lines critic mentioned – e.g. Kubla Khan’s text but in different lines and Paradise Lost 1: Influence may not exist – Influence not mentioned, but the same or similar taste author’s texts – e.g. Coleridge and Wordsworth 0: No influence – not mentioned.",""],
    ["You are a rater who evaluates literary texts' influence relationships or document similarity. You will be provided with two English literary texts. TEXTB is supposed to have influenced TEXTA. Your task is first to create word embeddings of the two texts, then to compare these two-word embeddings, and finally to assign a score to the result of the comparison, the degree of influence, within the range 0 to 5 in increments of 1. 5 is considered the most influential. You should show how you think step by step and show the final score with the tag <Final Score>. Use the following rating criteria. Rating criteria- 5: Critics mentioned and strongly influenced - citation 4: Critics mentioned and moderately influenced – source, borrowing, repeating the same theme, self-citation, precedent example 3: Critics mentioned and somewhat influenced – association, source 2: Influence mentioned but not admitted – source text A and influenced text B but different lines critic mentioned – e.g. Kubla Khan’s text but in different lines and Paradise Lost 1: Influence may not exist – Influence not mentioned, but the same or similar taste author’s texts – e.g. Coleridge and Wordsworth 0: No influence – not mentioned.",""],
    ["You are a rater who evaluates the influence relationships of literary texts. You will be provided with two English literary texts. TEXTB is thought to have influenced TEXTA. Your task is to assign a score for the degree of influence within the range of 0 to 5. 5 is considered to be the most influential. You should show how you think step by step and show the final score with the tag <Final Score>. Use the following rating criteria. Rating criteria- 5: Critics mentioned and strongly influenced - citation 4: Critics mentioned and moderately influenced – source, borrowing, repeating the same theme, self-citation, precedent example 3: Critics mentioned and somewhat influenced – association, source 2: Influence mentioned but not admitted – source text A and influenced text B but different lines critic mentioned – e.g. Kubla Khan’s text but in different lines and Paradise Lost 1: Influence may not exist – Influence not mentioned, but the same or similar taste author’s texts – e.g. Coleridge and Wordsworth 0: No influence – not mentioned.",""],
    ["You are a rater who evaluates literary texts' influence relationships or document similarity. You will be provided with two English literary texts. TEXTB is supposed to have influenced TEXTA. Your task is first to create word embeddings of the two texts, then to compare these two-word embeddings, and finally to assign a score to the result of the comparison, the degree of influence, within the range 0 to 5. 5 is considered the most influential. You should show how you think step by step and show the final score with the tag <Final Score>. Use the following rating criteria. Rating criteria- 5: Critics mentioned and strongly influenced - citation 4: Critics mentioned and moderately influenced – source, borrowing, repeating the same theme, self-citation, precedent example 3: Critics mentioned and somewhat influenced – association, source 2: Influence mentioned but not admitted – source text A and influenced text B but different lines critic mentioned – e.g. Kubla Khan’s text but in different lines and Paradise Lost 1: Influence may not exist – Influence not mentioned, but the same or similar taste author’s texts – e.g. Coleridge and Wordsworth 0: No influence – not mentioned.",""],
    ["You are a rater who evaluates the influence relationships of literary texts. You will be provided with two English literary texts. TEXTB may have influenced TEXTA. Your task is to analyze in detail the influence of TEXTB on TEXTA. You need to show whether TEXTB influences TEXTA or not, and show whether there is an academic reference to the influence between the two texts or not. Lastly, you should explain your thought process step by step and show the final score with the tag <Final Score>.","First, judge if TEXTB influences TEXTA. If you judge that TEXTB influences TEXTA, explain how TEXTB might influence TEXTA. Cite the relevant phrases or lines of source text from TEXTB and of target text from TEXTA. Explain how those texts are influenced based on the quotations. Also, if you judge that there is any academic reference to the influence between the two texts, say there is a reference by critics. If you do not think TEXTB influences TEXTA, explain why. Your task is to assign a score for the degree of influence within the range of 0 to 5 in increments of 1-the value must be an integer. 5 is considered to be the most influential. You should explain your thought process step by step and include the final score with the tag <Final Score>. e.g. <Final Score> 5. Use the following rating criteria. Rating criteria- 5: Critics mentioned and strongly influenced - citation 4: Critics mentioned and moderately influenced – source, borrowing, repeating the same theme, self-citation, precedent example 3: Critics mentioned and somewhat influenced – association, source 2: Influence mentioned but not admitted – source text A and influenced text B but different lines critic mentioned – e.g. Kubla Khan’s text but in different lines and Paradise Lost 1: Influence may not exist – Influence not mentioned, but the same or similar taste author’s texts – e.g. Coleridge and Wordsworth 0: No influence – not mentioned.",""],
]
# instruct prompt 1 influence
#instruct_prompt = "You are a rater who evaluates the influence relationships of literary texts. You will be provided with two English literary texts. TEXTB is thought to have influenced TEXTA. Your task is to assign a score for the degree of influence within the range 0-5.0 in increments of 0.1. 5.0 is considered to be the most influential."
# instruct prompt 2 word embeddings
#instruct_prompt = "You are a rater who evaluates the influence relationships or document similarity of literary texts. You will be provided with two English literary texts. TEXTB is supposed to have influenced TEXTA. Your task is to first create word embeddings of the two texts, then to compare these two word embeddings, and finally to assign a score to the result of the comparison, the degree of influence, within the range 0 to 5.0 in increments of 0.1. 5.0 is considered the most influential."
# instruct_prompt_dataset の各要素は 2 要素のリスト ["system prompt", "developer prompt"]
# - instruct_prompt_system    : system role に渡すプロンプト
# - instruct_prompt_developer : user メッセージの先頭に付与する追加指示
#   （ファインチューニング用 jsonl 生成スクリプト df_to_jsonl と変数名・付与位置を揃える）
instruct_prompt_system    = instruct_prompt_dataset[instruct_prompt_number][0]
instruct_prompt_developer = instruct_prompt_dataset[instruct_prompt_number][1]
# 後方互換のため旧名も残す
instruct_prompt = instruct_prompt_system

base_dir = os.path.dirname(os.path.abspath(__file__))
dir=base_dir+"/results/"
# 結果出力ディレクトリが無ければ作成（CLI実行時に未作成のことがあるため）
os.makedirs(dir, exist_ok=True)
dir2_hf="hast2/KublaPL"
dir3_hf="hast2/KublaPL"
file_test="dataset_test.csv"
file_eval="2.0.0/STSdataset_KublaPL_3.csv"
testinference=False #test if True

##########################
##########################
##########################




# モデルを指定
#model_name = "gpt-4o-mini-2024-07-18" # ファインチューニング可能なモデル、gpt-4o-mini
#model_name = "gpt-4.1-2025-04-14" # 利用するモデル、gpt-4.1
#API_KEY = userdata.get('OPENAI_key')
#Huff_KEY = userdata.get('HF_key')
#import wandb
#wandb_api_key = userdata.get('WANDB_key')
#!wandb login $wandb_api_key
API_KEY = os.environ["OPENAI_API_KEY"]
token_hf = os.environ["HUGGINGFACE_TOKEN"]

# 設定
client = OpenAI(api_key=API_KEY)
#model_id = "AZW6sVDi"
#model_id = "AZzePe9t"
#instruct_prompt = "You are a rater who evaluates the influence relationships of literary texts. You will be provided with two English literary texts. TEXTB is thought to have influenced TEXTA. Your task is to assign a score for the degree of influence within the range 0-5.0 in increments of 0.1. 5.0 is considered to be the most influential."
#instruct_prompt = "You are a rater who evaluates the influence relationships or document similarity of literary texts. You will be provided with two English literary texts. TEXTB is supposed to have influenced TEXTA. Your task is to first create word embeddings of the two texts, then to compare these two word embeddings, and finally to assign a score to the result of the comparison, the degree of influence, within the range 0 to 5.0 in increments of 0.1. 5.0 is considered the most influential."

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
outfile=dir+"outfile_"+timestamp+".txt"

answer=""
def get_answer(text=answer):

    score=0
    # Pattern 1: <Final Score> タグ後の数字（**5** などの太字・任意区切りに対応）
    match = re.search(r"<Final Score>.{0,30}?(\d+)", text)
    if match:
        return match.group(1)
    # Pattern 2: "Final Score:" 形式（複数スペース対応）
    match = re.search(r"[Ff]inal\s+[Ss]core\s*[:：]\s*(\d+)", text)
    if match:
        return match.group(1)
    # Pattern 3: 末尾3行から優先検索（評価基準テキスト末尾の"0"誤検出を防ぐ）
    last_lines = "\n".join(text.strip().split("\n")[-3:])
    match = re.search(r"(\d+)", last_lines)
    if match:
        return match.group(1)
    # Pattern 4: テキスト全体の最後の数字（最終手段）
    matches = re.findall(r"(\d+)", text)
    if matches:
        return matches[-1]
    return score

#############################################
###テスト
#############################################

testdataset = hf_hub_download(
    repo_id=dir2_hf,
    filename=file_test,
    repo_type="dataset",
    token=token_hf
)



if testinference:
  # テストデータの読み込み
  df_test = pd.read_csv(testdataset)

  # 質問のリスト作成
  questions = "TEXTA: "+df_test["textA"]+"\n TEXTB: "+df_test["textB"].tolist()

  # テストデータの質問に対する回答を取得
  correct_answers = df_test['value'].tolist()

  # テストデータの質問に対する回答を取得
  generated_answers = []

if testinference:
    if is_spyder:
        display(questions.tail())
    else:
        print(questions.tail())

# テストデータの質問に対する回答を取得
# df_to_jsonl（ファインチューニング用 jsonl 生成）と同じメッセージ構造に揃える。
#   - system  : instruct_prompt_system
#   - user    : instruct_prompt_developer + "\n\n" + question
#   - assistant: モデル出力
def answer_question(model_name, model_id, instruct_prompt_system, question,
                    instruct_prompt_developer=""):
  if finetune_switch:
    modelf=f"ft:{model_name}:personal::{model_id}"
  else:
    modelf=model_name

  # 念のための防御コード：万一 system プロンプトがリストで来た場合は
  # 先頭要素（システムプロンプト本体）を文字列として取り出す。
  if isinstance(instruct_prompt_system, (list, tuple)):
    instruct_prompt_system = instruct_prompt_system[0] if len(instruct_prompt_system) > 0 else ""

  # df_to_jsonl と同じ仕様：developer プロンプトは user メッセージの「先頭」に付与
  user_content = f"{question}"
  if instruct_prompt_developer:
    user_content = instruct_prompt_developer + "\n\n" + user_content

  response = client.chat.completions.create(
    model=modelf,
    messages=[
      {"role": "system", "content": instruct_prompt_system},
      {"role": "user",   "content": user_content}
    ],
    temperature=temperature  # ← ここに追加
  )
  if finetune_switch:
    print(f"使用モデル（Fine-tuning）: {modelf}")
  else:
    print(f"使用モデル: {modelf}")
  return response.choices[0].message.content

# テストの実行
if testinference:
  for question, correct_answer in zip(questions, correct_answers):
      answer = answer_question(model_name, model_id, instruct_prompt_system,
                               question, instruct_prompt_developer)
      print("指示：", instruct_prompt_system)
      print("開発者指示：", instruct_prompt_developer)
      print("質問：", question)
      print("回答：", answer)
      print("リファレンス：", correct_answer)
      answer=get_answer(answer)
      generated_answers.append(int(answer))
      #time.sleep(2)

#検証結果1 正答数
def get_accuracy(correct_answers,generated_answers):
  total=0
  correct=0
  for i in range(len(generated_answers)):
    if generated_answers[i] == correct_answers[i]:
      correct+=1
    total+=1
  print("Total: "+str(total))
  print("Correct: "+str(correct))
  print("Accuracy: "+str(correct/total))
  return total,correct,correct/total
#検証結果1 正答数
if testinference:
  total,correct,accuracy=get_accuracy(correct_answers,generated_answers)


#検証結果2 差の平均　評点は0-5
#def get_meandifference(correct_answers,generated_answers):
#  M=correct_answers
#  N=generated_answers
#  a=0
#  for i in range(len(M)):
#    a+=abs(M[i]-N[i])
#  a=a/len(M)
#  a=(a/5) # 評点は0-5なので最高5の差の平均となる。正規化
#  print(a)
#  return a
#検証結果2 差の平均　評点は0-5
#if testinference:
#  meandif=get_meandifference(correct_answers,generated_answers)

#検証結果3 相関分析
# リストをps.Seriesに変換
def get_correlation2(correct_answers, generated_answers):
  s1=pd.Series(correct_answers)
  s2=pd.Series(generated_answers)

  # pandasを使用してPearson's rを計算
  pearsonr=s1.corr(s2)   # numpy.float64 に格納される
  spearmanr=s1.corr(s2,method='spearman')
  print("pearsonr: ",pearsonr)
  print("spearmanr: ",spearmanr)
  return pearsonr,spearmanr

# 結果
#print(res)

import math
from scipy.stats import pearsonr,spearmanr
def calc_pearsonr(trues: list[int], preds: list[int]) -> float:
    score = pearsonr(
                list(map(float,trues)), list(map(float,preds))
    ).statistic
    return 0.0 if math.isnan(score) else float(score)

def calc_spearmanr(trues: list[int], preds: list[int]) -> float:
    score = spearmanr(
                list(map(float,trues)), list(map(float,preds))
    ).statistic
    return 0.0 if math.isnan(score) else float(score)

def get_correlation(correct_answers, generated_answers):
  trues=correct_answers
  preds=generated_answers
  pearsonr=calc_pearsonr(trues, preds)
  spearmanr=calc_spearmanr(trues, preds)
  print("pearsonr: ",pearsonr)
  print("spearmanr: ",spearmanr)
  return pearsonr,spearmanr
#検証結果3 相関分析
if testinference:
  pearsonr,spearmanr=get_correlation2(correct_answers, generated_answers)

#検証結果4 MSE,RMSE,MAE
from sklearn.metrics import mean_squared_error
from sklearn.metrics import mean_absolute_error
# evaluate MSE
def get_mse(correct_answers, generated_answers):
  mse=mean_squared_error(correct_answers, generated_answers)
  rmse=mean_squared_error(correct_answers, generated_answers, squared=False)
  mae=mean_absolute_error(correct_answers, generated_answers)
  print("MSE: ",mse)
  print("RMSE: ",rmse)
  print("MAE: ",mae)
  return mse,rmse,mae
#検証結果4 MSE,RMSE,MAE
if testinference:
  correct_answers=np.array(correct_answers, dtype='float16')
  generated_answers=np.array(generated_answers,dtype='float16')
  mse,rmse,mae=get_mse(correct_answers, generated_answers)

def is_num(s):
    try:
        float(s)
    except ValueError:
        return False
    else:
        return True

#############################################
###テスト終わり
#############################################

#KublaPL評価ファイルの読み込み
evaluation_file = hf_hub_download(
    repo_id=dir3_hf,
    filename=file_eval,
    repo_type="dataset",
    token=token_hf
)

df_kublaPL=pd.read_csv(evaluation_file)
#df_kublaPL.set_index(['textA', 'textB',"value"])
# 質問のリスト作成
questions = "TEXTA: "+df_kublaPL["textA"]+"\n TEXTB: "+df_kublaPL["textB"]

# 評価ファイルの質問に対する回答を取得（人間の判断）
correct_answers = df_kublaPL['value']

# 評価ファイルの質問に対する回答を取得
generated_answers = []

#loop前の変数設定
correct_answers_np=np.array(correct_answers, dtype='float64')
dfc=pd.DataFrame(correct_answers_np, columns=["value"])
dfsum=dfc

for loop in range(repeating):
  #KublaPL評価ファイルとの比較
  error=0
  count=0
  generated_answers=[]
  for question, correct_answer in zip(questions, correct_answers):
      answer = answer_question(model_name, model_id, instruct_prompt_system,
                               question, instruct_prompt_developer)
      print("指示：", instruct_prompt_system)
      print("開発者指示：", instruct_prompt_developer)
      print("質問：", question)
      print("回答：", answer)
      print("正答値：", correct_answer)
      answer0=answer
      answer=get_answer(answer)
      if is_num(answer)==False:
        answer="0"
        error+=1
      generated_answers.append(answer)
      #time.sleep(2)
      count+=1
      print("loop: "+str(loop+1)+" count: "+str(count))
      model_label = f"ft:{model_name}:personal::{model_id}" if finetune_switch else model_name
      out=f"==================\nLOOP: {loop+1} COUNT: {count} \n==================\n"
      out=out+f"使用モデル: {model_label}\n"
      out=out+f"質問： {question}\n"
      out=out+f"回答： {answer0}\n"
      out=out+f"正答値： {correct_answer}"
#      !echo "$out" >> $outfile
      with open(outfile, "a", encoding="utf-8") as f:
          f.write(out + "\n")
      #print("generated_answers: ",len(generated_answers))
#      if count == 3:
#          break # テスト用ループ抜け出し
  print("error: ",error)

  generated_answers_np=np.array(generated_answers,dtype='float64')

  #検証結果1 正答数
  total,correct,accuracy=get_accuracy(correct_answers_np,generated_answers_np)
  #検証結果2 差の平均　評点は0-5
  #meandif=get_meandifference(correct_answers,generated_answers)
  #検証結果3 相関分析
  pearsonr,spearmanr=get_correlation2(correct_answers_np, generated_answers_np)
  #検証結果4 MSE,RMSE,MAE
  #mse,rmse,mae=get_mse(correct_answers_np, generated_answers_np)

#  tail=[total,correct,accuracy,pearsonr,spearmanr]
#  generated_answers_np2=np.concatenate([generated_answers_np,np.array(tail)])
  dfg=pd.DataFrame(generated_answers_np,columns=[str(loop+1)])
  dfsum=pd.concat([dfsum,dfg],axis=1)

if finetune_switch:
  model_id_filename=model_id
else:
  model_id_filename=model_name

row_names=list(range(1, len(correct_answers)+1))
#row_names.extend(["total","correct","accuracy","pearsonr","spearmanr"])
dfsum.index = row_names

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
dfsum.to_csv(dir+"correct_generated_answers_"+model_id_filename+"_instruct_"+str(instruct_prompt_number)+"_ll_"+str(batch_lines)+timestamp+".csv")


