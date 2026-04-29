# -*- coding: utf-8 -*-
"""
Created on Sun Dec  8 23:03:14 2024
Updated: gpt-4.1-2025-04-14 でのファインチューニング、
         Hugging Face hast2/influenceFTv1 から train.csv / valid.csv / test.csv を
         HUGGINGFACE_TOKEN で認証してダウンロード

@author: hast
"""
# ライブラリインポート
!pip install tiktoken
!pip install datasets
!pip install huggingface_hub
import pandas as pd
from openai import OpenAI
import openai
import json
import tiktoken
import time
import os
from huggingface_hub import hf_hub_download

#
# ファインチューニング実行時は実行スイッチを True にする
#
# 実行スイッチ
Finetuning = False
#Finetuning = True

# 出力ディレクトリ（jsonl 等の保存先）
base_dir = os.path.dirname(os.path.abspath(__file__))
dir = base_dir + "/results/"
os.makedirs(dir, exist_ok=True)

# Hugging Face のデータセット情報
HF_DATASET_REPO = "hast2/influenceFTv1"
HF_TRAIN_FILE = "train.csv"
HF_VALID_FILE = "valid.csv"
HF_TEST_FILE  = "test.csv"

# instruct prompt number
instruct_prompt_number = 10
# instruct_prompt_dataset[i] = [system_prompt, developer_prompt]
instruct_prompt_dataset = [
    ["", ""],
    ["You are a rater who evaluates the influence relationships of literary texts. You will be provided with two English literary texts. TEXTB is thought to have influenced TEXTA. Your task is to assign a score for the degree of influence within the range 0-5 in increments of 1. 5 is considered to be the most influential.", ""],
    ["You are a rater who evaluates the influence relationships or document similarity of literary texts. You will be provided with two English literary texts. TEXTB is supposed to have influenced TEXTA. Your task is to first create word embeddings of the two texts, then to compare these two word embeddings, and finally to assign a score to the result of the comparison, the degree of influence, within the range 0 to 5 in increments of 1. 5 is considered the most influential.", ""],
    ["You are a rater who evaluates the influence relationships or document similarity of literary texts. You will be provided with two English literary texts. TEXTB is supposed to have influenced TEXTA. Your task is to first create word embeddings of the two texts, then to compare these two word embeddings, and finally to assign a score to the result of the comparison, the degree of influence, within the range 0 to 5.0 in increments of 0.1. 5.0 is considered the most influential. You should show only final score and do not show any other text.", ""],
    ["You are a rater who evaluates the influence relationships of literary texts. You will be provided with two English literary texts. TEXTB is thought to have influenced TEXTA. Your task is to assign a score for the degree of influence within the range of 0 to 5 in increments of 1. 5 is considered to be the most influential. You should only show the final score and not any other text. Use the following rating criteria. Rating criteria- 5: Critics mentioned and strongly influenced - citation 4: Critics mentioned and moderately influenced – source, borrowing, repeating the same theme, self-citation, precedent example 3: Critics mentioned and somewhat influenced – association, source 2: Influence mentioned but not admitted – source text A and influenced text B but different lines critic mentioned – e.g. Kubla Khan’s text but in different lines and Paradise Lost 1: Influence may not exist – Influence not mentioned, but the same or similar taste author’s texts – e.g. Coleridge and Wordsworth 0: No influence – not mentioned.", ""],
    ["You are a rater who evaluates literary texts' influence relationships or document similarity. You will be provided with two English literary texts. TEXTB is supposed to have influenced TEXTA. Your task is first to create word embeddings of the two texts, then to compare these two-word embeddings, and finally to assign a score to the result of the comparison, the degree of influence, within the range 0 to 5 in increments of 1. 5 is considered the most influential. You should only show the final score and not any other text. Use the following rating criteria. Rating criteria- 5: Critics mentioned and strongly influenced - citation 4: Critics mentioned and moderately influenced – source, borrowing, repeating the same theme, self-citation, precedent example 3: Critics mentioned and somewhat influenced – association, source 2: Influence mentioned but not admitted – source text A and influenced text B but different lines critic mentioned – e.g. Kubla Khan’s text but in different lines and Paradise Lost 1: Influence may not exist – Influence not mentioned, but the same or similar taste author’s texts – e.g. Coleridge and Wordsworth 0: No influence – not mentioned.", ""],
    ["You are a rater who evaluates the influence relationships of literary texts. You will be provided with two English literary texts. TEXTB is thought to have influenced TEXTA. Your task is to assign a score for the degree of influence within the range of 0 to 5 in increments of 1. 5 is considered to be the most influential. You should show how you think step by step and show the final score with the tag <Final Score>. Use the following rating criteria. Rating criteria- 5: Critics mentioned and strongly influenced - citation 4: Critics mentioned and moderately influenced – source, borrowing, repeating the same theme, self-citation, precedent example 3: Critics mentioned and somewhat influenced – association, source 2: Influence mentioned but not admitted – source text A and influenced text B but different lines critic mentioned – e.g. Kubla Khan’s text but in different lines and Paradise Lost 1: Influence may not exist – Influence not mentioned, but the same or similar taste author’s texts – e.g. Coleridge and Wordsworth 0: No influence – not mentioned.", ""],
    ["You are a rater who evaluates literary texts' influence relationships or document similarity. You will be provided with two English literary texts. TEXTB is supposed to have influenced TEXTA. Your task is first to create word embeddings of the two texts, then to compare these two-word embeddings, and finally to assign a score to the result of the comparison, the degree of influence, within the range 0 to 5 in increments of 1. 5 is considered the most influential. You should show how you think step by step and show the final score with the tag <Final Score>. Use the following rating criteria. Rating criteria- 5: Critics mentioned and strongly influenced - citation 4: Critics mentioned and moderately influenced – source, borrowing, repeating the same theme, self-citation, precedent example 3: Critics mentioned and somewhat influenced – association, source 2: Influence mentioned but not admitted – source text A and influenced text B but different lines critic mentioned – e.g. Kubla Khan’s text but in different lines and Paradise Lost 1: Influence may not exist – Influence not mentioned, but the same or similar taste author’s texts – e.g. Coleridge and Wordsworth 0: No influence – not mentioned.", ""],
    ["You are a rater who evaluates the influence relationships of literary texts. You will be provided with two English literary texts. TEXTB is thought to have influenced TEXTA. Your task is to assign a score for the degree of influence within the range of 0 to 5. 5 is considered to be the most influential. You should show how you think step by step and show the final score with the tag <Final Score>. Use the following rating criteria. Rating criteria- 5: Critics mentioned and strongly influenced - citation 4: Critics mentioned and moderately influenced – source, borrowing, repeating the same theme, self-citation, precedent example 3: Critics mentioned and somewhat influenced – association, source 2: Influence mentioned but not admitted – source text A and influenced text B but different lines critic mentioned – e.g. Kubla Khan’s text but in different lines and Paradise Lost 1: Influence may not exist – Influence not mentioned, but the same or similar taste author’s texts – e.g. Coleridge and Wordsworth 0: No influence – not mentioned.", ""],
    ["You are a rater who evaluates literary texts' influence relationships or document similarity. You will be provided with two English literary texts. TEXTB is supposed to have influenced TEXTA. Your task is first to create word embeddings of the two texts, then to compare these two-word embeddings, and finally to assign a score to the result of the comparison, the degree of influence, within the range 0 to 5. 5 is considered the most influential. You should show how you think step by step and show the final score with the tag <Final Score>. Use the following rating criteria. Rating criteria- 5: Critics mentioned and strongly influenced - citation 4: Critics mentioned and moderately influenced – source, borrowing, repeating the same theme, self-citation, precedent example 3: Critics mentioned and somewhat influenced – association, source 2: Influence mentioned but not admitted – source text A and influenced text B but different lines critic mentioned – e.g. Kubla Khan’s text but in different lines and Paradise Lost 1: Influence may not exist – Influence not mentioned, but the same or similar taste author’s texts – e.g. Coleridge and Wordsworth 0: No influence – not mentioned.", ""],
    ["You are a rater who evaluates the influence relationships of literary texts. You will be provided with two English literary texts. TEXTA may have influenced TEXTB. Your task is to analyze in detail the influence of TEXTA on TEXTB. You need to show whether TEXTA influences TEXTB or not, and show whether there is an academic reference to the influence between the two texts or not. Lastly, you should explain your thought process step by step and show the final score with the tag <Final Score>.","First, judge if TEXTA influences TEXTB. If you judge that TEXTA influences TEXTB, explain how TEXTA might influence TEXTB. Cite the relevant phrases or lines of source text from TEXTA and of target text from TEXTB. Explain how those texts are influenced based on the quotations. Also, if you judge that there is any academic reference to the influence between the two texts, say there is a reference by critics. If you do not think TEXTA influences TEXTB, explain why. Your task is to assign a score for the degree of influence within the range of 0 to 5 in increments of 1-the value must be an integer. 5 is considered to be the most influential. You should explain your thought process step by step and include the final score with the tag <Final Score>. e.g. <Final Score> 5. Use the following rating criteria. Rating criteria- 5: Critics mentioned and strongly influenced - citation 4: Critics mentioned and moderately influenced – source, borrowing, repeating the same theme, self-citation, precedent example 3: Critics mentioned and somewhat influenced – association, source 2: Influence mentioned but not admitted – source text A and influenced text B but different lines critic mentioned – e.g. Kubla Khan’s text but in different lines and Paradise Lost 1: Influence may not exist – Influence not mentioned, but the same or similar taste author’s texts – e.g. Coleridge and Wordsworth 0: No influence – not mentioned.", ""],
]
instruct_prompt_pair = instruct_prompt_dataset[instruct_prompt_number]
instruct_prompt_system    = instruct_prompt_pair[0]   # system 用
instruct_prompt_developer = instruct_prompt_pair[1]   # developer/user-prefix 用


# モデルを指定（gpt-4.1 系のファインチューニング可能モデル）
model_name = "gpt-4.1-2025-04-14"

API_KEY  = os.environ["OPENAI_API_KEY"]
token_hf = os.environ["HUGGINGFACE_TOKEN"]

# ファインチューニング
# インスタンスの生成
client = OpenAI(api_key=API_KEY)

# ============================================================
# Hugging Face データセット (hast2/influenceFTv1) からデータ読込
#   - HUGGINGFACE_TOKEN を使って認証してダウンロード
#   - train.csv / valid.csv / test.csv
# ============================================================
def load_hf_csv(filename, token):
    """
    huggingface_hub.hf_hub_download で HF からデータセット CSV を取得し、
    pandas DataFrame として返す。
    """
    local_path = hf_hub_download(
        repo_id=HF_DATASET_REPO,
        filename=filename,
        repo_type="dataset",
        token=token,
    )
    df_local = pd.read_csv(local_path)
    # textA / textB / value 列が存在することを前提に、型を整える
    #df_local = df_local.astype({'textA': str, 'textB': str, 'value': float})
    df_local = df_local.astype({'sentence1': str, 'sentence2': str, 'label': int})
    # 1. 列名を変更する
    df_local = df_local.rename(columns={
        'sentence1': 'textA',
        'sentence2': 'textB',
        'label': 'value'
        })

    # 2. その後、型を変換する（すでにある変数名に合わせて実行）
    df_local = df_local.astype({'textA': str, 'textB': str, 'value': int})
    return df_local


print("Loading dataset from Hugging Face: hast2/influenceFTv1 (with token) ...")
df_train = load_hf_csv(HF_TRAIN_FILE, token_hf)
df_val   = load_hf_csv(HF_VALID_FILE, token_hf)
df_test  = load_hf_csv(HF_TEST_FILE,  token_hf)

# 方法2（参考）: datasets ライブラリを使う場合（こちらも token を渡せます）
# from datasets import load_dataset
# ds = load_dataset(
#     "hast2/influenceFTv1",
#     data_files={
#         "train": "train.csv",
#         "validation": "valid.csv",
#         "test": "test.csv",
#     },
#     token=token_hf,
# )
# df_train = ds["train"].to_pandas().astype({'textA': str, 'textB': str, 'value': float})
# df_val   = ds["validation"].to_pandas().astype({'textA': str, 'textB': str, 'value': float})
# df_test  = ds["test"].to_pandas().astype({'textA': str, 'textB': str, 'value': float})

# データの確認
print("=== train head ===")
print(df_train.head())
print("=== valid head ===")
print(df_val.head())
print("=== test head ===")
print(df_test.head())

# 分割済みデータの件数
print("学習データの件数:", len(df_train))
print("検証データの件数:", len(df_val))
print("テストデータの件数:", len(df_test))

# ローカルにも保存（再現性のため）
df_train.to_csv(dir + "dataset_train.csv", index=False)
df_val.to_csv(dir + "dataset_validation.csv", index=False)
df_test.to_csv(dir + "dataset_test.csv", index=False)


# データを jsonl に変換する関数
def df_to_jsonl(df, file_name):
    with open(f'{file_name}.jsonl', 'w', encoding='utf-8') as jsonl_file:
        for index, row in df.iterrows():
            user_content = "TEXTA: " + row["textA"] + "\n TEXTB: " + row["textB"]
            if instruct_prompt_developer:
                # developer 側プロンプトがあれば user メッセージの先頭に付与
                user_content = instruct_prompt_developer + "\n\n" + user_content

            jsonl_entry = {  # jsonl ファイルに書き込むデータ
                "messages": [
                    {"role": "system",    "content": instruct_prompt_system},  # システム設定
                    {"role": "user",      "content": user_content},            # ユーザーの質問
                    {"role": "assistant", "content": str(row["value"])}        # LLM の回答
                ]
            }
            jsonl_file.write(json.dumps(jsonl_entry, ensure_ascii=False) + '\n')


# 学習・検証データを変換
df_to_jsonl(df_train, dir + "train_dataset")       # 学習データ
df_to_jsonl(df_val,   dir + "validation_dataset")  # 検証データ
df_to_jsonl(df_test,  dir + "test_dataset")        # テストデータ（任意）

# 確認
!head -n 1 "{dir}train_dataset.jsonl"

# データアップロード
train_file = client.files.create(
    file=open(dir + "train_dataset.jsonl", "rb"),
    purpose="fine-tune"
)

validation_file = client.files.create(
    file=open(dir + "validation_dataset.jsonl", "rb"),
    purpose="fine-tune"
)

train_file_id = train_file.id
validation_file_id = validation_file.id

# ファインチューニングの実行
if Finetuning == True:
    job = client.fine_tuning.jobs.create(
        training_file=train_file_id,
        validation_file=validation_file_id,
        model=model_name  # gpt-4.1-2025-04-14
    )

    job_id = job.id  # ファインチューニングのジョブ ID

    # ステータスの確認
    event = client.fine_tuning.jobs.list_events(fine_tuning_job_id=job_id, limit=100)
    status = client.fine_tuning.jobs.retrieve(job_id)

    num = 0
    for i in reversed(range(len(event.data))):
        message = event.data[i].message
        message_partition = message.partition(":")[0]
        print(f"Event {num}: ", message_partition)
        num += 1
    print(f"Current Status: ", status.status)

# イベントをキャンセルする
# client.fine_tuning.jobs.cancel(job_id)

#
## Delete a fine-tuned model (must be an owner of the org the model was created in)
# client.models.delete("ft:gpt-4.1-2025-04-14:acemeco:suffix:abc123")
