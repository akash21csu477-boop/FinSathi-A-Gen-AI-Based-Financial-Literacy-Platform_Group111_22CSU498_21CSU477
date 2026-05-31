#!/usr/bin/env python
# coding: utf-8

# In[1]:


get_ipython().system('pip install transformers datasets evaluate bert-score rouge-score pandas matplotlib seaborn torch sentencepiece accelerate')


# In[5]:


# FINANCIAL ARTICLE SUMMARIZATION MODEL COMPARISON

# STEP 1: INSTALL REQUIRED LIBRARIES
# !pip install pandas transformers torch evaluate rouge-score bert-score matplotlib sentencepiece accelerate

# STEP 2: IMPORT LIBRARIES


import pandas as pd
import torch
import evaluate
import matplotlib.pyplot as plt

from transformers import pipeline


# STEP 3: LOAD YOUR CSV DATASET


file_path = r"C:\Users\Geeta\Downloads\archive\Financial.csv"

df = pd.read_csv(file_path)

print("================================================")
print("DATASET LOADED SUCCESSFULLY")
print("================================================\n")

print(df.head())


# STEP 4: CHECK DATASET COLUMNS


print("\n================================================")
print("DATASET COLUMNS")
print("================================================\n")

print(df.columns)


# STEP 5: PREPARE INPUTS AND TARGETS


"""
Dataset Structure:
title   -> Input text
content -> Target summary
"""

articles = df["Title"].astype(str).tolist()

references = df["Content"].astype(str).tolist()

print("\nTotal Articles:", len(articles))
print("Total Summaries:", len(references))


# STEP 6: USE SMALL SAMPLE FOR TESTING


SAMPLE_SIZE = 20

articles = articles[:SAMPLE_SIZE]
references = references[:SAMPLE_SIZE]

print(f"\nUsing {SAMPLE_SIZE} samples for benchmarking")


# STEP 7: DEFINE OPEN SOURCE MODELS


models = {
    "BART": "facebook/bart-large-cnn",
    "T5": "t5-small",
    "PEGASUS": "google/pegasus-xsum"
}


# STEP 8: LOAD EVALUATION METRICS


print("\nLoading Evaluation Metrics...")

rouge = evaluate.load("rouge")
bertscore = evaluate.load("bertscore")


# STEP 9: SUMMARIZATION FUNCTION


def generate_summaries(model_name, articles):

    print(f"\nLoading Model: {model_name}")

    summarizer = pipeline(
        "summarization",
        model=model_name,
        tokenizer=model_name,
        device=0 if torch.cuda.is_available() else -1
    )

    generated_summaries = []

    for i, article in enumerate(articles):

        print(f"Processing Article {i+1}/{len(articles)}")

        try:

            summary = summarizer(
                article,
                max_length=50,
                min_length=10,
                do_sample=False
            )

            generated_summaries.append(summary[0]["summary_text"])

        except Exception as e:

            print("Error:", e)

            generated_summaries.append("")

    return generated_summaries


# STEP 10: RUN BENCHMARK


results = []

all_predictions = {}

for model_label, model_path in models.items():

    print("\n================================================")
    print(f"RUNNING MODEL: {model_label}")
    print("================================================")

    
    # Generate Summaries
    

    predictions = generate_summaries(model_path, articles)

    all_predictions[model_label] = predictions

    
    # ROUGE Evaluation
    

    rouge_scores = rouge.compute(
        predictions=predictions,
        references=references
    )

  
    # BERTScore Evaluation
    

    bert_scores = bertscore.compute(
        predictions=predictions,
        references=references,
        lang="en"
    )

    avg_bert_f1 = sum(bert_scores["f1"]) / len(bert_scores["f1"])

  
    # Save Results
   

    results.append({
        "Model": model_label,
        "ROUGE-1": rouge_scores["rouge1"],
        "ROUGE-2": rouge_scores["rouge2"],
        "ROUGE-L": rouge_scores["rougeL"],
        "BERTScore-F1": avg_bert_f1
    })


# STEP 11: CREATE RESULTS TABLE


results_df = pd.DataFrame(results)

print("\n================================================")
print("FINAL MODEL COMPARISON RESULTS")
print("================================================\n")

print(results_df)


# STEP 12: SAVE RESULTS


results_df.to_csv("financial_model_comparison_results.csv", index=False)

print("\nResults saved as:")
print("financial_model_comparison_results.csv")

# STEP 13: VISUALIZE RESULTS


results_df.set_index("Model")[[
    "ROUGE-1",
    "ROUGE-2",
    "ROUGE-L",
    "BERTScore-F1"
]].plot(
    kind="bar",
    figsize=(12, 6)
)

plt.title("Financial Article Summarization Model Comparison")

plt.ylabel("Scores")

plt.xticks(rotation=0)

plt.grid(True)

plt.show()

# STEP 14: SHOW SAMPLE OUTPUTS

sample_index = 0

print("\n================================================")
print("INPUT TITLE")
print("================================================\n")

print(articles[sample_index])

print("\n================================================")
print("REFERENCE SUMMARY")
print("================================================\n")

print(references[sample_index])

# Model Outputs

for model_name in models.keys():

    print("\n================================================")
    print(f"{model_name} GENERATED SUMMARY")
    print("================================================\n")

    print(all_predictions[model_name][sample_index])

# STEP 15: BEST MODEL

best_model = results_df.sort_values(
    by="ROUGE-L",
    ascending=False
).iloc[0]

print("\n================================================")
print("BEST MODEL BASED ON ROUGE-L")
print("================================================\n")

print(best_model)
#END


# In[3]:


get_ipython().system('pip install --upgrade pillow')


# In[4]:


import PIL
print(PIL.__version__)


# In[1]:


import PIL
print(PIL.__version__)


# In[ ]:




