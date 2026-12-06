"""
Train/evaluate the TF-IDF + Logistic Regression baseline and a small Hugging Face encoder.
Run: python train_models.py
The encoder stage downloads a pretrained model and may require internet/GPU.
"""
import pandas as pd, json, os
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, classification_report, confusion_matrix
from sklearn.preprocessing import LabelEncoder
from joblib import dump
df=pd.read_csv("data/intent_dataset.csv")
tr=df[df.split=="train"]; va=df[df.split=="validation"]; te=df[df.split=="test"]
base=Pipeline([("tfidf",TfidfVectorizer(analyzer="char_wb",ngram_range=(2,5))),("lr",LogisticRegression(max_iter=1500))])
base.fit(tr.text,tr.intent)
pred=base.predict(te.text)
print("BASELINE macro-F1:",f1_score(te.intent,pred,average="macro"))
print(classification_report(te.intent,pred,zero_division=0))
print(confusion_matrix(te.intent,pred,labels=sorted(df.intent.unique())))
os.makedirs("models/baseline",exist_ok=True); dump(base,"models/baseline/tfidf_logreg.joblib")
# Optional HF encoder fine-tuning, same labels and family-safe splits.
try:
 from datasets import Dataset
 from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer
 import numpy as np
 model_id="distilbert/distilbert-base-uncased"
 labels=sorted(df.intent.unique()); label2id={x:i for i,x in enumerate(labels)}
 tok=AutoTokenizer.from_pretrained(model_id)
 def convert(part):
  d=part[["text","intent"]].copy(); d["label"]=d.intent.map(label2id)
  ds=Dataset.from_pandas(d[["text","label"]],preserve_index=False)
  return ds.map(lambda b:tok(b["text"],truncation=True,padding="max_length",max_length=96),batched=True)
 ds_tr,ds_va,ds_te=map(convert,[tr,va,te])
 model=AutoModelForSequenceClassification.from_pretrained(model_id,num_labels=len(labels),id2label={i:x for x,i in label2id.items()},label2id=label2id)
 args=TrainingArguments(output_dir="models/encoder",learning_rate=2e-5,per_device_train_batch_size=8,per_device_eval_batch_size=8,num_train_epochs=3,weight_decay=0.01,logging_steps=5,save_strategy="epoch",report_to="none")
 trainer=Trainer(model=model,args=args,train_dataset=ds_tr,eval_dataset=ds_va,tokenizer=tok)
 trainer.train()
 out=trainer.predict(ds_te); p=np.argmax(out.predictions,axis=1); y=np.array(ds_te["label"])
 print("ENCODER macro-F1:",f1_score(y,p,average="macro"))
 trainer.save_model("models/encoder/final"); tok.save_pretrained("models/encoder/final")
 json.dump(label2id,open("models/encoder/label_map.json","w"),indent=2)
except Exception as e:
 print("Encoder training not completed:",repr(e))
 print("Install requirements and rerun in an internet-enabled environment.")
