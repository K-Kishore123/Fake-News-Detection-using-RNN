"""Train a tokenized BiLSTM news-text classifier."""
import argparse
from pathlib import Path
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

def main():
 p=argparse.ArgumentParser(); p.add_argument("--csv",default="data/news.csv"); p.add_argument("--epochs",type=int,default=5); p.add_argument("--max-words",type=int,default=20000); a=p.parse_args()
 df=pd.read_csv(a.csv).dropna(subset=["text","label"]); df["text"]=df.text.astype(str)
 if df.label.nunique()<2: raise SystemExit("CSV must contain at least two label classes.")
 Xtr,Xte,ytr,yte=train_test_split(df.text,df.label,test_size=.2,random_state=42,stratify=df.label)
 enc=LabelEncoder(); ytr=enc.fit_transform(ytr); yte=enc.transform(yte)
 tok=tf.keras.preprocessing.text.Tokenizer(num_words=a.max_words,oov_token="<OOV>"); tok.fit_on_texts(Xtr)
 tr=tf.keras.preprocessing.sequence.pad_sequences(tok.texts_to_sequences(Xtr),maxlen=300,padding="post",truncating="post")
 te=tf.keras.preprocessing.sequence.pad_sequences(tok.texts_to_sequences(Xte),maxlen=300,padding="post",truncating="post")
 model=tf.keras.Sequential([tf.keras.layers.Embedding(a.max_words,128),tf.keras.layers.Bidirectional(tf.keras.layers.LSTM(64,dropout=.2)),tf.keras.layers.Dense(64,activation="relu"),tf.keras.layers.Dropout(.3),tf.keras.layers.Dense(len(enc.classes_),activation="softmax")])
 model.compile(optimizer="adam",loss="sparse_categorical_crossentropy",metrics=["accuracy"])
 model.fit(tr,ytr,validation_split=.15,epochs=a.epochs,batch_size=32,callbacks=[tf.keras.callbacks.EarlyStopping(patience=2,restore_best_weights=True)])
 print("Held-out test:",model.evaluate(te,yte,verbose=0))
 out=Path("models"); out.mkdir(exist_ok=True); model.save(out/"fake_news_bilstm.keras")
 import json
 (out/"tokenizer.json").write_text(tok.to_json()); (out/"labels.json").write_text(json.dumps(enc.classes_.tolist()))
if __name__=="__main__": main()
