"""Predict a class label for text using saved model assets."""
import argparse,json,tensorflow as tf
def main():
 p=argparse.ArgumentParser(); p.add_argument("--text",required=True); p.add_argument("--model",default="models/fake_news_bilstm.keras"); a=p.parse_args()
 from tensorflow.keras.preprocessing.text import tokenizer_from_json
 tok=tokenizer_from_json(open("models/tokenizer.json",encoding="utf-8").read()); labels=json.load(open("models/labels.json",encoding="utf-8"))
 seq=tf.keras.preprocessing.sequence.pad_sequences(tok.texts_to_sequences([a.text]),maxlen=300,padding="post",truncating="post")
 probs=tf.keras.models.load_model(a.model).predict(seq,verbose=0)[0]; print({"label":labels[int(probs.argmax())],"confidence":float(probs.max())})
 print("Model output is not a factual verification.")
if __name__=="__main__": main()
