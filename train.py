import argparse, json
from pathlib import Path
import numpy as np, pandas as pd, torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, average_precision_score
from jobtrap.text import build_vocab, encode
from jobtrap.model import BiLSTMClassifier
class JobData(Dataset):
    def __init__(self, texts, labels, vocab, max_len):
        self.x=[torch.tensor(encode(t,vocab,max_len)) for t in texts]
        self.y=torch.tensor(labels,dtype=torch.float32)
    def __len__(self): return len(self.y)
    def __getitem__(self,i): return self.x[i],self.y[i]
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--csv",default="data/fake_job_postings.csv")
    ap.add_argument("--target",default="fraudulent")
    ap.add_argument("--text-columns",default="title,company_profile,description,requirements,benefits")
    ap.add_argument("--epochs",type=int,default=3)
    ap.add_argument("--batch-size",type=int,default=16)
    ap.add_argument("--max-len",type=int,default=180)
    a=ap.parse_args()
    df=pd.read_csv(a.csv)
    cols=[c.strip() for c in a.text_columns.split(",") if c.strip() in df.columns]
    if a.target not in df or not cols: raise ValueError(f"Check target/text columns. CSV columns: {list(df.columns)}")
    df[a.target]=pd.to_numeric(df[a.target],errors="coerce"); df=df.dropna(subset=[a.target])
    y=df[a.target].astype(int).values
    if not set(np.unique(y)).issubset({0,1}): raise ValueError("Target must be 0 or 1.")
    texts=df[cols].fillna("").astype(str).agg(" ".join,axis=1).tolist()
    xt,xv,yt,yv=train_test_split(texts,y,test_size=.2,random_state=42,stratify=y)
    vocab=build_vocab(xt); tr=DataLoader(JobData(xt,yt,vocab,a.max_len),batch_size=a.batch_size,shuffle=True)
    va=DataLoader(JobData(xv,yv,vocab,a.max_len),batch_size=a.batch_size)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model=BiLSTMClassifier(len(vocab)).to(device)
    counts=np.bincount(yt,minlength=2)
    loss_fn=nn.BCEWithLogitsLoss(pos_weight=torch.tensor([counts[0]/max(counts[1],1)],device=device,dtype=torch.float32))
    opt=torch.optim.AdamW(model.parameters(),lr=1e-3)
    for ep in range(a.epochs):
        model.train(); losses=[]
        for x,yb in tr:
            x,yb=x.to(device),yb.to(device); opt.zero_grad()
            loss=loss_fn(model(x),yb); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),1); opt.step(); losses.append(loss.item())
        print(f"Epoch {ep+1}/{a.epochs}: loss={np.mean(losses):.4f}")
    model.eval(); probs=[]
    with torch.no_grad():
        for x,_ in va: probs.extend(torch.sigmoid(model(x.to(device))).cpu().numpy())
    pred=(np.array(probs)>=.5).astype(int); out=Path("artifacts"); out.mkdir(exist_ok=True)
    print(classification_report(yv,pred,digits=4,zero_division=0)); print(confusion_matrix(yv,pred))
    metrics={"classification_report":classification_report(yv,pred,output_dict=True,zero_division=0),
             "confusion_matrix":confusion_matrix(yv,pred).tolist(),
             "roc_auc":float(roc_auc_score(yv,probs)) if len(set(yv))==2 else None,
             "pr_auc":float(average_precision_score(yv,probs)) if len(set(yv))==2 else None}
    torch.save(model.cpu().state_dict(),out/"bilstm_jobtrap.pt")
    (out/"vocabulary.json").write_text(json.dumps(vocab))
    (out/"model_config.json").write_text(json.dumps({"embedding_dim":128,"hidden_dim":96,"dropout":.35,"max_len":a.max_len}))
    (out/"evaluation_metrics.json").write_text(json.dumps(metrics,indent=2))
    print("Saved model and metrics in artifacts/")
if __name__=="__main__": main()
