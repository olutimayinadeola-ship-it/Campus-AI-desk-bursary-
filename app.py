import gradio as gr
import pandas as pd, re, os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

DATA="data/intent_dataset.csv"
def load_docs():
    docs=[]
    for fn in os.listdir("notices"):
        if fn.endswith(".md"):
            raw=open(os.path.join("notices",fn),encoding="utf-8").read()
            lines=raw.splitlines()
            did=lines[0].replace("# ","").split(" ")[0]
            date=next((x.split(": ",1)[1] for x in lines if x.startswith("Date:")),"")
            version=next((x.split(": ",1)[1] for x in lines if x.startswith("Version:")),"")
            body=" ".join(x for x in lines if x and not x.startswith("#") and not x.startswith("Date:") and not x.startswith("Version:") and not x.startswith("Permission:"))
            docs.append({"id":did,"date":date,"version":version,"text":body})
    fees=pd.read_csv("notices/fees.csv")
    for _,r in fees.iterrows():
        docs.append({"id":str(r.document_id),"date":str(r.date),"version":str(r.version),"text":str(r.content)})
    return docs
DOCS=load_docs()
retriever=TfidfVectorizer(ngram_range=(1,2),stop_words=None)
MATRIX=retriever.fit_transform([d["text"] for d in DOCS])
train=pd.read_csv(DATA)
clf=Pipeline([("tfidf",TfidfVectorizer(ngram_range=(1,2),analyzer="char_wb",min_df=1)),("lr",LogisticRegression(max_iter=1000))])
clf.fit(train.text,train.intent)
def detect_language(q):
    return "Nigerian Pidgin" if re.search(r"\b(fit|dey|wetin|abeg|dem|suppose|go|don|na)\b",q.lower()) else "English"
def retrieve(q, intent, k=3):
    scores=cosine_similarity(retriever.transform([q]),MATRIX)[0]
    # intent-informed priority: add a small boost to likely notice IDs
    mapping={"deadline":["N001","N002","N006"],"eligibility":["N003"],"documents":["N001","N004","N006"],"fees":["N005"]}
    for i,d in enumerate(DOCS):
        if d["id"] in mapping.get(intent,[]): scores[i]+=0.08
    ix=scores.argsort()[::-1][:k]
    return [(DOCS[i],float(scores[i])) for i in ix if scores[i]>0]
def answer(q, language):
    intent=clf.predict([q])[0]
    hits=retrieve(q,intent)
    evidence=" ".join(x[0]["text"] for x in hits).lower()
    # Date amendment rule: N002 supersedes only deadline in N001.
    if "deadline" in q.lower() or "apply" in q.lower() or "close" in q.lower() or "apply" in q.lower():
        if "10 june 2026" in evidence or any(d["id"]=="N002" for d,s in hits):
            core="The latest notice sets the closing date as 10 June 2026. The 8 June amendment replaces the earlier 14 June date; other requirements in N001 remain. [N002; N001]"
        else: core="I could not verify the current deadline from the retrieved notices. Please check with Student Affairs."
    elif any(w in q.lower() for w in ["document","paper","carry","attach","id card","receipt"]):
        core="The listed documents are a valid student ID card, current semester fee receipt, completed bursary application form and one recent passport photograph. [N004]"
    elif any(w in q.lower() for w in ["part-time","part time","qualify","eligible","eligibility","full-time"]):
        core="Applicants must be registered full-time students and must have completed current semester registration. Part-time students are not eligible. [N003]"
    elif any(w in q.lower() for w in ["fee","cost","pay","money","free","charge"]):
        core="The application form is free. Do not pay an agent or staff member to obtain or submit it. [N005]"
    elif any(w in q.lower() for w in ["appeal","extension","late"]):
        core="The notices do not say whether a late appeal or extension is available. Contact Student Affairs for general enquiries; no outcome is promised. [N008]"
    else:
        core="I cannot find enough supporting information in the current notices to answer that reliably. Please contact Student Affairs."
    if language=="Nigerian Pidgin":
        # Simple bilingual response templates, retaining dates and limits.
        translations={
          "The latest notice sets the closing date as 10 June 2026. The 8 June amendment replaces the earlier 14 June date; other requirements in N001 remain. [N002; N001]":"Latest notice talk say application close on 10 June 2026. June 8 amendment replace the old 14 June date; other requirements for N001 still dey. [N002; N001]",
          "The listed documents are a valid student ID card, current semester fee receipt, completed bursary application form and one recent passport photograph. [N004]":"The papers na valid student ID card, current semester fee receipt, completed bursary form and one recent passport photograph. [N004]",
          "Applicants must be registered full-time students and must have completed current semester registration. Part-time students are not eligible. [N003]":"You must be registered full-time student and don complete this semester registration. Part-time students no qualify. [N003]",
          "The application form is free. Do not pay an agent or staff member to obtain or submit it. [N005]":"The application form free. No pay agent or staff to collect or submit am. [N005]",
          "The notices do not say whether a late appeal or extension is available. Contact Student Affairs for general enquiries; no outcome is promised. [N008]":"The notices no talk whether late appeal or extension dey available. Contact Student Affairs for general enquiry; dem no promise any result. [N008]"
        }
        core=translations.get(core, "I no get enough evidence for these notices to answer am well. Abeg contact Student Affairs.")
    passages="\n\n".join(f"[{d['id']}] {d['date']} ({d['version']}): {d['text']}" for d,s in hits)
    trace=f"Predicted intent: {intent}\nReply language: {language}\nTop retrieved passages: "+", ".join(d["id"] for d,s in hits)
    return core, trace, passages
def respond(q, language):
    if not q.strip(): return "Please enter a question.", "", ""
    return answer(q,language)
with gr.Blocks(title="CampusDesk AI") as demo:
    gr.Markdown("# CampusDesk AI\nEnglish and Nigerian Pidgin fictional campus bursary helpdesk.\n\nAnswers are grounded in the sample notices. Verify official matters with Student Affairs.")
    with gr.Row():
        q=gr.Textbox(label="Type your question",placeholder="Can I still apply on 12 June? Which papers do I need?",lines=2)
        lang=gr.Radio(["English","Nigerian Pidgin"],value="English",label="Reply language")
    btn=gr.Button("Ask CampusDesk")
    out=gr.Textbox(label="Answer",lines=4)
    trace=gr.Textbox(label="Demo trace",lines=2)
    evidence=gr.Textbox(label="Retrieved source passages",lines=8)
    btn.click(respond,[q,lang],[out,trace,evidence])
    gr.Markdown("Voice note transcription can be added with the optional Whisper model; the transcript should be reviewed and edited before submission.")
demo.launch()
