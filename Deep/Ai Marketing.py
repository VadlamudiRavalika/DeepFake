import streamlit as st
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
import os, pandas as pd, io, re, time, concurrent.futures, requests
from google_sheets_exporter import upload_to_google_sheets
from PIL import Image
from io import BytesIO
import pytesseract
import speech_recognition as sr
from diffusers import StableDiffusionPipeline
import torch
from textblob import TextBlob
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from googletrans import Translator

# ------------- CONFIG & KEYS -------------
st.set_page_config(page_title="🚀 AI Marketing Generator", layout="wide")
load_dotenv()
GEMINI_API_KEY, OPENAI_API_KEY = os.getenv("GEMINI_API_KEY"), os.getenv("OPENAI_API_KEY")
if not (GEMINI_API_KEY and OPENAI_API_KEY):
    st.error("❌ Missing API key(s). Please check .env"); st.stop()

ai_models = {
    "Gemini": ChatGoogleGenerativeAI(model="gemini‑2.5-pro‑exp‑03‑25", google_api_key=GEMINI_API_KEY),
    "GPT-3.5": ChatOpenAI(model_name="gpt-3.5-turbo", openai_api_key=OPENAI_API_KEY)
}

TRANSLATOR = Translator()
BRAND_TONES = {"Nike":"Energetic and motivational", "Apple":"Minimal and innovative", "Dove":"Empowering and empathetic"}

pytesseract.pytesseract.tesseract_cmd = r"C:\\Program Files\\Tesseract-OCR\\tesseract.exe"

# ------------- UTILITIES -------------

@st.cache_resource
def load_sd_model():
    return StableDiffusionPipeline.from_pretrained(
        "CompVis/stable-diffusion-v1-4", torch_dtype=torch.float16, revision="fp16"
    )
pipe = load_sd_model().to("cuda" if torch.cuda.is_available() else "cpu")

def analyze_sentiment(text):
    p = TextBlob(text).sentiment.polarity
    return "Positive" if p > 0.2 else "Negative" if p < -0.2 else "Neutral"

def recommend_content(current, history=[]):
    if not history: return None
    tfidf = TfidfVectorizer().fit_transform(history + [current])
    sim = cosine_similarity(tfidf[-1], tfidf[:-1])[0]
    return history[sim.argmax()] if sim.max()>0.3 else None

def send_to_notion(content):
    url="https://api.notion.com/v1/pages"
    headers={"Authorization":f"Bearer {os.getenv('NOTION_TOKEN')}",
             "Content-Type":"application/json","Notion-Version":"2022-06-28"}
    data={"parent":{"database_id":os.getenv("NOTION_DB")},"properties":{"Title":{"title":[{"text":{"content":content}}]}}}
    r = requests.post(url, headers=headers, json=data)
    return r.status_code==200

# ------------- UI & MAIN LOGIC -------------

st.markdown("""<style>.stButton>button{background:#4CAF50;color:#fff}</style>""", unsafe_allow_html=True)
st.title("🚀 AI Marketing Generator")
st.write("Generate & refine marketing copy — now with analytics, collaboration & localization!")

if "selected_outputs" not in st.session_state:
    st.session_state.selected_outputs = {}
if "history" not in st.session_state:
    st.session_state.history = []

with st.sidebar.expander("🎤🖼 Optional Input via Image/Voice"):
    method = st.radio("Input Method", ["None","Image","Voice"], horizontal=True)
    if method=="Image":
        img = st.file_uploader("Upload Image", type=["png","jpg","jpeg"])
        if img:
            im=Image.open(BytesIO(img.read()))
            st.image(im, use_container_width=True)
            txt=pytesseract.image_to_string(im).strip()
            st.session_state["image_text"]=txt; st.success(txt)
    if method=="Voice":
        aud=st.file_uploader("Upload Audio", type=["wav","mp3","m4a"])
        if aud:
            r=sr.Recognizer()
            with sr.AudioFile(aud) as src:
                txt=r.recognize_google(r.record(src)).strip()
            st.session_state["image_text"]=txt; st.success(txt)
    if st.button("🔄 Reset Extracted"): st.session_state.pop("image_text",None)

# Single Campaign Flow
col1, col2 = st.columns([2,1])
with col1:
    cat = st.selectbox("Content Type", ["Campaign Idea","Slogan","Ad Copy"])
    typ = st.selectbox("Input Type", ["Specific Product","Brand"])
    prod = st.text_input(f"Enter {typ} Name", value=st.session_state.get("image_text",""))
    platform = st.selectbox("Platform",["General","Instagram","LinkedIn","Twitter","Email"])
    tone = st.selectbox("Tone",["Casual","Professional","Exciting","Persuasive"])
    lang = st.selectbox("Language",["English","Hindi","Spanish","French","German","Chinese","Japanese"])
    limit = st.slider("Word Limit",10,100,50)
    model = st.selectbox("AI Model", list(ai_models), index=list(ai_models).index(st.session_state.get("last_model","Gemini")))
    if st.button("Generate Content"):
        if not prod: st.warning("Enter a name!"); st.stop()
        prompt = f"Write a {cat.lower()} for '{prod}' using a {tone.lower()} tone, max {limit} words, platform {platform}. Generate in {lang}."
        if typ=="Brand":
            btone = BRAND_TONES.get(prod,tone); prompt+=f" Maintain {btone} voice."
        res = ai_models[model].invoke(prompt)
        text = getattr(res,"content",str(res)).strip()
        opts = list(dict.fromkeys([o.strip() for o in text.split("\n") if o.strip()]))[:5] or ["No output"]
        st.session_state.selected_outputs[prod] = {"type":cat, "options":opts, "selected":"","sentiments":{},"localized":{}}
        st.session_state.history += opts
        st.session_state.last_model = model

    if prod in st.session_state.selected_outputs:
        data = st.session_state.selected_outputs[prod]
        sel = st.radio(f"Select best {data['type']}", data["options"], key=f"sel_{prod}")
        data["selected"]=sel
        st.success(sel)

        # Sentiment
        sent = analyze_sentiment(sel)
        st.info(f"🧠 Sentiment: {sent}")
        data["sentiments"][sel] = sent

        # Recommendation
        rec = recommend_content(sel, st.session_state.history)
        if rec and rec!=sel:
            st.write("You might also like:", rec)

        # Localization
        locally = TRANSLATOR.translate(sel, dest=lang[:2]).text
        data["localized"][lang] = locally
        st.write(f"🌍 Localized ({lang}): {locally}")

        # Collaborative Feedback
        fb = st.text_area("Feedback / Comments")
        data["feedback"] = fb

        # Image Generation
        if st.button("Generate Image", key=f"img_{prod}"):
            with st.spinner("Creating image..."):
                img = pipe(sel).images[0]
                st.image(img, caption=sel)

        # Push to Notion
        if st.button("➡️ Send to Notion"):
            ok = send_to_notion(sel)
            st.success("Sent!") if ok else st.error("Failed")

# Bulk Flow + Analytics
with col2:
    st.subheader("📂 Bulk Generation & Analytics")
    f = st.file_uploader("CSV with Product column", type="csv")
    if st.button("Generate Bulk"):
        if not f: st.warning("Upload CSV"); st.stop()
        df = pd.read_csv(f)
        if "Product" not in df:
            st.error("Needs Product column"); st.stop()
        prods = df["Product"].dropna().tolist()[:20]
        def gen(p):
            prm = f"Write a {cat.lower()} for '{p}', tone {tone}, limit {limit}, platform {platform}, lang {lang}."
            res = ai_models[model].invoke(prm)
            txt = getattr(res,"content",str(res)).split("\n")[0]
            return p, txt
        with concurrent.futures.ThreadPoolExecutor() as ex:
            for p,txt in ex.map(gen, prods):
                st.session_state.selected_outputs[p] = {"type":cat,"options":[txt],"selected":txt,
                    "sentiments":{txt:analyze_sentiment(txt)}, "localized":{lang:TRANSLATOR.translate(txt, dest=lang[:2]).text},
                    "feedback":""}
    # Analytics
    if st.session_state.selected_outputs:
        df = pd.DataFrame([{"Product":p, "Content":d["selected"], "Sentiment":d["sentiments"].get(d["selected"],"")}
                           for p,d in st.session_state.selected_outputs.items()])
        st.write(df)
        st.bar_chart(df["Sentiment"].value_counts())
        st.download_button("Download Excel", df.to_excel(index=False), "analytics.xlsx", "application/vnd.ms-excel")

        if st.button("Export All to Google Sheets"):
            upload_to_google_sheets(df, df.columns, sheet_name="Marketing_Content")
            st.success("Exported!")
