import os
import streamlit as st
import pandas as pd
from dotenv import load_dotenv

from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain
from langchain_community.llms import HuggingFacePipeline

# Load environment variables
load_dotenv()
HUGGINGFACEHUB_API_TOKEN = os.getenv("HUGGINGFACEHUB_API_TOKEN")

# Set Streamlit config
st.set_page_config(page_title="AI for Marketing", layout="centered")
st.title("🤖 AI for Marketing Content Generator")

# Input fields
product = st.text_input("📦 Enter Product Name:")
audience = st.text_input("🎯 Enter Target Audience:")
benefits = st.text_area("✨ Enter Product Benefits:")
tone = st.selectbox("🎨 Choose Tone", ["Professional", "Exciting", "Casual", "Persuasive"])
language = st.selectbox("🌐 Choose Language", ["English", "Spanish", "French", "German", "Hindi", "Telugu"])
hashtags = st.text_input("📢 Add Optional Hashtags (comma-separated)")

# Load model
@st.cache_resource(show_spinner="🔄 Loading Hugging Face model...")
def load_model():
    model_name = "google/flan-t5-base"
    tokenizer = AutoTokenizer.from_pretrained(model_name, token=HUGGINGFACEHUB_API_TOKEN)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name, token=HUGGINGFACEHUB_API_TOKEN)
    pipe = pipeline("text2text-generation", model=model, tokenizer=tokenizer, max_new_tokens=256, temperature=0.7)
    return HuggingFacePipeline(pipeline=pipe)

llm = load_model()

# Prompt templates
slogan_prompt = PromptTemplate.from_template(
    "Create a {tone} marketing slogan in {language} for a product called '{product_name}' for the audience: {audience}."
)
ad_copy_prompt = PromptTemplate.from_template(
    "Write a persuasive ad copy in {language} for '{product_name}', highlighting these benefits: {benefits}. Use a {tone} tone."
)
campaign_prompt = PromptTemplate.from_template(
    "Suggest a unique and creative {tone} marketing campaign idea in {language} for '{product_name}' targeting {audience}."
)

# Chains
slogan_chain = LLMChain(prompt=slogan_prompt, llm=llm)
ad_copy_chain = LLMChain(prompt=ad_copy_prompt, llm=llm)
campaign_chain = LLMChain(prompt=campaign_prompt, llm=llm)

# Run single generation
if st.button("🚀 Generate"):
    if not product or not audience or not benefits:
        st.warning("⚠ Please fill all the fields above.")
    else:
        with st.spinner("⏳ Generating content..."):
            slogan = slogan_chain.run(product_name=product, audience=audience, tone=tone, language=language)
            ad_copy = ad_copy_chain.run(product_name=product, benefits=benefits, tone=tone, language=language)
            campaign = campaign_chain.run(product_name=product, audience=audience, tone=tone, language=language)

            if hashtags:
                hashtag_str = " ".join([f"#{tag.strip()}" for tag in hashtags.split(",")])
                slogan += f"\n\n📌 {hashtag_str}"
                ad_copy += f"\n\n📌 {hashtag_str}"
                campaign += f"\n\n📌 {hashtag_str}"

        st.success("✅ Content Generated!")

        st.subheader("🎯 Slogan")
        st.write(slogan)

        st.subheader("📝 Ad Copy")
        st.write(ad_copy)

        st.subheader("📢 Campaign Idea")
        st.write(campaign)

        # Store in session
        st.session_state["slogan"] = slogan
        st.session_state["ad_copy"] = ad_copy
        st.session_state["campaign"] = campaign

        # Export to CSV
        df = pd.DataFrame({
            "Product": [product],
            "Audience": [audience],
            "Benefits": [benefits],
            "Tone": [tone],
            "Language": [language],
            "Slogan": [slogan],
            "Ad Copy": [ad_copy],
            "Campaign Idea": [campaign]
        })
        st.download_button("📁 Download as CSV", df.to_csv(index=False).encode('utf-8'), "marketing_output.csv", "text/csv")

        # Export to Text
        text_output = f"""Product: {product}
Audience: {audience}
Benefits: {benefits}
Tone: {tone}
Language: {language}

🎯 Slogan:
{slogan}

📝 Ad Copy:
{ad_copy}

📢 Campaign Idea:
{campaign}
"""
        st.download_button("📄 Download as TXT", text_output, "marketing_idea.txt", "text/plain")


# Optional bulk generation via CSV
st.divider()
st.subheader("📂 Optional: Bulk Product Slogan Generator")
uploaded_csv = st.file_uploader("Upload CSV with 'Product' column", type=["csv"])

if uploaded_csv:
    df_bulk = pd.read_csv(uploaded_csv)
    if "Product" not in df_bulk.columns:
        st.error("❌ CSV must have a 'Product' column.")
    else:
        st.info("Processing first 10 products only...")
        bulk_results = []
        for i, row in df_bulk.head(10).iterrows():
            p = row["Product"]
            slogan = slogan_chain.run(product_name=p, audience=audience, tone=tone, language=language)
            bulk_results.append({"Product": p, "Slogan": slogan})

        bulk_df = pd.DataFrame(bulk_results)
        st.dataframe(bulk_df)

        st.download_button("📥 Download Bulk Slogans", bulk_df.to_csv(index=False).encode("utf-8"), "bulk_slogans.csv", "text/csv")