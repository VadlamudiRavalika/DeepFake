import os
import streamlit as st
from langchain import PromptTemplate, LLMChain, SequentialChain
from langchain_openai import OpenAI
from dotenv import load_dotenv

load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# Initialize LLM
llm = OpenAI(model_name="gpt-3.5-turbo", temperature=0.7, openai_api_key=OPENAI_API_KEY)

# Set up Streamlit UI
st.set_page_config(page_title="AI Marketing Generator", layout="wide")
st.title("🚀 AI Marketing Generator")

# Input fields
product = st.text_input("Product / Service Description")
audience = st.text_input("Target Audience (e.g. young professionals)")
tone = st.selectbox("Tone", ["Casual", "Professional", "Exciting", "Persuasive"])
generate = st.button("Generate Marketing Content")

if generate and product and audience:
    # Prompt templates
    slogan_prompt = PromptTemplate(
        input_variables=["product","audience","tone"],
        template="Create a {tone} slogan for a {product} targeting {audience}."
    )
    ad_prompt = PromptTemplate(
        input_variables=["slogan","product","audience","tone"],
        template="Using slogan: '{slogan}', write a short {tone} ad copy for {product} aimed at {audience}."
    )
    campaign_prompt = PromptTemplate(
        input_variables=["ad_copy","product","audience","tone"],
        template="Based on this ad: '''{ad_copy}''', suggest 3 distinct campaign ideas (titles + brief descriptions) in a {tone} tone."
    )

    # Chains
    slogan_chain = LLMChain(llm=llm, prompt=slogan_prompt, output_key="slogan")
    ad_chain = LLMChain(llm=llm, prompt=ad_prompt, output_key="ad_copy")
    campaign_chain = LLMChain(llm=llm, prompt=campaign_prompt, output_key="campaigns")

    # Sequential flow
    overall = SequentialChain(
        chains=[slogan_chain, ad_chain, campaign_chain],
        input_variables=["product","audience","tone"],
        output_variables=["slogan","ad_copy","campaigns"]
    )

    # Execute chain
    results = overall({"product": product, "audience": audience, "tone": tone})

    # Display results
    st.subheader("✨ Slogan")
    st.write(results["slogan"])

    st.subheader("📢 Ad Copy")
    st.write(results["ad_copy"])

    st.subheader("🎯 Campaign Ideas")
    for idx, idea in enumerate(results["campaigns"].split("\n"), start=1):
        st.write(f"**Idea {idx}:** {idea}")
