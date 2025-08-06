from langchain.chat_models import Llama 3.1 405B
LLM= Llama 3.1 405B(Llama 3.1 405B_api_key="YOUR_API_KEY')
)
from langchain.prompts import PromptTemplate

slogan_prompt = PromptTemplate.from_template(
    "Create a catchy and creative marketing slogan for a product named '{product_name}' targeting {audience}."
)
ad_copy_prompt = PromptTemplate.from_template(
    "Write a short, engaging ad copy for a product called '{product_name}' highlighting its benefits: {benefits}."
)
campaign_prompt = PromptTemplate.from_template(
    "Suggest a unique marketing campaign idea for a product: '{product_name}'. Target audience: {audience}."
)
from langchain.chains import LLMChain

slogan_chain = LLMChain(prompt=slogan_prompt, llm=llm)
ad_copy_chain = LLMChain(prompt=ad_copy_prompt, llm=llm)
campaign_chain = LLMChain(prompt=campaign_prompt, llm=llm)

import streamlit as st

st.title("AI Marketing Platform")

product = st.text_input("Product Name")
audience = st.text_input("Target Audience")
benefits = st.text_area("Product Benefits")

if st.button("Generate Content"):
    st.subheader("Slogan:")
    st.write(slogan_chain.run(product_name=product, audience=audience))

    st.subheader("Ad Copy:")
    st.write(ad_copy_chain.run(product_name=product, benefits=benefits))

    st.subheader("Campaign Idea:")
    st.write(campaign_chain.run(product_name=product, audience=audience))
