import validators, streamlit as st
from langchain.prompts import PromptTemplate
from langchain_groq import ChatGroq
from langchain.chains.summarize import load_summarize_chain
from langchain_community.document_loaders import YoutubeLoader, UnstructuredURLLoader


# Streamlit App Configuration
st.set_page_config(page_title="LangChain: Summarize Text From YT or Website", page_icon="🦜")
st.title("🦜 LangChain: Summarize Text From YT or Website")
st.subheader('Summarize URL')


# Sidebar for API Key Input
with st.sidebar:
    groq_api_key = st.text_input("Groq API Key", value="", type="password")

generic_url = st.text_input("URL", label_visibility="collapsed")

# Initialize LLM with Groq API
if groq_api_key:
    llm = ChatGroq(model="Gemma-7b-It", groq_api_key=groq_api_key)
else:
    llm = None

# Define Summarization Prompt
prompt_template = """
Provide a summary of the following content in 300 words:
Content: {text}
"""
prompt = PromptTemplate(template=prompt_template, input_variables=["text"])

# Summarization Function
def summarize_content(documents, llm, prompt):
    """Helper function to summarize content using the specified chain type."""
    chain = load_summarize_chain(llm, chain_type="map_reduce", prompt=prompt)
    return chain.run(documents)

# Process URL and Summarize Content
if st.button("Summarize the Content from YT or Website"):
    # Validate inputs
    if not groq_api_key.strip() or not generic_url.strip():
        st.error("Please provide both the Groq API Key and a URL to get started.")
    elif not validators.url(generic_url):
        st.error("Please enter a valid URL. It can be a YouTube video URL or a website URL.")
    elif not llm:
        st.error("Groq API Key is invalid or not initialized.")
    else:
        try:
            with st.spinner("Loading content and generating summary..."):
                # Determine the loader based on URL type
                if "youtube.com" in generic_url or "youtu.be" in generic_url:
                    loader = YoutubeLoader.from_youtube_url(generic_url, add_video_info=False)
                else:
                    # Note: UnstructuredURLLoader may load large amounts of data from websites without content limits,
                    # which can cause performance issues. Consider future optimizations to restrict fetched content size.
                    loader = UnstructuredURLLoader(
                        urls=[generic_url],
                        ssl_verify=False,
                        headers={"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 13_5_1) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/116.0.0.0 Safari/537.36"}
                    )
                documents = loader.load()

                # Check if any documents were loaded
                if not documents or len(documents) == 0:
                    st.error("Failed to load content from the URL. Please check the link or try again later.")
                else:
                    # Summarize the content using the defined function
                    summary = summarize_content(documents, llm, prompt)
                    st.subheader("Summary of the content")
                    st.write(summary)
        except Exception as e:
            st.error(f"An error occurred while processing the content: {str(e)}")
            st.error("Please check your URL or API key, or try again later.")
