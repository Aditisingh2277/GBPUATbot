import streamlit as st
from langchain.chains import RetrievalQA
from langchain_groq import ChatGroq
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.prompts import PromptTemplate
import chromadb
from langchain.vectorstores import Chroma
import os
from create_db import process_documents, create_vector_store
from dotenv import load_dotenv

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
LOGO = os.path.join(BASE_DIR, "logo.png")
DB_DIR = os.path.join(BASE_DIR, "db")

st.set_page_config(page_title="GBPUATBot", page_icon=LOGO, layout="centered")
load_dotenv()

st.markdown("""
<style>
    .block-container { padding-top: 3rem; max-width: 46rem; }
    h1 { color: #1F5C3A; }
    #MainMenu, footer { visibility: hidden; }
</style>
""", unsafe_allow_html=True)

@st.cache_resource(show_spinner="Preparing university information...")
def ensure_db():
    if not os.path.exists(os.path.join(DB_DIR, "chroma.sqlite3")):
        create_vector_store(process_documents(), DB_DIR)

CUSTOM_PROMPT = PromptTemplate(
    template="""<|system|>
    You are a university administrative assistant. Use the context to answer thoroughly.
    Follow these guidelines:
    1. Provide concise and accurate answers.
    2. For exact question matches, use the provided answer verbatim
    3. Combine information from multiple sources when needed
    4. Structure complex answers with bullet points
    5. Cite document sources when possible
    
    Context: {context}
    
    <|user|>
    Question: {question}
    
    <|assistant|>""",
    input_variables=["context", "question"]
)

@st.cache_resource
def load_qa_chain(db_path=DB_DIR):
    try:
        client = chromadb.PersistentClient(path=db_path)
        embeddings = HuggingFaceEmbeddings(
            model_name="BAAI/bge-base-en-v1.5",
            model_kwargs={'device': 'cpu'}
        )
        
        vectorstore = Chroma(
            client=client,
            collection_name="university_docs",
            embedding_function=embeddings,
            persist_directory=db_path
        )
       
        return RetrievalQA.from_chain_type(
            # llm=Ollama(model="llama3", temperature=0.3),
            # We have a choice here either using Ollama (i.e. running locally) or Groq
            llm=ChatGroq(
                temperature=0.3,
                model_name="openai/gpt-oss-120b",
                groq_api_key=os.getenv("GROQ_API_KEY")
            ),
            chain_type="stuff",
            retriever=vectorstore.as_retriever(
                search_type="mmr",
                search_kwargs={
                    "k": 8,
                    "score_threshold": 0.65
                }
            ),
            return_source_documents=True,
            chain_type_kwargs={"prompt": CUSTOM_PROMPT}
        )
    except Exception as e:
        st.error(f"System initialization failed: {str(e)}")
        st.stop()

EXAMPLES = [
    "What is the criteria for admission?",
    "Which courses does the College of Technology offer?",
    "What are the B.Tech graduation requirements?",
    "How do I contact the departments?",
]

if "messages" not in st.session_state:
    st.session_state.messages = []

def show_sources(docs):
    if not docs:
        return
    with st.expander("Sources"):
        for doc in docs[:3]:
            st.caption(doc.metadata.get("source", "Unknown file"))
            st.text(doc.page_content[:250].strip() + "...")

with st.sidebar:
    st.image(LOGO, width=90)
    st.markdown("**G.B. Pant University of Agriculture and Technology**, Pantnagar")
    st.markdown("""
- [University website](https://www.gbpuat.ac.in)
- [Academic calendar](https://www.gbpuat.ac.in/calendar.html)
- [AUAMS portal](https://gbpuat.auams.in/)
- [COT time table](https://sites.google.com/view/collegetimetabletech/home)
""")
    if st.button("Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

logo_col, title_col = st.columns([1, 6])
logo_col.image(LOGO, width=80)
title_col.title("GBPUATBot")
st.write("Ask about admissions, courses and campus life at the College of Technology.")

picked = None
if not st.session_state.messages:
    for col, pair in zip(st.columns(2), (EXAMPLES[:2], EXAMPLES[2:])):
        for example in pair:
            if col.button(example, use_container_width=True):
                picked = example

typed = st.chat_input("Type your question")
query = typed or picked

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        show_sources(message.get("sources"))

if query:
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)
    with st.chat_message("assistant", avatar=LOGO):
        try:
            with st.spinner("Looking through university documents..."):
                ensure_db()
                result = load_qa_chain()({"query": query})
            st.markdown(result["result"])
            show_sources(result["source_documents"])
            st.session_state.messages.append({
                "role": "assistant",
                "content": result["result"],
                "sources": result["source_documents"],
            })
        except Exception as e:
            print(e)
            st.error("I couldn't get an answer just now. Please try again in a minute.")

st.caption("Answers are generated by AI. Confirm important details with the university.")
