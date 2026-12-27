import streamlit as st
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.documents import Document

st.set_page_config(page_title="PDF Knowledge Assistant", page_icon="📄")
st.title("Company PDF Knowledge Assistant")
st.caption("GiftAbled Foundation - Agentic AI Engineering Programme (Mini Project)")

# Sidebar for API key and uploading PDF
api_key = st.sidebar.text_input("Enter your Gemini API Key", type="password")
uploaded_file = st.sidebar.file_uploader("Upload a PDF document", type="pdf")

if uploaded_file and api_key:
    # Track file changes so uploading a new PDF re-indexes properly
    file_id = f"{uploaded_file.name}_{uploaded_file.size}"
    if st.session_state.get("indexed_file") != file_id:
        with st.spinner("Reading and indexing your PDF..."):
            reader = PdfReader(uploaded_file)
            documents = []
            for page_num, page in enumerate(reader.pages, start=1):
                text = page.extract_text()
                if text:
                    documents.append(
                        Document(page_content=text, metadata={"page": page_num})
                    )

            splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
            chunks = splitter.split_documents(documents)

            embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
            st.session_state.vector_store = FAISS.from_documents(chunks, embeddings)
            st.session_state.indexed_file = file_id
        st.sidebar.success("PDF indexed successfully!")

    user_question = st.text_input("Ask a question about your document:")

    if user_question:
        docs = st.session_state.vector_store.similarity_search(user_question, k=3)
        
        context_text = ""
        pages_used = set()
        for doc in docs:
            context_text += f"\n[Page {doc.metadata['page']}]: {doc.page_content}\n"
            pages_used.add(str(doc.metadata['page']))

        llm = ChatGoogleGenerativeAI(
            model="gemini-3.5-flash-lite",
            google_api_key=api_key,
            temperature=0
        )
        
        prompt = f"""
        You are a helpful company assistant. Answer the user's question using ONLY the context below.
        If the answer is not found in the context, reply strictly with:
        "I am sorry, the uploaded document does not contain information to answer that question."
        
        Context:
        {context_text}
        
        Question: {user_question}
        """
        
        with st.spinner("Searching document and generating answer..."):
            response = llm.invoke(prompt)

        # Extract plain text cleanly without JSON metadata blocks
        answer_text = (
            "".join(block["text"] for block in response.content if isinstance(block, dict) and "text" in block)
            if isinstance(response.content, list)
            else response.content
        )

        st.subheader("Answer:")
        st.write(answer_text)
        st.caption(f"Sources checked: Page(s) {', '.join(sorted(pages_used))}")
else:
    st.info("Please enter your Gemini API key and upload a PDF in the sidebar to begin.")
