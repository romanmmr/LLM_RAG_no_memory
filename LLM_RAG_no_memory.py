import os
from dotenv import load_dotenv

from langchain_openai import ChatOpenAI
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_core.runnables import RunnableParallel
from operator import itemgetter


load_dotenv()

llm = ChatOpenAI(model="gpt-3.5-turbo-0125")
embeddings = OpenAIEmbeddings(model="text-embedding-3-large")
vector_store = InMemoryVectorStore(embeddings)

loader = PyPDFLoader(os.path.abspath(f"{__file__}\\..\\FWC26_Competition Regulations_EN.pdf"))
docs = loader.load()

# Print the first 500 characters of the 14th document
print(docs[13].page_content[:500])

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,  # chunk size (characters)
    chunk_overlap=200,  # chunk overlap (characters)
    add_start_index=True,  # track index in original document
)
all_splits = text_splitter.split_documents(list(docs[13:15]))

# Print the number of smaller sub-documents created
print(f"The pdf is divided in to {len(all_splits)} smaller sub-documents.")

document_ids = vector_store.add_documents(documents=all_splits)


retriever = vector_store.as_retriever(
    search_type="mmr",
    search_kwargs={"k": 3, "fetch_k": 5},
)

system_prompt = (
    "You are an assistant for question-answering tasks. "
    "Use the following pieces of retrieved context to answer "
    "the question. If you don't know the answer, say that you "
    "don't know. Use three sentences maximum and keep the "
    "answer concise."
    "\n\n"
    "{context}"
)

prompt = ChatPromptTemplate.from_messages(
    [
        ("system", system_prompt),
        ("human", "{input}"),
    ]
)


# 1. We wrap the first part in a RunnableParallel
# This allows 'context' and 'question' to be passed forward
setup_and_retrieval = RunnableParallel(
    {"context": itemgetter("input") | retriever, "input": itemgetter("input")}
)

# 2. We define the chain
# Note: We keep the prompt and llm together
output_chain = (
    {
        "answer": prompt | llm,
        "docs": itemgetter("context") # This grabs the docs retrieved in the previous step
    }
)

# 3. Combine them
full_chain = setup_and_retrieval | output_chain

# 4. Invoke it
result = full_chain.invoke({"input": "What happens if a game ends with a tie?"})


# Accessing the results
print("ANSWER:", result['answer'].content)

print("\nSOURCES:")
for doc in result['docs']:
    print(f"- {doc.metadata.get('source', 'Unknown source')}")
    print(f"  Page: {doc.metadata.get('page', 'Unknown page')}")
    print(f"  Page Label: {doc.metadata.get('page_label', 'Unknown page label')}")



result = full_chain.invoke({"input": "is extra time possible?"})

# Accessing the results
print("ANSWER:", result['answer'].content)

print("\nSOURCES:")
for doc in result['docs']:
    print(f"- {doc.metadata.get('source', 'Unknown source')}")
    print(f"  Page: {doc.metadata.get('page', 'Unknown page')}")
    print(f"  Page Label: {doc.metadata.get('page_label', 'Unknown page label')}")



result = full_chain.invoke({"input": "Do you remember what my initial question was?"})

# Accessing the results
print("ANSWER:", result['answer'].content)

print("\nSOURCES:")
for doc in result['docs']:
    print(f"- {doc.metadata.get('source', 'Unknown source')}")
    print(f"  Page: {doc.metadata.get('page', 'Unknown page')}")
    print(f"  Page Label: {doc.metadata.get('page_label', 'Unknown page label')}")

