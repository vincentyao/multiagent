import os
import sys
import logging
from typing import Dict, TypedDict, List
from dotenv import load_dotenv

# --- 设置日志 ---
logging.getLogger('chromadb').setLevel(logging.ERROR)
logging.getLogger('huggingface_hub').setLevel(logging.ERROR)
logging.getLogger('langchain').setLevel(logging.WARNING)
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__))))

from ingestingest import run_ingestion

from langchain_openai import ChatOpenAI
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.pydantic_v1 import BaseModel, Field
from langgraph.graph import END, StateGraph

load_dotenv()

# --- 配置 ---
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY")
DEEPSEEK_BASE_URL = os.getenv("OPENAI_API_BASE", "https://api.deepseek.com/v1")

if not DEEPSEEK_API_KEY:
    print("FATAL ERROR: DEEPSEEK_API_KEY environment variable not set.")
    sys.exit(1)

# --- 1. 初始化 ---
def initialize_components():
    global llm, embeddings, vectorstore, retriever
    
    print("正在加载本地嵌入模型 (HuggingFace)...")
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    print("✅ 成功加载 HuggingFaceEmbeddings (Local).")
    
    llm = ChatOpenAI(
        model="deepseek-chat", 
        openai_api_key=DEEPSEEK_API_KEY,
        openai_api_base=DEEPSEEK_BASE_URL,
        temperature=0.0
    )
    print("✅ 成功加载 ChatOpenAI (DeepSeek).")
    
    CHROMA_PATH = "/app/chroma_db"
    try:
        vectorstore = Chroma(persist_directory=CHROMA_PATH, embedding_function=embeddings)
        if vectorstore._collection.count() == 0: raise FileNotFoundError("Empty")
        print("✅ 知识库加载成功。")
    except Exception:
        vectorstore = run_ingestion(embeddings)
        if not vectorstore: sys.exit(1)

    retriever = vectorstore.as_retriever(search_kwargs={"k": 2})

# --- 2. 状态与节点 ---
class GraphState(TypedDict):
    question: str
    generation: str
    documents: List[str]
    rewrite_count: int

def retrieve(state):
    print("--- [Agent: 检索专员] 正在检索文档... ---")
    question = state["question"]
    rewrite_count = state.get("rewrite_count", 0)
    documents = retriever.invoke(question)
    return {"documents": documents, "question": question, "rewrite_count": rewrite_count}

def generate(state):
    print("--- [Agent: 客服专家] 正在生成回答... ---")
    question = state["question"]
    documents = state["documents"]
    
    prompt = ChatPromptTemplate.from_template(
        """你是一个助手。请根据以下上下文回答问题。
        上下文: {context}
        问题: {question}
        回答:"""
    )
    rag_chain = prompt | llm | StrOutputParser()
    context_text = "\n---\n".join([d.page_content for d in documents])
    generation = rag_chain.invoke({"context": context_text, "question": question})
    return {"documents": documents, "question": question, "generation": generation}

def grade_documents(state):
    print("--- [Agent: 质检员] 正在评估文档质量... ---")
    question = state["question"]
    documents = state["documents"]
    
    class Grade(BaseModel):
        binary_score: str = Field(description="文档是否相关，'yes' 或 'no'")
        
    structured_llm_grader = llm.with_structured_output(Grade)
    system = "你是一个评分员。如果文档包含与问题相关的关键词或语义，请评为 'yes'，否则评为 'no'。"
    grade_prompt = ChatPromptTemplate.from_messages([
        ("system", system),
        ("human", "文档: {document} \n\n 问题: {question}")
    ])
    retrieval_grader = grade_prompt | structured_llm_grader
    
    relevant_found = False
    for d in documents:
        try:
            score = retrieval_grader.invoke({"question": question, "document": d.page_content})
            if score.binary_score.lower() == "yes":
                relevant_found = True
                break
        except:
            pass 
            
    if relevant_found:
        print("  -> 质检通过。")
    else:
        print("  -> 质检不通过。")
        
    return {"question": question, "documents": documents, "relevant_found": relevant_found, "rewrite_count": state["rewrite_count"]}

def transform_query(state):
    print("--- [Agent: 改写员] 正在改写问题... ---")
    question = state["question"]
    rewrite_count = state.get("rewrite_count", 0) + 1
    
    system = "你是一个改写专家。将输入问题改写为更适合检索的形式。只输出改写后的问题。"
    prompt = ChatPromptTemplate.from_messages([("system", system), ("human", question)])
    better_question = (prompt | llm | StrOutputParser()).invoke({"question": question})
    print(f"  -> 改写为: {better_question}")
    
    return {"question": better_question, "rewrite_count": rewrite_count, "documents": state["documents"]}

def decide_to_generate(state):
    relevant_found = state.get("relevant_found", False)
    rewrite_count = state.get("rewrite_count", 0)
    if relevant_found or rewrite_count >= 1:
        return "generate"
    else:
        return "transform_query"

def build_workflow():
    workflow = StateGraph(GraphState)
    workflow.add_node("retrieve", retrieve)
    workflow.add_node("grade_documents", grade_documents)
    workflow.add_node("generate", generate)
    workflow.add_node("transform_query", transform_query)

    workflow.set_entry_point("retrieve")
    workflow.add_edge("retrieve", "grade_documents")
    workflow.add_conditional_edges(
        "grade_documents",
        decide_to_generate,
        {
            "transform_query": "transform_query",
            "generate": "generate",
        },
    )
    workflow.add_edge("transform_query", "retrieve")
    workflow.add_edge("generate", END)
    return workflow.compile()

# --- 6. 交互循环 (核心修复) ---
if __name__ == "__main__":
    initialize_components()
    app = build_workflow()
    print("="*50)
    print("🤖 多智能体 Agent 就绪")
    print("="*50)

    while True:
        try:
            # 🚨 关键修复：使用 input()，它会自动打印提示符并刷新
            # \n 用于在上一条输出后换行，视觉更清晰
            user_input = input("\n请提问 > ").strip()
            
            if user_input.lower() in ["exit", "quit"]:
                print("Bye!")
                break
            
            if not user_input: continue

            print("\n🚀 开始工作...")
            inputs = {"question": user_input, "rewrite_count": 0, "documents": [], "generation": ""}
            result = app.invoke(inputs)
            print(f"\n💡 回答:\n{result['generation']}\n"+"="*50)
            
        except KeyboardInterrupt:
            print("\n退出。")
            break
        except Exception as e:
            print(f"Error: {e}")
