import os
import sys

# 导入文档加载器
from langchain_community.document_loaders import TextLoader
# 导入文本分割器
from langchain_text_splitters import RecursiveCharacterTextSplitter
# 🚨 关键修复：使用新的 langchain_huggingface 包导入嵌入模型，消除警告
from langchain_huggingface import HuggingFaceEmbeddings
# 导入向量库
from langchain_community.vectorstores import Chroma

# --- Docker 容器内路径配置 ---
# 知识库文件在容器内的绝对路径
KNOWLEDGE_FILE = "/app/knowledge_base/knowledge_base.txt"
# ChromaDB 数据将持久化到这个目录（由卷挂载）
CHROMA_PATH = "/app/chroma_db"

def run_ingestion(embeddings):
    """
    执行文档加载、分割、嵌入和存储的过程。
    """
    print("--------------------------------------------------")
    print("⚠️ 正在进行首次数据摄取 (使用本地模型)...")
    print("--------------------------------------------------")
    try:
        print(f"--- 1. 知识库摄取开始：处理文件 {KNOWLEDGE_FILE} ---")
        
        # 1. 加载文档
        if not os.path.exists(KNOWLEDGE_FILE):
            raise FileNotFoundError(f"文件未找到: {KNOWLEDGE_FILE}")
            
        loader = TextLoader(KNOWLEDGE_FILE, encoding='utf-8')
        documents = loader.load()

        # 2. 分割文档
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )
        chunks = text_splitter.split_documents(documents)
        print(f"   -> 文档已分割成 {len(chunks)} 个块。")
        
        # 3. 存储到 ChromaDB
        print(f"--- 2. 正在将数据存入 ChromaDB ({CHROMA_PATH})... ---")
        # 注意：这里我们传入已经初始化好的 embeddings 对象
        vectorstore = Chroma.from_documents(
            chunks,
            embeddings,
            persist_directory=CHROMA_PATH
        )
        print("✅ 数据摄取完成。")
        return vectorstore

    except FileNotFoundError as e:
        print(f"❌ 文档加载失败: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"❌ 数据摄取失败，程序退出。错误: {e}")
        sys.exit(1)

    return None

if __name__ == "__main__":
    print("此脚本仅用于被 agent_demo.py 导入调用，不应直接执行。")
