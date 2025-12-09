# File: scripts/Dockerfile

FROM python:3.10-slim

# 设置工作目录
WORKDIR /app

# 🚨 关键修复 1：强制 Python 无缓冲，确保 print 立即显示
ENV PYTHONUNBUFFERED=1
# 🚨 关键修复 2：强制环境编码为 UTF-8，防止 input() 处理中文报错
ENV PYTHONIOENCODING=utf-8
ENV LANG=C.UTF-8

# 复制依赖文件
COPY scripts/requirements.txt .

# 安装依赖
RUN pip install --no-cache-dir -r requirements.txt

# 复制项目文件
COPY knowledge_base /app/knowledge_base
COPY scripts /app/scripts

# 修正工作目录
WORKDIR /app/scripts

# 启动命令
CMD ["python3", "agent_demo.py"]
