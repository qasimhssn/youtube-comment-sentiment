FROM python:3.13-slim

# Spark runs on the Java virtual machine
RUN mkdir -p /usr/share/man/man1 \
    && apt-get update \
    && apt-get install -y --no-install-recommends default-jre-headless procps \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
# PYTHONPATH lets Spark's Python workers import sentiment.py
ENV PYTHONPATH=/app \
    PYTHONUNBUFFERED=1 \
    TOKENIZERS_PARALLELISM=false

# CPU-only PyTorch: the default download bundles about 2 GB of GPU libraries we do not need
RUN pip install --no-cache-dir torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Download the Spark-Kafka connector jars now, so the container does not fetch them on every start
RUN python -c "import pyspark; from pyspark.sql import SparkSession; SparkSession.builder.master('local[1]').config('spark.jars.packages', 'org.apache.spark:spark-sql-kafka-0-10_2.13:' + pyspark.__version__).getOrCreate().stop()"

COPY . .
CMD ["python", "job.py"]
