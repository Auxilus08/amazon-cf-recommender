#!/usr/bin/env bash
# ============================================================
# setup_spark.sh — Helper script to set up Spark dependencies
# Amazon CF Recommender — Big Data Edition
# ============================================================
# This script helps install Java (required by Spark) and verify
# that PySpark is ready to use.
# Usage: chmod +x setup_spark.sh && ./setup_spark.sh
# ============================================================

set -e

echo "============================================"
echo "  Amazon CF Recommender — Spark Setup"
echo "============================================"
echo ""

# ---- Check Python ----
echo "[1/4] Checking Python..."
if command -v python3 &> /dev/null; then
    PYTHON_VERSION=$(python3 --version 2>&1)
    echo "  ✅ $PYTHON_VERSION"
else
    echo "  ❌ Python 3 not found. Please install Python 3.9+"
    exit 1
fi

# ---- Check Java ----
echo "[2/4] Checking Java (required by Apache Spark)..."
if command -v java &> /dev/null; then
    JAVA_VERSION=$(java -version 2>&1 | head -n 1)
    echo "  ✅ $JAVA_VERSION"
else
    echo "  ⚠️  Java not found. Installing OpenJDK 11..."

    if [[ "$OSTYPE" == "linux-gnu"* ]]; then
        sudo apt-get update && sudo apt-get install -y openjdk-11-jdk
    elif [[ "$OSTYPE" == "darwin"* ]]; then
        brew install openjdk@11
        echo 'export PATH="/usr/local/opt/openjdk@11/bin:$PATH"' >> ~/.zshrc
        source ~/.zshrc
    else
        echo "  ❌ Unsupported OS. Please install Java 11 manually."
        echo "     Download: https://adoptium.net/"
        exit 1
    fi

    echo "  ✅ Java installed successfully"
fi

# ---- Install Python Dependencies ----
echo "[3/4] Installing Python dependencies..."
pip install -r requirements.txt
echo "  ✅ Dependencies installed"

# ---- Verify PySpark ----
echo "[4/4] Verifying PySpark installation..."
python3 -c "
from pyspark.sql import SparkSession
spark = SparkSession.builder.master('local[1]').appName('test').getOrCreate()
print('  ✅ PySpark', spark.version, 'is working!')
spark.stop()
"

echo ""
echo "============================================"
echo "  ✅ Setup complete! You're ready to go."
echo ""
echo "  Next steps:"
echo "    1. python spark_pipeline.py --sample"
echo "    2. streamlit run app.py"
echo "============================================"
