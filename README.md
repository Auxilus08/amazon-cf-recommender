# Amazon-Style Collaborative Filtering Recommender

Replicating Amazon's item-based collaborative filtering recommendation engine using Apache Spark (PySpark).

## Setup Guide

PySpark requires Java 8 or 11 to be installed on your system. 

### macOS
```bash
# Install Java
brew install openjdk@11

# Clone the repository
git clone https://github.com/Auxilus08/amazon-cf-recommender.git
cd amazon-cf-recommender

# Create and activate virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Run the PySpark pipeline (processes sample data)
python spark_pipeline.py --sample

# Launch the Streamlit app
streamlit run app.py
```

### Linux
```bash
# Install Java (Ubuntu/Debian)
sudo apt update
sudo apt install openjdk-11-jdk

# Clone the repository
git clone https://github.com/Auxilus08/amazon-cf-recommender.git
cd amazon-cf-recommender

# Create and activate virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Run the PySpark pipeline (processes sample data)
python spark_pipeline.py --sample

# Launch the Streamlit app
streamlit run app.py
```

### Windows
```powershell
# Install Java, e.g., using winget or manually downloading OpenJDK
# winget install -e --id Microsoft.OpenJDK.11

# Set JAVA_HOME environment variable (adjust path as needed)
# [Environment]::SetEnvironmentVariable("JAVA_HOME", "C:\Program Files\OpenJDK\jdk-11", "User")

# Clone the repository
git clone https://github.com/Auxilus08/amazon-cf-recommender.git
cd amazon-cf-recommender

# Create and activate virtual environment
python -m venv venv
.\venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Run the PySpark pipeline (processes sample data)
python spark_pipeline.py --sample

# Launch the Streamlit app
streamlit run app.py
```

## Running Full Data Mode

To run on the full 25M ratings dataset:
```bash
python spark_pipeline.py --download
python spark_pipeline.py --full
streamlit run app.py
```

## Project Structure

```
amazon-cf-recommender/
├── README.md
├── requirements.txt
├── app.py
├── spark_pipeline.py
├── data/
├── utils/
├── models/
└── notebooks/
```

## License

This project is licensed under the MIT License.
