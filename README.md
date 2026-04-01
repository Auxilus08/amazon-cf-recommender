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

## Deployment

The easiest and free way to deploy this project is using **Streamlit Community Cloud**.

### Prerequisites

1. Your code must be pushed to a public GitHub repository.

### Steps to Deploy

1. Go to [Streamlit Community Cloud](https://share.streamlit.io/).
2. Click on **Continue with GitHub** to log in and connect your GitHub account.
3. Click on the **New app** button.
4. Select your repository: `Auxilus08/amazon-cf-recommender`
5. Ensure the **Main file path** is set to `app.py`.
6. Click **Deploy!**

Your application will be live in a few minutes and you will get a shareable URL. 
Note: The Streamlit Community Cloud has memory limits, so it is recommended to push the much smaller pre-computed models (like `models/item_similarity.pkl`) to GitHub rather than running the full PySpark pipeline on the cloud server. Make sure to run `python spark_pipeline.py --sample` locally first and commit the `models/` directory.
