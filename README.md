# 🚀 DataSense AI

An AI-powered Data Quality Analysis and Machine Learning Platform built with Python and Flask.

DataSense AI is a web-based platform that allows users to upload CSV datasets, analyze data quality, clean data, generate statistical insights, create visualizations, train and compare machine learning models, make predictions, and download analysis reports through an interactive dashboard.

## ✨ Features

- 📂 Upload CSV datasets
- 👀 Preview uploaded datasets
- 📊 Dataset summary (rows, columns, memory usage, data types)
- 🩺 Dataset health analysis
- 📈 Dataset quality score
- 🤖 Machine Learning readiness score
- 💡 Smart data cleaning recommendations
- 🎯 Suggested target column for machine learning
- 🔍 Detect missing values and duplicate rows
- 📉 Calculate missing value percentage
- 🧹 Remove duplicate rows
- 🧹 Remove missing rows
- 🔧 Fill missing values using Mean, Median, or Mode
- 📋 Display column names and data types
- 📌 Show unique values for each column
- 📐 Statistical analysis (Mean, Median, Mode, Min, Max, Standard Deviation, Variance)
- 📊 Generate visualizations:
  - Histogram
  - Box Plot
  - Scatter Plot
  - Correlation Heatmap
  - Bar Chart
  - Line Chart
  - Pie Chart
- 📥 Download cleaned dataset
- 📄 Download analysis report
- 🎨 Responsive Bootstrap dashboard
### 🤖 Machine Learning
- Select target columns for model training
- Support for Regression and Classification tasks
- Train Linear Regression and Random Forest Regression models
- Train Logistic Regression and Random Forest Classification models
- Compare multiple machine learning models
- Evaluate models using appropriate performance metrics
- Display confusion matrices for classification
- Visualize Random Forest feature importance
- Automatically select and save the best-performing model
- Make predictions using trained models
- Handle numerical and categorical features through preprocessing pipelines

## 🛠️ Tech Stack

### Backend
- Python
- Flask

### Data Processing
- Pandas
- NumPy

### Machine Learning
- Scikit-learn
- Joblib

### Data Visualization
- Matplotlib

### Frontend
- HTML
- CSS
- Bootstrap 5
- Jinja2

### Development Tools
- Git
- GitHub
- VS Code

## 📂 Project Structure

```text
DataSense-AI/
│
├── app.py
├── config.py
├── logger.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── database/
├── logs/
├── models/
├── reports/
├── services/
├── uploads/
├── utils/
├── static/
└── templates/
```

## 🌐 Live Demo

**👉 [Try DataSense AI live](https://datasense-ai-3v3w.onrender.com)**

> ⏳ Hosted on Render's free tier, so the first load may take 30-60 seconds to wake up.

## 📸 Screenshots

| Dashboard | Data Cleaning |
|-----------|---------------|
| ![Dashboard](docs/screenshots/dashboard.png) | ![Cleaning](docs/screenshots/cleaning.png) |

| Visualizations | Model Comparison |
|----------------|------------------|
| ![Charts](docs/screenshots/charts.png) | ![Models](docs/screenshots/models.png) |

## ⚙️ Installation

1. Clone the repository

```bash
git clone https://github.com/Neelu-Verma-26/DataSense-AI.git
```

2. Navigate to the project directory

```bash
cd DataSense-AI
```

3. Create a virtual environment

```bash
python -m venv venv
```

4. Activate the virtual environment

**Windows**

```bash
venv\Scripts\activate
```

**Linux / macOS**

```bash
source venv/bin/activate
```

5. Install dependencies

```bash
pip install -r requirements.txt
```

6. Run the application

```bash
python app.py
```

7. Open your browser and visit

```
http://127.0.0.1:5001
```
## 🚀 Future Enhancements

The current release (**Version 2.0**) provides data quality analysis, data cleaning, statistical analysis, visualization, machine learning, prediction, and report generation.

Future improvements may include:

- 🔐 User Authentication (Login & Registration)
- 📂 Dataset History Management
- 🐳 Docker Support
- 📊 Advanced Model Monitoring
- 📈 Model Performance Tracking
- 🔔 Automated Alerts for Model Performance Changes

## 👩‍💻 Author

**Neelu Verma**

B.Tech CSE (AI & ML)

GitHub: https://github.com/Neelu-Verma-26

LinkedIn: https://www.linkedin.com/in/YOUR-PROFILE