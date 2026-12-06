from flask import Flask, render_template, request, session, send_file, url_for, redirect
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import os
import math
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score,  accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.preprocessing import LabelEncoder, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
import joblib

app = Flask(__name__)
app.secret_key =  "datasense_ai_secret_key"

os.makedirs("static", exist_ok=True)

def generate_dataset_report(df):
    rows = df.shape[0]
    columns = df.shape[1]
    column_names = list(df.columns)
    
    missing_values = df.isnull().sum()
    missing_values = missing_values[missing_values > 0]
    if missing_values.empty:
            missing_values_html = "<p>No Missing Values found</p>"
    else:
            missing_values_html = (missing_values.rename_axis("Column")
                                   .reset_index(name="Missing Values")
                                   .to_html(
                                       classes="table table-striped table-hover table-bordered",
                                       index=False
                                       )
                                       )

    duplicate_rows = df.duplicated().sum()
    if duplicate_rows == 0:
        duplicate_status = "🟢 Excellent"
        duplicate_message = "No duplicate rows found."

    else:
        duplicate_status = "🟡 Warning"
        duplicate_message = f"{duplicate_rows} duplicate rows found."

    table = df.head().to_html(
        classes="table table-striped table-hover table-bordered",
        index=False
    )

    memory = df.memory_usage().sum()

    if memory < (1024 ** 2):
        memory_size = f"{memory / 1024:.2f} KB"
    else:
        memory_size = f"{memory / (1024 ** 2):.2f} MB"

    numeric_df = df.select_dtypes(include="number")
    numeric_columns = numeric_df.shape[1]
    numeric_column_names = numeric_df.columns.tolist()

    categorical_df = df.select_dtypes(include="object")
    categorical_columns = categorical_df.shape[1]

    column_types = df.dtypes
    column_types_html = (
        column_types.rename_axis("Column")
        .reset_index(name="Data Type")
        .to_html(
            classes="table table-striped table-hover table-bordered",
            index=False
        )
    )

    unique_values = df.nunique()
    unique_values_html = (
        unique_values.rename_axis("Column")
        .reset_index(name="Unique Values")
        .to_html(
            classes="table table-striped table-hover table-bordered",
            index=False
        )
    )
    constant_columns = unique_values[unique_values == 1].index.tolist()
    target_candidates = []

    for column in column_names:
        unique_count = df[column].nunique()

        if pd.api.types.is_numeric_dtype(df[column]):
            if unique_count > 1:
                target_candidates.append(column)

        elif df[column].dtype == "object":
            if 2 <= unique_count <= 10:
                target_candidates.append(column)

    missing_percentage = (missing_values / rows) * 100
    missing_percentage_html = (
        missing_percentage.rename_axis("Column")
            .reset_index(name="Missing Percentage (%)")
            .to_html(
                classes="table table-striped table-hover table-bordered",
                index=False
            )
        )

    total_missing = missing_values.sum()
    overall_missing_percentage = (total_missing / (rows * columns)) * 100
    duplicate_percentage = (duplicate_rows/rows)*100

    quality_score = 100-overall_missing_percentage-duplicate_percentage
    quality_score = max(quality_score,0)
    quality_score = round(quality_score, 2)

    overall_missing_percentage = round(overall_missing_percentage, 2)
    if overall_missing_percentage==0:
        missing_status = "🟢 Excellent"
        missing_message= "No missing values found"
    elif overall_missing_percentage <= 10:
        missing_status = "🟡 Warning"
        missing_message = f"{overall_missing_percentage}% missing values detected."
    else:
        missing_status = "🔴 Poor"
        missing_message =  f"{overall_missing_percentage}% missing values detected."

    correlation_matrix = df.corr(numeric_only=True)
    highly_correlated = []
    for i in range(len(correlation_matrix.columns)):
        for j in range(i + 1, len(correlation_matrix.columns)):
            if abs(correlation_matrix.iloc[i, j]) >= 0.80:
                col1 = correlation_matrix.columns[i]
                col2 = correlation_matrix.columns[j]
                corr_value = correlation_matrix.iloc[i, j]
                highly_correlated.append(
                    f"{col1} ↔ {col2} ({corr_value:.2f})"
                )

    health_issues = []

    if overall_missing_percentage > 0:
        health_issues.append("Missing values detected")

    if duplicate_rows > 0:
        health_issues.append("Duplicate rows detected")

    if len(constant_columns) > 0:
        health_issues.append("Constant columns detected")

    if len(highly_correlated) > 0:
        health_issues.append("Highly correlated columns detected")

    if len(health_issues) == 0:
        dataset_health = "🟢 Excellent"
        health_message = "No major data quality issues detected."
    elif len(health_issues) <= 2:
        dataset_health = "🟡 Moderate"
        health_message = "Some data quality issues need attention."
    else:
        dataset_health = "🔴 Poor"
        health_message = "Multiple data quality issues detected."

    if quality_score >= 90:
        dataset_condition = "Dataset is in excellent condition."

    elif quality_score >= 70:
        dataset_condition = "Dataset is in good condition but needs minor cleaning."

    else:
        dataset_condition = "Dataset requires significant preprocessing before analysis."

    dataset_overview = (
        f"Dataset contains {rows} rows and {columns} columns. "
        f"It has {numeric_columns} numeric columns and "
        f"{categorical_columns} categorical columns. "
        f"Dataset quality score is {quality_score}%. "
        f"{dataset_condition}"
    )

    recommendations = []

    if overall_missing_percentage > 0:
        recommendations.append(
            "Fill or remove missing values."
        )

    if duplicate_rows > 0:
        recommendations.append(
            "Remove duplicate rows."
        )

    if len(constant_columns) > 0:
        recommendations.append(
            "Remove constant columns."
        )

    if len(highly_correlated) > 0:
        recommendations.append(
            "Consider removing highly correlated features."
        )

    if categorical_columns > 0:
        recommendations.append(
            "Encode categorical columns before training."
        )

    target_keywords = [
    "target",
    "label",
    "class",
    "price",
    "salary",
    "income",
    "churn",
    "survived",
    "purchased",
    "output"
    ]

    target_column = None

    for column in column_names:
        if column.lower() in target_keywords:
            target_column = column
            break

        if target_column is None:
            candidate_target = None
            identifier_keywords = ["id", "identifier", "code"]

        for column in column_names:
            if pd.api.types.is_datetime64_any_dtype(df[column]):
                continue

            column_words = column.lower().replace("_", " ").split()
            if any(keyword in column_words for keyword in identifier_keywords):
                continue

            if pd.api.types.is_numeric_dtype(df[column]) and unique_values[column] > 1:
                candidate_target = column

            if not pd.api.types.is_numeric_dtype(df[column]) and 2 <= df[column].nunique() <= 10:
                candidate_target = column
                break
            if candidate_target is not None:
                target_column = candidate_target


    ml_readiness_score = quality_score
    if ml_readiness_score >= 90:
        ml_readiness_message = "✅ Ready for Machine Learning."

    elif ml_readiness_score >= 70:
        ml_readiness_message = "⚠️ Minor preprocessing recommended."

    else:
        ml_readiness_message = "❌ Significant preprocessing required."

    return {
    "rows": rows,
    "columns": columns,
    "column_names": column_names,
    "missing_values_html": missing_values_html,
    "duplicate_rows": duplicate_rows,
    "total_missing_values": int(total_missing),
    "table": table,
    "memory_usage": memory_size,
    "numeric_columns": numeric_columns, 
    "numeric_column_names": numeric_column_names,
    "categorical_columns": categorical_columns,
    "column_types_html": column_types_html,
    "unique_values_html":unique_values_html,
    "missing_percentage_html": missing_percentage_html,
    "quality_score": quality_score,
    "missing_status": missing_status,
    "missing_message": missing_message,
    "duplicate_status": duplicate_status,
    "duplicate_message": duplicate_message,
    "constant_columns": constant_columns,
    "highly_correlated": highly_correlated,
    "dataset_health": dataset_health,
    "health_message": health_message,
    "health_issues": health_issues,
    "dataset_overview": dataset_overview,
    "recommendations": recommendations,
    "target_column": target_column,
    "ml_readiness_score": ml_readiness_score,
    "ml_readiness_message": ml_readiness_message,
    "target_candidates": target_candidates}        

@app.route("/")
def welcome():
    return redirect(url_for("upload"))

@app.route("/upload", methods=["GET", "POST"])
def upload():
    report = None
    filename = None
    if request.method == "POST":
        uploaded_file = request.files.get("file")
        if uploaded_file is None or uploaded_file.filename == "":
            return render_template(
                "index.html",
                error="No file selected. Please choose a CSV file."
            )
        if not uploaded_file.filename.lower().endswith('.csv'):
            return render_template(
                "index.html",
                error="Invalid file format. Please upload a CSV file."
            )

        print("Filename:", uploaded_file.filename)

        print(uploaded_file.filename)
        print(request.files)

        UPLOAD_FOLDER = "uploads"
        os.makedirs(UPLOAD_FOLDER, exist_ok=True)
 
        filename = uploaded_file.filename
        session["filename"] = filename
        file_path = os.path.join(UPLOAD_FOLDER, uploaded_file.filename)
       
        session["file_path"] = file_path

        uploaded_file.save(file_path)
        try:
            df = pd.read_csv(file_path, encoding="utf-8-sig")

        except UnicodeDecodeError:
            try:
                df = pd.read_csv(file_path, encoding="cp1252")

            except Exception:
                return render_template(
                    "index.html",
                    error="Unable to read this CSV file. Please check its encoding and format."
                )

        except pd.errors.ParserError:
            return render_template(
                "index.html",
                error="Invalid CSV structure. Please upload a properly formatted CSV file."
            )
        report = generate_dataset_report(df)

    return render_template("index.html",
                            report=report,
                            filename=filename)
    

@app.route("/remove_duplicates", methods = ["POST"])
def remove_duplicates():
    file_path = session.get("file_path")
    
    df = pd.read_csv(file_path)

    df.drop_duplicates(inplace=True)

    df.to_csv(file_path, index=False)

    report = generate_dataset_report(df)

    return render_template("index.html",
                            report = report)

@app.route("/remove_missing_rows", methods = ["POST"])
def remove_missing_rows():
    file_path = session.get("file_path")

    if file_path is None:
        return "Please upload a file first."

    df = pd.read_csv(file_path)

    df.dropna(inplace=True)

    df.to_csv(file_path, index = False)

    report = generate_dataset_report(df)

    return render_template("index.html",
                           report=report)

@app.route("/fill_mean", methods = ["POST"])
def fill_mean():
    file_path = session.get("file_path")
    if file_path is None:
          return "Please upload a file first."
    
    df = pd.read_csv(file_path)

    numeric_df = df.select_dtypes(include="number")
    for column in numeric_df.columns:
         df[column] = df[column].fillna(df[column].mean())

    df.to_csv(file_path, index=False)

    report = generate_dataset_report(df)

    return render_template("index.html",
                            report= report)

@app.route("/fill_median",methods= ["POST"])
def fill_median():
    file_path = session.get("file_path")
    if file_path is None:
          return "Please upload a file first"
     
    df = pd.read_csv(file_path)

    numeric_df = df.select_dtypes(include="number")
    for column in numeric_df.columns:
         df[column] = df[column].fillna(df[column].median())

    df.to_csv(file_path, index=False)

    report = generate_dataset_report(df)

    return render_template("index.html",
                            report=report)

@app.route("/fill_mode", methods = ["POST"])
def fill_mode():
    file_path = session.get("file_path")
    if file_path is None:
          return "Please upload a file first"
     
    df = pd.read_csv(file_path)

    for column in df.columns:
        mode_value = df[column].mode()
        if not mode_value.empty:
            df[column] = df[column].fillna(mode_value[0])

    df.to_csv(file_path, index=False)

    report = generate_dataset_report(df)

    return render_template("index.html",
                            report=report)

@app.route("/show_statistics", methods=["POST"])
def show_statistics():
    file_path = session.get("file_path")

    if file_path is None:
        return "Please upload a file first"

    df = pd.read_csv(file_path)

    numeric_df = df.select_dtypes(include="number")

    mean_values = numeric_df.mean()
    median_values = numeric_df.median()
    mode_values = numeric_df.mode()
    min_values = numeric_df.min()
    max_values = numeric_df.max()
    std_values = numeric_df.std()
    variance_values = numeric_df.var()

    mean_html = mean_values.to_frame(name="Mean").to_html(
        classes="table table-striped table-hover table-bordered"
    )

    median_html = median_values.to_frame(name="Median").to_html(
        classes="table table-striped table-hover table-bordered"
    )

    mode_html = mode_values.to_html(
        classes="table table-striped table-hover table-bordered",
        index=False
    )

    min_html = min_values.to_frame(name="Minimum").to_html(
        classes="table table-striped table-hover table-bordered"
    )

    max_html = max_values.to_frame(name="Maximum").to_html(
        classes="table table-striped table-hover table-bordered"
    )

    std_html = std_values.to_frame(name="Standard Deviation").to_html(
        classes="table table-striped table-hover table-bordered"
    )

    variance_html = variance_values.to_frame(name="Variance").to_html(
        classes="table table-striped table-hover table-bordered"
    )

    report = generate_dataset_report(df)

    filename = os.path.basename(file_path)

    return render_template(
        "index.html",
        report=report,
        filename=filename,
        mean_html=mean_html,
        median_html=median_html,
        mode_html=mode_html,
        min_html=min_html,
        max_html=max_html,
        std_html=std_html,
        variance_html=variance_html
    )

@app.route("/show_histogram", methods=["POST"])
def show_histogram():
    selected_column = request.form.get("column")
    file_path = session.get("file_path")
    if file_path is None:
          return "Please upload a file first"
    
    df = pd.read_csv(file_path)
    report = generate_dataset_report(df)

    if selected_column not in df.columns:
        return render_template(
            "index.html",
            report=report,
            histogram_error="Invalid column selected. Please select a valid column.",
            histogram_image=None
        )

    column_data = pd.to_numeric(df[selected_column], errors="coerce").dropna()

    if column_data.empty:
        return render_template(
            "index.html",
            report=report,
            histogram_error="This column has no valid numerical data for a histogram.",
            histogram_image=None
        )
    plt.figure(figsize=(10,6))
    plt.hist(column_data, bins=20)
    plt.title(f"Histogram of {selected_column}", fontsize=16)
    plt.xlabel(selected_column, fontsize=12)
    plt.ylabel("Frequency", fontsize=12)
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("static/histogram.png")
    plt.close()

    report = generate_dataset_report(df)

    return render_template("index.html",
                            filename=session.get("filename"),
                            report=report,
                            selected_histogram_column=selected_column,
                            histogram_image="histogram.png")

@app.route("/show_boxplot", methods=["POST"])
def show_boxplot():
    selected_column = request.form.get("column")
    file_path = session.get("file_path")
    if file_path is None:
          return "Please upload a file first"
    
    df = pd.read_csv(file_path)
    report = generate_dataset_report(df)

    if selected_column not in df.columns:
        return render_template(
            "index.html",
            report=report,
            box_error="Invalid column selected. Please select a valid column.",
            boxplot_image=None
        )

    column_data = df[selected_column]
    column_data = pd.to_numeric(column_data, errors="coerce").dropna()
    if column_data.empty:
        return render_template(
            "index.html",
            report=report,
            box_error="No valid numeric data available in this column to create a box plot.",
            boxplot_image=None
        )
    plt.figure(figsize=(10,6))
    plt.boxplot(column_data)
    plt.title(f"Box Plot of {selected_column}", fontsize=16)
    plt.ylabel(selected_column, fontsize=12)
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("static/boxplot.png")
    plt.close()

    report = generate_dataset_report(df)

    return render_template("index.html",
                            filename=session.get("filename"),
                            report=report,
                            boxplot_image="boxplot.png",
                            selected_box_column=selected_column)

@app.route("/show_scatter", methods=["POST"])
def show_scatter():
    x_column = request.form.get("x_column")
    y_column = request.form.get("y_column")
    file_path = session.get("file_path")
    if file_path is None:
        return "Please upload a file first"
    
    df = pd.read_csv(file_path)

    report = generate_dataset_report(df)
    if x_column not in df.columns or y_column not in df.columns:
        return render_template(
            "index.html",
            scatter_error="Invalid column selection. Please select valid columns.",
            report=report,
            scatter_image=None,
            histogram_image=None,
            boxplot_image=None
        )

    if not pd.api.types.is_numeric_dtype(df[x_column]) or not pd.api.types.is_numeric_dtype(df[y_column]):
        return render_template(
            "index.html",
            scatter_error="Both X-axis and Y-axis columns must be numeric.",
            report=report,
            scatter_image=None,
            histogram_image=None,
            boxplot_image=None
        )

    plot_data = df[[x_column, y_column]].dropna()
    if plot_data.empty:
        return render_template(
            "index.html",
            report=report,
            scatter_error="No valid data available to create a scatter plot.",
            scatter_image=None
        )

    x_data = plot_data[x_column]
    y_data = plot_data[y_column]

    plt.figure(figsize=(10,6))
    plt.scatter(x_data, y_data)
    plt.title(f"Scatter Plot of {x_column} vs {y_column}", fontsize=16)
    plt.xlabel(x_column, fontsize=12)
    plt.ylabel(y_column, fontsize=12)
    plt.tight_layout()
    plt.savefig("static/scatter.png")
    plt.close()

    return render_template("index.html",
                           filename=session.get("filename"),
                           report = report,
                           selected_scatter_x=x_column,
                           selected_scatter_y=y_column,
                           scatter_image= "scatter.png",
                           histogram_image=None,
                           boxplot_image=None)

@app.route("/show_heatmap", methods=["POST"])
def show_heatmap():
    file_path = session.get("file_path")
    if file_path is None:
        return "Please upload a file first"
    df= pd.read_csv(file_path)

    report = generate_dataset_report(df)
    
    numeric_df =  df.select_dtypes(include="number")
    if numeric_df.empty:
         return render_template("index.html",
                                heatmap_error="Dataset does not contain numeric columns.",
                                report = report,
                                histogram_image=None,
                                boxplot_image=None,
                                scatter_image=None,
                                heatmap_image = None)
    
    correlation_matrix = numeric_df.corr()
    if correlation_matrix.isna().all().all():
        return render_template(
            "index.html",
            report=report,
            heatmap_error="Unable to generate heatmap because no valid correlations were found.",
            heatmap_image=None
        )
    plt.figure(figsize=(10,8))
    sns.heatmap(correlation_matrix, annot=True, cmap="coolwarm")
    plt.tight_layout()
    plt.title("Correlation Heatmap", fontsize=16)
    plt.tight_layout()
    plt.savefig("static/heatmap.png")
    plt.close()

    return render_template("index.html",
                            filename=session.get("filename"),
                            report=report,
                            histogram_image=None,
                            boxplot_image=None,
                            scatter_image=None,
                            heatmap_image = "heatmap.png")

@app.route("/show_barchart",methods=["POST"])
def show_barchart():
    file_path = session.get("file_path")
    if file_path is None:
        return "Please upload a file first"
    df= pd.read_csv(file_path)
    
    report = generate_dataset_report(df)

    selected_column = request.form.get("bar_column")

    if selected_column not in df.columns:
        return render_template(
            "index.html",
            report=report,
            bar_error="Invalid column selected. Please select a valid column.",
            barchart_image=None
        )  
    counts = df[selected_column].dropna().value_counts()
    if counts.empty:
        return render_template(
            "index.html",
            report=report,
            bar_error="No valid data available in this column to create a bar chart.",
            barchart_image=None
        )
    plt.figure(figsize=(10,6))
    plt.bar(counts.index, counts.values)
    plt.title(f"Bar Chart of {selected_column}", fontsize=16)
    plt.xlabel(selected_column, fontsize=12)
    plt.ylabel("Count", fontsize=12)
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig("static/barchart.png")
    plt.close()

    return render_template("index.html",
                            filename=session.get("filename"),
                            report=report,
                            histogram_image=None,
                            boxplot_image=None,
                            scatter_image=None,
                            heatmap_image = None,
                            selected_bar_column=selected_column,
                            barchart_image = "barchart.png")

@app.route("/show_linechart", methods=["POST"])
def show_linechart():
    x_column = request.form.get("x_column")
    y_column = request.form.get("y_column")
    file_path = session.get("file_path")
    if file_path is None:
        return "Please upload a file first"
    
    df = pd.read_csv(file_path)

    report = generate_dataset_report(df)
    if x_column not in df.columns or y_column not in df.columns:
        return render_template(
            "index.html",
            line_error="Invalid column selected. Please select valid columns.",
            report=report,
            histogram_image=None,
            boxplot_image=None,
            scatter_image=None,
            heatmap_image=None,
            barchart_image=None,
            linechart_image=None
        )

    if not pd.api.types.is_numeric_dtype(df[y_column]):
        return render_template(
            "index.html",
            line_error="Please select a numeric column for the Y-axis.",
            report=report,
            histogram_image=None,
            boxplot_image=None,
            scatter_image=None,
            heatmap_image = None,
            barchart_image = None,
            linechart_image = None)

    plot_data = df[[x_column, y_column]].dropna()
    if plot_data.empty:
        return render_template(
            "index.html",
            report=report,
            line_error="No valid data available to create a line chart.",
            linechart_image=None
        )

    try:
        plot_data = plot_data.sort_values(by=x_column)
    except TypeError:
        pass

    x_data = plot_data[x_column]
    y_data = plot_data[y_column]

    plt.figure(figsize=(10,6))
    plt.plot(x_data, y_data, marker='o')
    plt.title(f"Line Chart of {x_column} vs {y_column}", fontsize=16)
    plt.xlabel(x_column, fontsize=12)
    plt.ylabel(y_column, fontsize=12)
    plt.tight_layout()
    plt.savefig("static/linechart.png")
    plt.close()

    return render_template("index.html",
                           filename=session.get("filename"),
                           report=report,
                           selected_x_column=x_column,
                           selected_y_column=y_column,
                           histogram_image=None,
                           boxplot_image=None,
                           scatter_image=None,
                           heatmap_image = None,
                           barchart_image = None,
                           linechart_image = "linechart.png")

@app.route("/show_piechart",methods=["POST"])
def show_piechart():
    file_path = session.get("file_path")
    if file_path is None:
        return "Please upload a file first"
    df= pd.read_csv(file_path)
    
    report = generate_dataset_report(df)

    selected_column = request.form.get("pie_column")

    if selected_column not in df.columns:
        return render_template(
            "index.html",
            report=report,
            pie_error="Invalid column selected. Please select a valid column.",
            piechart_image=None
        )

    if df[selected_column].nunique() > 10:
        return render_template(
            "index.html",
            report=report,
            selected_pie_column=selected_column,
            pie_error="Pie chart is suitable only for columns with 10 or fewer unique values.",
            histogram_image=None,
            boxplot_image=None,
            scatter_image=None,
            heatmap_image=None,
            barchart_image=None,
            linechart_image=None,
            piechart_image=None
        )

    counts = df[selected_column].dropna().value_counts()
    if counts.empty:
        return render_template(
            "index.html",
            report=report,
            selected_pie_column=selected_column,
            pie_error="No valid data available in this column to create a pie chart.",
            piechart_image=None
        )

    plt.figure(figsize=(10,6))
    plt.pie(counts.values, labels=counts.index,  autopct="%1.1f%%")
    plt.title(f"Pie Chart of {selected_column}", fontsize=16)
    plt.axis("equal") 
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig("static/piechart.png")
    plt.close()

    return render_template("index.html",
                            filename=session.get("filename"),
                            report=report,
                            histogram_image=None,
                            boxplot_image=None,
                            scatter_image=None,
                            heatmap_image = None,
                            barchart_image = None,
                            linechart_image = None,
                            selected_pie_column=selected_column,
                            pie_error=None,
                            piechart_image = "piechart.png")

@app.route("/download_csv")
def download_csv():
    file_path = session.get("file_path")
    if file_path is None:
        return "Please upload a file first"

    return send_file(file_path, as_attachment=True)

@app.route("/download_report")
def download_report():

    df = pd.read_csv(session["file_path"])

    report = generate_dataset_report(df)

    report_path = "analysis_report.txt"

    with open(report_path, "w", encoding="utf-8") as file:

        file.write("========== DATASENSE AI REPORT ==========\n\n")

        file.write("----- Dataset Summary -----\n")
        file.write(f"Rows: {report['rows']}\n")
        file.write(f"Columns: {report['columns']}\n")
        file.write(f"Memory Usage: {report['memory_usage']}\n")
        file.write(f"Numeric Columns: {report['numeric_columns']}\n")
        file.write(f"Categorical Columns: {report['categorical_columns']}\n\n")

        file.write("----- Dataset Quality -----\n")
        file.write(f"Quality Score: {report['quality_score']}%\n")
        file.write(f"Missing Status: {report['missing_status']}\n")
        file.write(f"Duplicate Status: {report['duplicate_status']}\n")
        file.write(f"Dataset Health: {report['dataset_health']}\n\n")

        file.write("----- Machine Learning -----\n")
        file.write(f"ML Readiness Score: {report['ml_readiness_score']}%\n")
        file.write(f"{report['ml_readiness_message']}\n")
        file.write(f"Suggested Target Column: {report['target_column']}\n\n")

        file.write("----- Dataset Overview -----\n")
        file.write(f"{report['dataset_overview']}\n\n")

        file.write("----- Recommendations -----\n")
        if report["recommendations"]:
            for recommendation in report["recommendations"]:
                file.write(f"• {recommendation}\n")
        else:
            file.write("No recommendations.\n")

        file.write("\n----- Constant Columns -----\n")
        if report["constant_columns"]:
            for column in report["constant_columns"]:
                file.write(f"• {column}\n")
        else:
            file.write("None\n")

        file.write("\n----- Highly Correlated Columns -----\n")
        if report["highly_correlated"]:
            for pair in report["highly_correlated"]:
                file.write(f"• {pair}\n")
        else:
            file.write("None\n")

        file.write("\n----- Health Issues -----\n")
        if report["health_issues"]:
            for issue in report["health_issues"]:
                file.write(f"• {issue}\n")
        else:
            file.write("No issues detected.\n")

        file.write("\n========================================\n")
        file.write("Generated by DataSense AI\n")

    return send_file(
        report_path,
        as_attachment=True,
        download_name="DataSense_AI_Report.txt"
    )

@app.route("/prepare_ml", methods=["POST"])
def prepare_ml():
    file_path = session.get("file_path")
    df = pd.read_csv(file_path)
    target_column = request.form["target_column"]
    problem_type = request.form["problem_type"]

    filename = os.path.basename(file_path)
    report = generate_dataset_report(df)

    rf_feature_importance = None

    if problem_type == "regression" and not pd.api.types.is_numeric_dtype(df[target_column]):
        return render_template(
            "index.html",
            report=report,
            filename=session.get("filename"),
            target_column=target_column,
            problem_type=problem_type,
            ml_error=f"'{target_column}' must be a numeric column for Linear Regression."
        )
     
    df = df.dropna(subset=[target_column])
    
    X = df.drop(columns=[target_column])
    y = df[target_column]

    input_columns = X.columns.tolist()

    numeric_columns = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_columns = X.select_dtypes(include=["object"]).columns.tolist()

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="mean"))
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("num", numeric_pipeline, numeric_columns),
        ("cat", categorical_pipeline, categorical_columns)
    ])
    
    if problem_type == "classification":
        label_encoder = LabelEncoder()
        y = label_encoder.fit_transform(y)

    X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.2,random_state=42)
    if problem_type == "regression":
        model = LinearRegression()
        pipeline = Pipeline([
            ("preprocessor", preprocessor),
            ("model", model)
        ])
        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)

        mae= mean_absolute_error(y_test, predictions)
        mse = mean_squared_error(y_test, predictions)
        rmse = math.sqrt(mse)
        r2 = r2_score(y_test, predictions)

        rf_model = RandomForestRegressor()
        rf_pipeline = Pipeline([
            ("preprocessor", preprocessor),
            ("model", rf_model)
        ])
        rf_pipeline.fit(X_train, y_train)
        rf_predictions = rf_pipeline.predict(X_test)

        rf_mae= mean_absolute_error(y_test, rf_predictions)
        rf_mse = mean_squared_error(y_test, rf_predictions)
        rf_rmse = math.sqrt(rf_mse)
        rf_r2 = r2_score(y_test, rf_predictions)

        if rf_r2 > r2:
            best_pipeline = rf_pipeline
            best_model_name = "Random Forest"
        else:
            best_pipeline = pipeline
            best_model_name = "Linear Regression"

    elif problem_type == "classification":
        model = LogisticRegression(max_iter=1000)
        pipeline = Pipeline([
            ("preprocessor", preprocessor),
            ("model", model)
        ])
        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)

        cm = confusion_matrix(y_test, predictions)

        accuracy = accuracy_score(y_test, predictions)
        precision = precision_score(y_test, predictions, average="weighted", zero_division=0)
        recall = recall_score(y_test, predictions, average="weighted", zero_division=0)
        f1 = f1_score(y_test, predictions, average="weighted", zero_division=0)

        rf_model = RandomForestClassifier()
        rf_pipeline = Pipeline([
            ("preprocessor", preprocessor),
            ("model", rf_model)
        ])
        rf_pipeline.fit(X_train, y_train) 
        preprocessor_fitted = rf_pipeline.named_steps["preprocessor"]
        rf_model_fitted = rf_pipeline.named_steps["model"]

        importances = rf_model_fitted.feature_importances_

        feature_importance = {}

        # Numeric features
        num_indices = preprocessor_fitted.output_indices_["num"]

        for column, importance in zip(
            numeric_columns,
            importances[num_indices]
        ):
            feature_importance[column] = float(importance)

        # Categorical features
        cat_indices = preprocessor_fitted.output_indices_["cat"]
        cat_importances = importances[cat_indices]

        encoder = (
            preprocessor_fitted
            .named_transformers_["cat"]
            .named_steps["encoder"]
        )

        start = 0

        for column, categories in zip(
            categorical_columns,
            encoder.categories_
        ):
            count = len(categories)

            feature_importance[column] = float(cat_importances[
                start:start + count].sum())

            start += count

        rf_feature_importance = dict(
            sorted(
                feature_importance.items(),
                key=lambda x: x[1],
                reverse=True
            )
        )

        rf_predictions = rf_pipeline.predict(X_test)
        rf_cm = confusion_matrix(y_test, rf_predictions)

        rf_accuracy = accuracy_score(y_test, rf_predictions)
        rf_precision = precision_score(y_test, rf_predictions, average="weighted", zero_division=0)
        rf_recall = recall_score(y_test, rf_predictions, average="weighted", zero_division=0)
        rf_f1 = f1_score(y_test, rf_predictions, average="weighted", zero_division=0)

        if rf_f1 > f1:
            best_pipeline = rf_pipeline
            best_model_name = "Random Forest Classifier"
        else:
            best_pipeline = pipeline
            best_model_name = "Logistic Regression"

    os.makedirs("models", exist_ok=True)
    model_path = os.path.join("models", "best_model.pkl")
    model_data = {
        "pipeline": best_pipeline,
        "input_columns": input_columns,

        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "feature_count": X.shape[1],
        "target_column": target_column,
        "problem_type": problem_type,

        "mae": mae if problem_type == "regression" else None,
        "mse": mse if problem_type == "regression" else None,
        "rmse": rmse if problem_type == "regression" else None,
        "r2": r2 if problem_type == "regression" else None,

        "rf_mae": rf_mae if problem_type == "regression" else None,
        "rf_mse": rf_mse if problem_type == "regression" else None,
        "rf_rmse": rf_rmse if problem_type == "regression" else None,
        "rf_r2": rf_r2 if problem_type == "regression" else None,

        "accuracy": accuracy if problem_type == "classification" else None,
        "precision": precision if problem_type == "classification" else None,
        "recall": recall if problem_type == "classification" else None,
        "f1": f1 if problem_type == "classification" else None,

        "rf_accuracy": rf_accuracy if problem_type == "classification" else None,
        "rf_precision": rf_precision if problem_type == "classification" else None,
        "rf_recall": rf_recall if problem_type == "classification" else None,
        "rf_f1": rf_f1 if problem_type == "classification" else None,

        "cm": cm.tolist() if problem_type == "classification" else None,
        "rf_cm": rf_cm.tolist() if problem_type == "classification" else None,

        "rf_feature_importance": rf_feature_importance,
        "best_model": best_model_name
    }
    joblib.dump(model_data, model_path)

    return render_template(
        "index.html",
        report=report,
        filename=filename,
        ml_ready=True,
        train_rows=len(X_train),
        test_rows=len(X_test),
        feature_count=X.shape[1],
        target_column=target_column,
        problem_type=problem_type,

        mae=mae if problem_type == "regression" else None,
        mse=mse if problem_type == "regression" else None,
        rmse=rmse if problem_type == "regression" else None,
        r2=r2 if problem_type == "regression" else None,
        
        rf_mae=rf_mae if problem_type == "regression" else None,
        rf_mse=rf_mse if problem_type == "regression" else None,
        rf_rmse=rf_rmse if problem_type == "regression" else None,
        rf_r2=rf_r2 if problem_type == "regression" else None,
       
        accuracy=accuracy if problem_type == "classification" else None,
        precision=precision if problem_type == "classification" else None,
        recall=recall if problem_type == "classification" else None,
        f1=f1 if problem_type == "classification" else None,
        rf_feature_importance=rf_feature_importance,
        cm=cm.tolist() if problem_type == "classification" else None,
        rf_cm=rf_cm.tolist() if problem_type == "classification" else None,

        rf_accuracy=rf_accuracy if problem_type == "classification" else None,
        rf_precision=rf_precision if problem_type == "classification" else None,
        rf_recall=rf_recall if problem_type == "classification" else None,
        rf_f1=rf_f1 if problem_type == "classification" else None,
        best_model=best_model_name,
        input_columns=input_columns
    )

@app.route("/predict", methods=["POST"])
def predict():
    model_path = os.path.join("models", "best_model.pkl")
    model_data = joblib.load(model_path)
    pipeline = model_data["pipeline"]
    input_columns = model_data["input_columns"]

    ml_context = {
        "ml_ready": True,
        "train_rows": model_data.get("train_rows"),
        "test_rows": model_data.get("test_rows"),
        "feature_count": model_data.get("feature_count"),
        "target_column": model_data.get("target_column"),
        "problem_type": model_data.get("problem_type"),

        "mae": model_data.get("mae"),
        "mse": model_data.get("mse"),
        "rmse": model_data.get("rmse"),
        "r2": model_data.get("r2"),

        "rf_mae": model_data.get("rf_mae"),
        "rf_mse": model_data.get("rf_mse"),
        "rf_rmse": model_data.get("rf_rmse"),
        "rf_r2": model_data.get("rf_r2"),

        "accuracy": model_data.get("accuracy"),
        "precision": model_data.get("precision"),
        "recall": model_data.get("recall"),
        "f1": model_data.get("f1"),

        "rf_accuracy": model_data.get("rf_accuracy"),
        "rf_precision": model_data.get("rf_precision"),
        "rf_recall": model_data.get("rf_recall"),
        "rf_f1": model_data.get("rf_f1"),

        "cm": model_data.get("cm"),
        "rf_cm": model_data.get("rf_cm"),
        "rf_feature_importance": model_data.get("rf_feature_importance"),
        "best_model": model_data.get("best_model")
    }

    file_path = session.get("file_path")
    df = pd.read_csv(file_path)

    data = request.form.to_dict()
    input_df = pd.DataFrame([data])
    for column in df.select_dtypes(include=["number"]).columns:
        if column in input_df.columns:
            value = input_df[column].iloc[0]

            if value.strip() != "":
                try:
                    float(value)
                except ValueError:
                    return render_template(
                        "index.html",
                        report=generate_dataset_report(df),
                        filename=os.path.basename(file_path),
                        ml_ready=True,
                        input_columns=input_columns,
                        input_data=data,
                        prediction=None,
                        prediction_error=f"'{column}' must contain a numeric value."
                    )

            input_df[column] = pd.to_numeric(
                input_df[column],
                errors="coerce"
            )

    for column in df.select_dtypes(include=["object"]).columns:
        if column in input_df.columns:
            value = input_df[column].iloc[0]

            if value.strip() != "":
                training_values = df[column].dropna().astype(str).str.strip()

                numeric_ratio = pd.to_numeric(
                    training_values,
                    errors="coerce"
                ).notna().mean()

                if numeric_ratio < 0.5:
                    try:
                        float(value)
                        return render_template(
                            "index.html",
                            report=generate_dataset_report(df),
                            filename=os.path.basename(file_path),
                            ml_ready=True,
                            input_columns=input_columns,
                            input_data=data,
                            prediction=None,
                            prediction_error=f"'{column}' must contain a text value."
                        )
                    except ValueError:
                        pass

    report = generate_dataset_report(df)
    filename = os.path.basename(file_path)

    try:
        prediction = pipeline.predict(input_df)
        prediction = prediction[0]
    except Exception as e:
        return render_template(
            "index.html",
            report=report,
            filename=filename,
            ml_ready=True,
            input_columns=input_columns,
            input_data=data,
            prediction=None,
            prediction_error=str(e)
        )

    return render_template(
        "index.html",
        report=report,
        filename=filename,
        input_columns=input_columns,
        input_data=data,
        prediction=prediction,
        **ml_context
    )

if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 5001)),
        debug=True
    )
