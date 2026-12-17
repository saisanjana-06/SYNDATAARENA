#!/usr/bin/env python3
# ============================================================
# SYNData ARENA - STANDALONE OFFLINE APPLICATION
# Exported from Untitled35.ipynb. Run:  python syndata_arena_app.py
# ============================================================
import sys


# ############################################################
# NOTEBOOK CELL 1
# ############################################################

# ============================================================
# SYNData ARENA
# CELL 1: INSTALL REQUIRED LIBRARIES (OFFLINE-SAFE)
# ============================================================
# Packages are installed only when they are missing, so the
# notebook runs without internet once the environment is set up.

import sys
import os
import time
import json
import importlib.util
import subprocess
import warnings

REQUIRED_PACKAGES = {
    "gradio": "gradio",
    "IPython": "ipython",
    "sklearn": "scikit-learn",
    "matplotlib": "matplotlib",
    "seaborn": "seaborn",
    "reportlab": "reportlab",
    "PIL": "pillow",
}

missing_packages = [
    pip_name for module_name, pip_name in REQUIRED_PACKAGES.items()
    if importlib.util.find_spec(module_name) is None
]

if missing_packages:
    print("Installing missing packages:", ", ".join(missing_packages))
    try:
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "-q", *missing_packages]
        )
    except Exception as install_error:
        raise RuntimeError(
            "Missing packages could not be installed (no internet?). "
            f"Install them once while online: {missing_packages}"
        ) from install_error

print("=" * 55)
print("       SYNData ARENA - ENVIRONMENT SETUP")
print("=" * 55)

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import gradio as gr

from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    r2_score,
    mean_absolute_error,
    mean_squared_error
)

warnings.filterwarnings("ignore")

print("Python version:", sys.version.split()[0])
print("Pandas version:", pd.__version__)
print("NumPy version:", np.__version__)
print("Gradio version:", gr.__version__)
print("Scikit-learn version:", __import__("sklearn").__version__)

print("\nAll required libraries imported successfully!")
print("SYNData ARENA environment is READY (offline-capable).")


# ############################################################
# NOTEBOOK CELL 2
# ############################################################

# ============================================================
# CELL 2A: OFFLINE MODE (NO EXTERNAL LLM / API)
# ============================================================

print("SynData Arena runs fully offline.")
print("SynBot uses a local first-order-logic inference engine.")
print("No API key, OpenRouter or internet connection is required for the chatbot.")


# ############################################################
# NOTEBOOK CELL 3
# ############################################################

# ============================================================
# CELL 2B: SYNBOT OFFLINE ENGINE CONFIGURATION
# ============================================================

SYNBOT_ENGINE = (
    "Offline FOL Inference Engine "
    "(unify / forward chaining / backward chaining / resolution)"
)

print("SynBot engine:", SYNBOT_ENGINE)


# ############################################################
# NOTEBOOK CELL 4
# ############################################################

# ============================================================
# SYNData ARENA
# CELL 3: CORE CONFIGURATION AND SESSION MANAGEMENT
# ============================================================

import os
import uuid
from datetime import datetime

# ------------------------------------------------------------
# 1. PROJECT INFORMATION
# ------------------------------------------------------------

PROJECT_NAME = "SynData Arena"

PROJECT_TITLE = (
    "An AI-Powered Synthetic Data Generation "
    "and ML Testing Platform"
)

PROJECT_VERSION = "1.0"

SESSION_ID = str(uuid.uuid4())[:8]

PROJECT_START_TIME = datetime.now()

# ------------------------------------------------------------
# 2. DATASET STORAGE
# ------------------------------------------------------------

original_dataset = None
cleaned_dataset = None
synthetic_dataset = None

current_dataset = None

uploaded_image = None
image_analysis_result = None

# ------------------------------------------------------------
# 3. DATASET ANALYSIS STORAGE
# ------------------------------------------------------------

dataset_analysis_results = {}
synthetic_analysis_results = {}

original_quality_results = {}
synthetic_quality_results = {}

generated_graphs = []

# ------------------------------------------------------------
# 4. MACHINE LEARNING STORAGE
# ------------------------------------------------------------

selected_target_column = None
detected_task_type = None

ml_results_original = {}
ml_results_synthetic = {}

ml_comparison_results = {}
best_model_result = None

# ------------------------------------------------------------
# 5. SYNBOT AI STORAGE
# ------------------------------------------------------------

synbot_chat_history = []

synbot_context = None

# ------------------------------------------------------------
# 6. PDF REPORT STORAGE
# ------------------------------------------------------------

project_activity_log = []

report_data = {}

# ------------------------------------------------------------
# 7. PROJECT DIRECTORIES
# ------------------------------------------------------------

BASE_DIR = (
    "/content/SynData_Arena"
    if os.path.isdir("/content")
    else os.path.join(os.getcwd(), "SynData_Arena")
)

DIRECTORIES = [
    "uploads",
    "images",
    "synthetic_data",
    "graphs",
    "reports",
    "exports"
]

os.makedirs(BASE_DIR, exist_ok=True)

for folder in DIRECTORIES:
    os.makedirs(
        os.path.join(BASE_DIR, folder),
        exist_ok=True
    )

# ------------------------------------------------------------
# 8. ACTIVITY LOGGER
# ------------------------------------------------------------

def log_activity(activity, details=""):

    entry = {
        "time": datetime.now().strftime(
            "%Y-%m-%d %H:%M:%S"
        ),
        "activity": activity,
        "details": details
    }

    project_activity_log.append(entry)

    print("Activity recorded:", activity)


# ------------------------------------------------------------
# 9. PROJECT STATUS
# ------------------------------------------------------------

print("=" * 60)
print("                 SYNData ARENA")
print("=" * 60)

print("\nProject:", PROJECT_TITLE)
print("Version:", PROJECT_VERSION)
print("Session ID:", SESSION_ID)

print("SynBot Engine:", SYNBOT_ENGINE)

print("\nINITIALIZING PROJECT MODULES...")

modules = [
    "CSV Dataset Upload",
    "Image Upload and Analysis",
    "Dataset Analysis",
    "Automatic Graph Generation",
    "Data Cleaning",
    "Synthetic Data Generation",
    "Synthetic Data Quality Evaluation",
    "SynBot AI",
    "Original Dataset ML Testing",
    "Synthetic Dataset ML Testing",
    "PDF Report Generation"
]

for module in modules:
    print("[READY]", module)

# ------------------------------------------------------------
# 10. INITIALIZE PROJECT ACTIVITY
# ------------------------------------------------------------

log_activity(
    "Project Initialization",
    "SynData Arena core configuration completed."
)

print("\nProject directories created successfully.")

print("\n" + "=" * 60)
print("SYNData ARENA CORE SYSTEM: READY")
print("=" * 60)


# ############################################################
# NOTEBOOK CELL 5
# ############################################################

# ============================================================
# SYNData ARENA
# CELL 4: CSV AND IMAGE UPLOAD SYSTEM
# ============================================================

import gradio as gr
import pandas as pd
import numpy as np
import os
from PIL import Image

# ------------------------------------------------------------
# CSV UPLOAD FUNCTION
# ------------------------------------------------------------

def upload_csv(file):

    global original_dataset, current_dataset
    global cleaned_dataset, synthetic_dataset

    if file is None:
        return (
            "Please upload a CSV file.",
            None,
            None
        )

    try:
        file_path = file.name

        if not file_path.lower().endswith(".csv"):
            return (
                "Invalid file. Please upload a CSV file.",
                None,
                None
            )

        df = pd.read_csv(file_path)

        if df.empty:
            return (
                "The uploaded CSV file is empty.",
                None,
                None
            )

        if len(df.columns) == 0:
            return (
                "No columns found in the CSV file.",
                None,
                None
            )

        # Store original dataset
        original_dataset = df.copy()
        current_dataset = df.copy()

        # Reset dependent datasets
        cleaned_dataset = None
        synthetic_dataset = None

        # Save uploaded file
        save_path = os.path.join(
            BASE_DIR,
            "uploads",
            os.path.basename(file_path)
        )

        df.to_csv(save_path, index=False)

        numerical_columns = df.select_dtypes(
            include=np.number
        ).columns.tolist()

        categorical_columns = df.select_dtypes(
            exclude=np.number
        ).columns.tolist()

        missing_values = int(
            df.isnull().sum().sum()
        )

        duplicates = int(
            df.duplicated().sum()
        )

        summary = f"""
CSV UPLOAD SUCCESSFUL

File Name: {os.path.basename(file_path)}

Total Rows: {df.shape[0]}
Total Columns: {df.shape[1]}

Numerical Columns: {len(numerical_columns)}
Categorical Columns: {len(categorical_columns)}

Missing Values: {missing_values}
Duplicate Rows: {duplicates}

Dataset Columns:
{list(df.columns)}

Numerical Columns:
{numerical_columns}

Categorical Columns:
{categorical_columns}

Dataset is ready for analysis.
"""

        log_activity(
            "CSV Upload",
            f"{df.shape[0]} rows and {df.shape[1]} columns"
        )

        return summary, df.head(10), df.dtypes.astype(str).reset_index().rename(
            columns={"index": "Column", 0: "Data Type"}
        )

    except Exception as e:

        return (
            f"CSV upload error: {str(e)}",
            None,
            None
        )


# ------------------------------------------------------------
# IMAGE UPLOAD FUNCTION
# ------------------------------------------------------------

def upload_image_file(file):

    global uploaded_image
    global image_analysis_result

    if file is None:
        return (
            "Please upload an image.",
            None
        )

    try:

        image_path = file.name

        allowed_extensions = (
            ".jpg",
            ".jpeg",
            ".png"
        )

        if not image_path.lower().endswith(
            allowed_extensions
        ):
            return (
                "Invalid image format. Upload JPG, JPEG or PNG.",
                None
            )

        image = Image.open(image_path).convert("RGB")

        uploaded_image = image.copy()
        image_analysis_result = None

        save_path = os.path.join(
            BASE_DIR,
            "images",
            os.path.basename(image_path)
        )

        image.save(save_path)

        width, height = image.size

        summary = f"""
IMAGE UPLOAD SUCCESSFUL

File Name: {os.path.basename(image_path)}

Image Width: {width} pixels
Image Height: {height} pixels

Image Format: RGB

Image is ready for AI analysis.
"""

        log_activity(
            "Image Upload",
            f"Image dimensions: {width} x {height}"
        )

        return summary, image

    except Exception as e:

        return (
            f"Image upload error: {str(e)}",
            None
        )


# ------------------------------------------------------------
# GRADIO UPLOAD INTERFACE
# ------------------------------------------------------------

with gr.Blocks() as upload_interface:

    gr.Markdown("# SynData Arena")
    gr.Markdown(
        "Upload CSV datasets and images for intelligent analysis."
    )

    with gr.Tab("CSV Dataset Upload"):

        csv_input = gr.File(
            label="Upload CSV Dataset",
            file_types=[".csv"],
            type="filepath"
        )

        csv_button = gr.Button(
            "Upload and Process CSV",
            variant="primary"
        )

        csv_status = gr.Textbox(
            label="Dataset Information",
            lines=16
        )

        csv_preview = gr.Dataframe(
            label="Dataset Preview",
            interactive=False
        )

        datatype_preview = gr.Dataframe(
            label="Column Data Types",
            interactive=False
        )

        csv_button.click(
            fn=upload_csv,
            inputs=csv_input,
            outputs=[
                csv_status,
                csv_preview,
                datatype_preview
            ]
        )

    with gr.Tab("Image Upload"):

        image_input = gr.File(
            label="Upload Image",
            file_types=[
                ".jpg",
                ".jpeg",
                ".png"
            ],
            type="filepath"
        )

        image_button = gr.Button(
            "Upload Image",
            variant="primary"
        )

        image_status = gr.Textbox(
            label="Image Information",
            lines=6
        )

        image_preview = gr.Image(
            label="Uploaded Image",
            type="pil"
        )

        image_button.click(
            fn=upload_image_file,
            inputs=image_input,
            outputs=[
                image_status,
                image_preview
            ]
        )


# ------------------------------------------------------------
# LAUNCH INTERFACE
# ------------------------------------------------------------

print("Launching CSV and Image Upload Interface...")

# (Standalone mode: only the integrated app below is launched.)


# ############################################################
# NOTEBOOK CELL 6
# ############################################################

# ============================================================
# SYNData ARENA
# CELL 5: DATASET ANALYSIS + AUTOMATIC DATA CLEANING
# ============================================================

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from IPython.display import display, Image as DisplayImage

warnings.filterwarnings("ignore")

# ------------------------------------------------------------
# 1. GRAPH CONFIGURATION
# ------------------------------------------------------------

sns.set_theme(style="whitegrid", palette="husl")

GRAPH_DIR = os.path.join(BASE_DIR, "graphs")
os.makedirs(GRAPH_DIR, exist_ok=True)

generated_graphs = []

# ------------------------------------------------------------
# 2. DATA QUALITY SCORE
# ------------------------------------------------------------

def calculate_data_quality(df):

    if df is None or df.empty:
        return 0

    total_cells = df.shape[0] * df.shape[1]

    if total_cells == 0:
        return 0

    missing_cells = int(df.isnull().sum().sum())
    duplicate_rows = int(df.duplicated().sum())

    missing_score = (
        1 - missing_cells / total_cells
    ) * 100

    duplicate_score = (
        1 - duplicate_rows / max(len(df), 1)
    ) * 100

    score = (
        0.70 * missing_score
        + 0.30 * duplicate_score
    )

    return round(max(0, min(100, score)), 2)


# ------------------------------------------------------------
# 3. DATASET ANALYSIS ENGINE
# ------------------------------------------------------------

def analyze_dataset(df):

    global dataset_analysis_results
    global generated_graphs

    if df is None or df.empty:
        raise ValueError(
            "Please upload a CSV dataset first."
        )

    df = df.copy()

    numerical_columns = df.select_dtypes(
        include=np.number
    ).columns.tolist()

    categorical_columns = df.select_dtypes(
        exclude=np.number
    ).columns.tolist()

    missing_values = df.isnull().sum()
    duplicate_rows = int(df.duplicated().sum())

    quality_score = calculate_data_quality(df)

    # Dataset overview
    overview = {
        "Rows": len(df),
        "Columns": len(df.columns),
        "Numerical Columns": len(numerical_columns),
        "Categorical Columns": len(categorical_columns),
        "Missing Values": int(missing_values.sum()),
        "Duplicate Rows": duplicate_rows,
        "Data Quality Score": quality_score
    }

    # Statistical summary
    statistics = df.describe(
        include="all"
    ).transpose()

    # Column information
    column_info = pd.DataFrame({
        "Column": df.columns,
        "Data Type": df.dtypes.astype(str).values,
        "Missing Values": missing_values.values,
        "Unique Values": df.nunique(
            dropna=True
        ).values
    })

    # Missing values table
    missing_table = pd.DataFrame({
        "Column": df.columns,
        "Missing Count": missing_values.values,
        "Missing Percentage": (
            missing_values.values / len(df) * 100
        ).round(2)
    })

    # Correlation
    if len(numerical_columns) >= 2:
        correlation = df[
            numerical_columns
        ].corr(numeric_only=True)
    else:
        correlation = pd.DataFrame()

    dataset_analysis_results = {
        "overview": overview,
        "statistics": statistics,
        "column_info": column_info,
        "missing_values": missing_table,
        "correlation": correlation
    }

    # --------------------------------------------------------
    # DISPLAY OVERVIEW
    # --------------------------------------------------------

    print("=" * 65)
    print("             SYNData ARENA - DATASET ANALYSIS")
    print("=" * 65)

    for key, value in overview.items():
        print(f"{key}: {value}")

    print("\nCOLUMN INFORMATION")
    display(column_info)

    print("\nSTATISTICAL SUMMARY")
    display(statistics)

    print("\nMISSING VALUES")
    display(missing_table)

    if not correlation.empty:
        print("\nNUMERICAL CORRELATION")
        display(correlation.round(3))

    # --------------------------------------------------------
    # 4. AUTOMATIC COLORFUL GRAPH GENERATION
    # --------------------------------------------------------

    generated_graphs = []

    def save_graph(fig, filename, explanation):

        path = os.path.join(
            GRAPH_DIR,
            filename
        )

        fig.tight_layout()
        fig.savefig(
            path,
            dpi=150,
            bbox_inches="tight"
        )

        plt.close(fig)

        generated_graphs.append({
            "path": path,
            "explanation": explanation
        })

    # Graph 1: Numerical distribution or categorical frequency
    if numerical_columns:

        col = numerical_columns[0]

        fig, ax = plt.subplots(figsize=(8, 5))

        sns.histplot(
            data=df,
            x=col,
            kde=True,
            color="#3498DB",
            ax=ax
        )

        ax.set_title(
            f"Distribution of {col}",
            fontsize=14,
            fontweight="bold"
        )

        ax.set_xlabel(col)
        ax.set_ylabel("Frequency")

        save_graph(
            fig,
            "distribution.png",
            f"This histogram shows the distribution of {col}. "
            "It helps identify common value ranges, spread and possible skewness."
        )

    elif categorical_columns:

        col = categorical_columns[0]

        counts = (
            df[col]
            .fillna("Missing")
            .astype(str)
            .value_counts()
            .head(10)
        )

        fig, ax = plt.subplots(figsize=(9, 5))

        sns.barplot(
            x=counts.values,
            y=counts.index,
            hue=counts.index,
            palette="viridis",
            legend=False,
            ax=ax
        )

        ax.set_title(
            f"Top Categories in {col}",
            fontsize=14,
            fontweight="bold"
        )

        ax.set_xlabel("Frequency")
        ax.set_ylabel(col)

        save_graph(
            fig,
            "category_distribution.png",
            f"This chart shows the most frequent categories in {col}."
        )

    # Graph 2: Correlation or numerical boxplot or category chart
    if len(numerical_columns) >= 2:

        fig, ax = plt.subplots(figsize=(8, 6))

        sns.heatmap(
            correlation,
            annot=True,
            cmap="coolwarm",
            fmt=".2f",
            linewidths=0.5,
            ax=ax
        )

        ax.set_title(
            "Numerical Feature Correlation Heatmap",
            fontsize=14,
            fontweight="bold"
        )

        save_graph(
            fig,
            "correlation_heatmap.png",
            "The heatmap shows relationships between numerical columns. "
            "Values closer to +1 indicate positive correlation, while values "
            "closer to -1 indicate negative correlation."
        )

    elif numerical_columns:

        col = numerical_columns[0]

        fig, ax = plt.subplots(figsize=(8, 5))

        sns.boxplot(
            data=df,
            y=col,
            color="#9B59B6",
            ax=ax
        )

        ax.set_title(
            f"Box Plot of {col}",
            fontsize=14,
            fontweight="bold"
        )

        save_graph(
            fig,
            "boxplot.png",
            f"The box plot displays the spread of {col}, including its median, "
            "quartiles and potential outliers."
        )

    elif categorical_columns:

        col = categorical_columns[
            min(1, len(categorical_columns) - 1)
        ]

        counts = (
            df[col]
            .fillna("Missing")
            .astype(str)
            .value_counts()
            .head(10)
        )

        fig, ax = plt.subplots(figsize=(8, 5))

        ax.pie(
            counts.values,
            labels=counts.index,
            autopct="%1.1f%%",
            startangle=90
        )

        ax.set_title(
            f"Category Distribution: {col}",
            fontsize=14,
            fontweight="bold"
        )

        save_graph(
            fig,
            "category_pie.png",
            f"This pie chart shows the proportion of the most frequent "
            f"categories in {col}."
        )

    # Graph 3: Missing values
    missing_plot = missing_table.sort_values(
        "Missing Count",
        ascending=False
    )

    fig, ax = plt.subplots(figsize=(9, 5))

    sns.barplot(
        data=missing_plot,
        x="Column",
        y="Missing Count",
        hue="Column",
        palette="mako",
        legend=False,
        ax=ax
    )

    ax.set_title(
        "Missing Values by Column",
        fontsize=14,
        fontweight="bold"
    )

    ax.set_xlabel("Columns")
    ax.set_ylabel("Missing Values")
    ax.tick_params(axis="x", rotation=45)

    save_graph(
        fig,
        "missing_values.png",
        "This graph shows missing values in each column. "
        "Columns with higher counts may require more cleaning."
    )

    # Graph 4: Data type composition
    type_counts = pd.Series({
        "Numerical": len(numerical_columns),
        "Categorical": len(categorical_columns)
    })

    fig, ax = plt.subplots(figsize=(7, 5))

    ax.pie(
        type_counts.values,
        labels=type_counts.index,
        autopct="%1.1f%%",
        startangle=90,
        colors=["#3498DB", "#E67E22"]
    )

    ax.set_title(
        "Dataset Column Type Composition",
        fontsize=14,
        fontweight="bold"
    )

    save_graph(
        fig,
        "column_types.png",
        "This chart displays the proportion of numerical and categorical columns."
    )

    # --------------------------------------------------------
    # DISPLAY GENERATED GRAPHS
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("AUTOMATIC GRAPH GENERATION")
    print("=" * 65)

    for index, graph in enumerate(
        generated_graphs,
        start=1
    ):

        print(f"\nGRAPH {index}")
        display(
            DisplayImage(filename=graph["path"])
        )

        print("Explanation:", graph["explanation"])

    print(
        f"\nTotal graphs generated: {len(generated_graphs)}"
    )

    log_activity(
        "Dataset Analysis",
        f"Analysis completed for {len(df)} rows and {len(df.columns)} columns."
    )

    return dataset_analysis_results


# ------------------------------------------------------------
# 5. AUTOMATIC DATA CLEANING ENGINE
# ------------------------------------------------------------

def clean_dataset(df):

    global cleaned_dataset
    global current_dataset

    if df is None or df.empty:
        raise ValueError(
            "Please upload a dataset before cleaning."
        )

    original_rows = len(df)

    cleaned = df.copy()

    # Replace infinite numerical values with missing values
    cleaned.replace(
        [np.inf, -np.inf],
        np.nan,
        inplace=True
    )

    # Remove duplicate records
    duplicates_removed = int(
        cleaned.duplicated().sum()
    )

    cleaned.drop_duplicates(
        inplace=True
    )

    # Standardize whitespace in text columns
    for col in cleaned.select_dtypes(
        include=["object", "string"]
    ).columns:

        cleaned[col] = cleaned[col].apply(
            lambda value: value.strip()
            if isinstance(value, str)
            else value
        )

        cleaned[col] = cleaned[col].replace(
            r"^\s*$",
            np.nan,
            regex=True
        )

    # Handle missing values
    cleaning_actions = []

    for col in cleaned.columns:

        missing_count = int(
            cleaned[col].isnull().sum()
        )

        if missing_count == 0:
            continue

        if pd.api.types.is_numeric_dtype(
            cleaned[col]
        ):

            fill_value = cleaned[col].median()

            if pd.isna(fill_value):
                fill_value = 0

            cleaned[col] = cleaned[col].fillna(
                fill_value
            )

            action = (
                f"{col}: filled {missing_count} missing numerical "
                "values using the median."
            )

        else:

            mode_values = cleaned[col].mode(
                dropna=True
            )

            if len(mode_values) > 0:
                fill_value = mode_values.iloc[0]
            else:
                fill_value = "Unknown"

            cleaned[col] = cleaned[col].fillna(
                fill_value
            )

            action = (
                f"{col}: filled {missing_count} missing categorical "
                "values using the mode."
            )

        cleaning_actions.append(action)

    # Check for remaining missing values
    remaining_missing = int(
        cleaned.isnull().sum().sum()
    )

    # Store cleaned dataset
    cleaned_dataset = cleaned.copy()
    current_dataset = cleaned.copy()

    cleaned_path = os.path.join(
        BASE_DIR,
        "exports",
        "cleaned_dataset.csv"
    )

    cleaned.to_csv(
        cleaned_path,
        index=False
    )

    cleaning_summary = {
        "Original Rows": original_rows,
        "Cleaned Rows": len(cleaned),
        "Duplicates Removed": duplicates_removed,
        "Remaining Missing Values": remaining_missing,
        "Original Quality Score": calculate_data_quality(df),
        "Cleaned Quality Score": calculate_data_quality(cleaned),
        "Cleaning Actions": cleaning_actions,
        "Download Path": cleaned_path
    }

    report_data["cleaning"] = cleaning_summary

    print("\n" + "=" * 65)
    print("             AUTOMATIC DATA CLEANING")
    print("=" * 65)

    for key, value in cleaning_summary.items():
        if key != "Download Path":
            print(f"\n{key}:\n{value}")

    print("\nCLEANED DATASET PREVIEW")
    display(cleaned.head(10))

    print("\nCleaned dataset saved at:")
    print(cleaned_path)

    log_activity(
        "Data Cleaning",
        f"Removed {duplicates_removed} duplicate rows."
    )

    return cleaned, cleaning_summary


# ------------------------------------------------------------
# 6. RUN ANALYSIS ON UPLOADED DATASET
# ------------------------------------------------------------

if original_dataset is not None:

    print("\nRUNNING ANALYSIS ON UPLOADED DATASET...")

    analysis_results = analyze_dataset(
        original_dataset
    )

    print("\nDATASET ANALYSIS COMPLETED.")

else:

    print(
        "\nNo CSV dataset is currently loaded."
    )

    print(
        "Upload a CSV using the Cell 4 interface, "
        "then run this cell again."
    )


# ------------------------------------------------------------
# 7. FINAL STATUS
# ------------------------------------------------------------

print("\n" + "=" * 65)
print("SYNData ARENA ANALYSIS AND CLEANING ENGINE: READY")
print("=" * 65)


# ############################################################
# NOTEBOOK CELL 7
# ############################################################

# ============================================================
# SYNData ARENA
# CELL 6: SYNTHETIC DATA GENERATION + QUALITY EVALUATION
# ============================================================

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from scipy.stats import wasserstein_distance
from IPython.display import display, Image as DisplayImage

sns.set_theme(style="whitegrid", palette="husl")

# ------------------------------------------------------------
# 1. CONFIGURATION
# ------------------------------------------------------------

SYNTHETIC_DIR = os.path.join(
    BASE_DIR, "synthetic_data"
)

os.makedirs(SYNTHETIC_DIR, exist_ok=True)

SYNTHETIC_RANDOM_STATE = 42

# ------------------------------------------------------------
# 2. COLUMN IDENTIFICATION
# ------------------------------------------------------------

def identify_column_types(df):

    numerical = df.select_dtypes(
        include=np.number
    ).columns.tolist()

    categorical = df.select_dtypes(
        exclude=np.number
    ).columns.tolist()

    id_columns = []

    for col in df.columns:

        name = str(col).lower()

        if (
            name == "id"
            or name.endswith("_id")
            or name.startswith("id_")
            or "identifier" in name
        ):
            id_columns.append(col)

    return numerical, categorical, id_columns


# ------------------------------------------------------------
# 3. SYNTHETIC GENERATION ENGINE
# ------------------------------------------------------------

def generate_synthetic_data(number_of_records=1000):

    global synthetic_dataset

    if cleaned_dataset is None:
        raise ValueError(
            "Please run the data cleaning module first."
        )

    if not 1 <= int(number_of_records) <= 10000:
        raise ValueError(
            "Record count must be between 1 and 10,000."
        )

    df = cleaned_dataset.copy()

    if df.empty:
        raise ValueError(
            "The cleaned dataset is empty."
        )

    n = int(number_of_records)

    rng = np.random.default_rng(
        SYNTHETIC_RANDOM_STATE
    )

    numerical, categorical, id_columns = (
        identify_column_types(df)
    )

    generated = pd.DataFrame(index=range(n))

    # --------------------------------------------------------
    # NUMERICAL FEATURES
    # --------------------------------------------------------

    regular_numerical = [
        col for col in numerical
        if col not in id_columns
    ]

    if regular_numerical:

        numeric_data = df[
            regular_numerical
        ].copy()

        # Remove constant and unusable columns from covariance
        usable_columns = [
            col for col in regular_numerical
            if numeric_data[col].nunique() > 1
        ]

        if usable_columns:

            numeric_matrix = numeric_data[
                usable_columns
            ].astype(float)

            means = numeric_matrix.mean().values

            covariance = numeric_matrix.cov().values

            # Regularization helps with singular covariance matrices
            covariance = (
                covariance
                + np.eye(len(usable_columns)) * 1e-8
            )

            try:

                sampled = rng.multivariate_normal(
                    means,
                    covariance,
                    size=n,
                    check_valid="warn"
                )

                sampled_df = pd.DataFrame(
                    sampled,
                    columns=usable_columns
                )

                for col in usable_columns:

                    original = numeric_data[col]

                    low = original.min()
                    high = original.max()

                    values = sampled_df[col].clip(
                        lower=low,
                        upper=high
                    )

                    if pd.api.types.is_integer_dtype(
                        original.dtype
                    ):
                        values = np.rint(values).astype(int)

                    generated[col] = values

            except Exception:

                for col in usable_columns:

                    original = numeric_data[col]

                    generated[col] = rng.choice(
                        original.values,
                        size=n,
                        replace=True
                    )

        # Constant numerical columns
        for col in regular_numerical:

            if col not in generated.columns:

                generated[col] = df[col].iloc[0]

    # --------------------------------------------------------
    # CATEGORICAL FEATURES
    # --------------------------------------------------------

    for col in categorical:

        if col in id_columns:
            continue

        values = df[col].dropna()

        if values.empty:
            generated[col] = "Unknown"
            continue

        probabilities = (
            values.value_counts(normalize=True)
        )

        generated[col] = rng.choice(
            probabilities.index.to_numpy(),
            size=n,
            p=probabilities.values
        )

    # --------------------------------------------------------
    # ID FEATURES
    # --------------------------------------------------------

    for col in id_columns:

        original = df[col]

        # Numeric IDs
        if pd.api.types.is_numeric_dtype(original):

            start = (
                int(original.max()) + 1
                if original.notna().any()
                else 1
            )

            generated[col] = np.arange(
                start,
                start + n
            )

        else:

            prefix = str(original.dropna().iloc[0])[:4] \
                if original.notna().any() else "SYN"

            generated[col] = [
                f"{prefix}_SYN_{i+1:06d}"
                for i in range(n)
            ]

    # --------------------------------------------------------
    # PRESERVE ORIGINAL COLUMN ORDER
    # --------------------------------------------------------

    generated = generated.reindex(
        columns=df.columns
    )

    # Restore integer types where appropriate
    for col in df.columns:

        if (
            pd.api.types.is_integer_dtype(df[col])
            and col not in id_columns
        ):

            generated[col] = np.rint(
                pd.to_numeric(
                    generated[col],
                    errors="coerce"
                )
            ).astype("Int64")

    # Store result
    synthetic_dataset = generated.copy()

    filename = (
        f"SynData_Arena_Synthetic_{n}_records.csv"
    )

    save_path = os.path.join(
        SYNTHETIC_DIR,
        filename
    )

    generated.to_csv(
        save_path,
        index=False
    )

    report_data["generation"] = {
        "Number of Synthetic Records": n,
        "Source Rows": len(df),
        "Source Columns": len(df.columns),
        "Synthetic File": save_path
    }

    log_activity(
        "Synthetic Data Generation",
        f"Generated {n} synthetic records."
    )

    print("=" * 65)
    print("SYNTHETIC DATA GENERATION SUCCESSFUL")
    print("=" * 65)

    print("Original records:", len(df))
    print("Synthetic records:", len(generated))
    print("Columns preserved:", list(generated.columns))

    print("\nSYNTHETIC DATA PREVIEW")
    display(generated.head(10))

    print("\nSaved file:", save_path)

    return generated, save_path


# ------------------------------------------------------------
# 4. STATISTICAL SIMILARITY EVALUATION
# ------------------------------------------------------------

def evaluate_synthetic_quality(
    original,
    synthetic
):

    if original is None or synthetic is None:
        raise ValueError(
            "Both original and synthetic datasets are required."
        )

    common_columns = [
        col for col in original.columns
        if col in synthetic.columns
    ]

    rows = []

    for col in common_columns:

        original_series = original[col].dropna()
        synthetic_series = synthetic[col].dropna()

        if (
            pd.api.types.is_numeric_dtype(original[col])
            and pd.api.types.is_numeric_dtype(synthetic[col])
        ):

            if (
                len(original_series) > 0
                and len(synthetic_series) > 0
            ):

                distance = wasserstein_distance(
                    original_series.astype(float),
                    synthetic_series.astype(float)
                )

                scale = (
                    original_series.max()
                    - original_series.min()
                )

                similarity = (
                    max(0, 1 - distance / scale) * 100
                    if scale > 0
                    else (
                        100 if distance == 0 else 0
                    )
                )

                rows.append({
                    "Column": col,
                    "Type": "Numerical",
                    "Original Mean": round(
                        original_series.mean(), 3
                    ),
                    "Synthetic Mean": round(
                        synthetic_series.mean(), 3
                    ),
                    "Original Std": round(
                        original_series.std(), 3
                    ),
                    "Synthetic Std": round(
                        synthetic_series.std(), 3
                    ),
                    "Similarity Score (%)": round(
                        similarity, 2
                    )
                })

        else:

            original_dist = (
                original_series.astype(str)
                .value_counts(normalize=True)
            )

            synthetic_dist = (
                synthetic_series.astype(str)
                .value_counts(normalize=True)
            )

            all_categories = (
                set(original_dist.index)
                | set(synthetic_dist.index)
            )

            difference = sum(
                abs(
                    original_dist.get(category, 0)
                    - synthetic_dist.get(category, 0)
                )
                for category in all_categories
            )

            similarity = max(
                0,
                1 - difference / 2
            ) * 100

            rows.append({
                "Column": col,
                "Type": "Categorical",
                "Original Mean": "-",
                "Synthetic Mean": "-",
                "Original Std": "-",
                "Synthetic Std": "-",
                "Similarity Score (%)": round(
                    similarity, 2
                )
            })

    comparison = pd.DataFrame(rows)

    overall_similarity = (
        round(
            comparison["Similarity Score (%)"].mean(),
            2
        )
        if not comparison.empty
        else 0
    )

    quality_results = {
        "Original Quality Score": calculate_data_quality(
            original
        ),
        "Synthetic Quality Score": calculate_data_quality(
            synthetic
        ),
        "Overall Statistical Similarity (%)": overall_similarity,
        "Column Comparison": comparison
    }

    global synthetic_quality_results

    synthetic_quality_results = quality_results

    report_data["synthetic_quality"] = quality_results

    print("\n" + "=" * 65)
    print("SYNTHETIC DATA QUALITY EVALUATION")
    print("=" * 65)

    print(
        "\nOriginal Data Quality:",
        quality_results["Original Quality Score"]
    )

    print(
        "Synthetic Data Quality:",
        quality_results["Synthetic Quality Score"]
    )

    print(
        "Overall Statistical Similarity:",
        overall_similarity,
        "%"
    )

    display(comparison)

    return quality_results


# ------------------------------------------------------------
# 5. ORIGINAL VS SYNTHETIC VISUAL COMPARISON
# ------------------------------------------------------------

def plot_synthetic_comparison(
    original,
    synthetic
):

    if original is None or synthetic is None:
        raise ValueError(
            "Generate synthetic data before plotting."
        )

    numeric_columns = [
        col for col in original.select_dtypes(
            include=np.number
        ).columns
        if col in synthetic.columns
    ]

    comparison_graphs = []

    for col in numeric_columns[:4]:

        fig, ax = plt.subplots(figsize=(8, 5))

        sns.kdeplot(
            original[col].dropna(),
            label="Original",
            fill=True,
            alpha=0.35,
            ax=ax
        )

        sns.kdeplot(
            synthetic[col].dropna(),
            label="Synthetic",
            fill=True,
            alpha=0.35,
            ax=ax
        )

        ax.set_title(
            f"Original vs Synthetic: {col}",
            fontsize=13,
            fontweight="bold"
        )

        ax.set_xlabel(col)
        ax.set_ylabel("Density")
        ax.legend()

        path = os.path.join(
            GRAPH_DIR,
            f"comparison_{col}.png"
        )

        fig.tight_layout()
        fig.savefig(
            path,
            dpi=150,
            bbox_inches="tight"
        )

        plt.close(fig)

        comparison_graphs.append(path)

        print(f"\nComparison graph: {col}")
        display(
            DisplayImage(filename=path)
        )

    log_activity(
        "Synthetic Data Comparison",
        "Original and synthetic distributions compared."
    )

    return comparison_graphs


# ------------------------------------------------------------
# 6. SYNTHETIC GENERATION TEST
# ------------------------------------------------------------

print("=" * 65)
print("SYNData ARENA - SYNTHETIC DATA MODULE")
print("=" * 65)

if cleaned_dataset is None:

    print(
        "\nPlease run the combined Cell 5 first "
        "and ensure a CSV dataset is uploaded."
    )

else:

    print("\nCleaned dataset detected.")
    print("Available records: 1 to 10,000")

    print(
        "\nUse this function to generate synthetic data:"
    )

    print(
        "synthetic_df, synthetic_path = "
        "generate_synthetic_data(500)"
    )


# ------------------------------------------------------------
# 7. FINAL STATUS
# ------------------------------------------------------------

print("\nSYNTHETIC DATA ENGINE: READY")
print("QUALITY EVALUATION ENGINE: READY")
print("ORIGINAL VS SYNTHETIC COMPARISON: READY")


# ------------------------------------------------------------
# 8. AUTOMATIC SYNTHETIC CHART SELECTION (3 CHARTS)
# ------------------------------------------------------------

synthetic_auto_charts = []
synthetic_chart_explanations = []


def _chart_column_roles(df):

    numerical, categorical, id_columns = identify_column_types(df)

    numerical = [
        c for c in numerical
        if c not in id_columns and df[c].nunique(dropna=True) > 1
    ]

    categorical = [
        c for c in categorical
        if c not in id_columns and 1 < df[c].nunique(dropna=True) <= 30
    ]

    # Low-cardinality numeric columns behave like categories
    discrete_numeric = [
        c for c in numerical
        if df[c].nunique(dropna=True) <= 10
    ]

    return numerical, categorical, discrete_numeric


def _save_chart(fig, name):

    safe = "".join(ch if ch.isalnum() or ch in "_-" else "_" for ch in str(name))
    path = os.path.join(GRAPH_DIR, f"synthetic_auto_{safe}.png")

    fig.tight_layout()
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)

    return path


def _chart_histogram(df, col):

    fig, ax = plt.subplots(figsize=(8, 5))

    sns.histplot(
        pd.to_numeric(df[col], errors="coerce").dropna(),
        kde=True, ax=ax, color="#4C72B0"
    )

    ax.set_title(f"Synthetic Distribution of {col}", fontweight="bold")
    ax.set_xlabel(col)
    ax.set_ylabel("Count")

    return _save_chart(fig, f"hist_{col}")


def _chart_bar(df, col):

    counts = df[col].astype(str).value_counts().head(15)

    fig, ax = plt.subplots(figsize=(8, 5))

    sns.barplot(x=counts.values, y=counts.index.astype(str), ax=ax, color="#8172B2")

    ax.set_title(f"Category Frequency of {col} (Synthetic)", fontweight="bold")
    ax.set_xlabel("Count")
    ax.set_ylabel(col)

    return _save_chart(fig, f"bar_{col}")


def _chart_heatmap(df, cols):

    corr = df[cols].apply(pd.to_numeric, errors="coerce").corr()

    size = max(6, min(1 + 0.7 * len(cols), 14))

    fig, ax = plt.subplots(figsize=(size, size * 0.8))

    sns.heatmap(
        corr, annot=len(cols) <= 10, fmt=".2f",
        cmap="coolwarm", vmin=-1, vmax=1, ax=ax
    )

    ax.set_title("Correlation Heatmap (Synthetic Data)", fontweight="bold")

    return _save_chart(fig, "correlation_heatmap")


def _chart_scatter(df, x, y, hue=None):

    fig, ax = plt.subplots(figsize=(8, 5))

    plot_df = df.sample(min(len(df), 2000), random_state=42)

    if hue is not None:
        plot_df[hue] = plot_df[hue].astype(str)

    sns.scatterplot(data=plot_df, x=x, y=y, hue=hue, alpha=0.6, ax=ax)

    ax.set_title(f"{y} vs {x} (Synthetic)", fontweight="bold")

    return _save_chart(fig, f"scatter_{x}_{y}")


def _chart_box(df, num_col, cat_col):

    top = df[cat_col].astype(str).value_counts().head(10).index

    plot_df = df[df[cat_col].astype(str).isin(top)].copy()
    plot_df[cat_col] = plot_df[cat_col].astype(str)

    fig, ax = plt.subplots(figsize=(9, 5))

    sns.boxplot(data=plot_df, x=cat_col, y=num_col, ax=ax, color="#64B5CD")

    ax.set_title(f"{num_col} by {cat_col} (Synthetic)", fontweight="bold")
    ax.tick_params(axis="x", rotation=30)

    return _save_chart(fig, f"box_{num_col}_by_{cat_col}")


def _chart_pie(df, col):

    counts = df[col].astype(str).value_counts()

    if len(counts) > 6:
        counts = pd.concat([
            counts.head(5),
            pd.Series({"Other": counts.iloc[5:].sum()})
        ])

    fig, ax = plt.subplots(figsize=(7, 7))

    ax.pie(counts.values, labels=counts.index, autopct="%1.1f%%", startangle=90)

    ax.set_title(f"Share of {col} (Synthetic)", fontweight="bold")

    return _save_chart(fig, f"pie_{col}")


def _chart_crosstab(df, a, b):

    table = pd.crosstab(df[a].astype(str), df[b].astype(str))
    table = table.loc[
        table.sum(axis=1).sort_values(ascending=False).index[:10],
        table.sum(axis=0).sort_values(ascending=False).index[:10]
    ]

    fig, ax = plt.subplots(figsize=(9, 6))

    sns.heatmap(table, annot=True, fmt="d", cmap="Blues", ax=ax)

    ax.set_title(f"{a} vs {b} Counts (Synthetic)", fontweight="bold")

    return _save_chart(fig, f"crosstab_{a}_{b}")


def _chart_column_overview(df):

    summary = pd.Series(
        {str(c): df[c].nunique(dropna=True) for c in df.columns}
    ).sort_values(ascending=False).head(20)

    fig, ax = plt.subplots(figsize=(8, 5))

    sns.barplot(x=summary.values, y=summary.index, ax=ax, color="#4C9F70")

    ax.set_title("Unique Values per Column (Synthetic)", fontweight="bold")
    ax.set_xlabel("Unique values")

    return _save_chart(fig, "column_overview")


def _chart_dtype_overview(df):

    kinds = df.dtypes.map(
        lambda t: "Numerical" if pd.api.types.is_numeric_dtype(t) else "Categorical"
    ).value_counts()

    fig, ax = plt.subplots(figsize=(6, 6))

    ax.pie(kinds.values, labels=kinds.index, autopct="%1.0f%%", startangle=90)
    ax.set_title("Column Type Composition (Synthetic)", fontweight="bold")

    return _save_chart(fig, "dtype_overview")


def _chart_missing_overview(df):

    completeness = (1 - df.isnull().mean()) * 100

    fig, ax = plt.subplots(figsize=(8, 5))

    sns.barplot(
        x=completeness.values, y=completeness.index.astype(str),
        ax=ax, color="#55A868"
    )

    ax.set_xlim(0, 100)
    ax.set_title("Column Completeness % (Synthetic)", fontweight="bold")

    return _save_chart(fig, "completeness")


def generate_synthetic_auto_charts(synthetic_df=None):
    """Pick and draw 3 meaningful charts based on the synthetic columns."""

    global synthetic_auto_charts, synthetic_chart_explanations

    df = synthetic_df if synthetic_df is not None else synthetic_dataset

    if df is None or len(df) == 0:
        raise ValueError("Generate synthetic data before creating charts.")

    df = df.copy()

    for col in df.columns:
        if str(df[col].dtype) in ("Int64", "Float64", "Int32"):
            df[col] = df[col].astype(float)

    numerical, categorical, discrete_numeric = _chart_column_roles(df)

    continuous = [c for c in numerical if c not in discrete_numeric]
    group_columns = categorical + discrete_numeric

    candidates = []

    # 1. Distribution of the most variable continuous column
    if numerical:

        pool = continuous or numerical

        spread = {
            c: float(df[c].std() / (abs(df[c].mean()) + 1e-9))
            for c in pool
        }

        col = max(spread, key=spread.get)

        candidates.append((
            lambda c=col: _chart_histogram(df, c),
            f"Histogram of '{col}': the numerical column with the highest "
            "relative spread, so its synthetic distribution is the most informative."
        ))

    # 2. Relationships between numerical columns
    if len(numerical) >= 3:

        cols = numerical[:15]

        candidates.append((
            lambda cs=cols: _chart_heatmap(df, cs),
            f"Correlation heatmap of {len(cols)} numerical columns: shows whether "
            "inter-feature relationships were preserved."
        ))

    elif len(numerical) == 2:

        x, y = numerical
        r = abs(df[x].corr(df[y]))
        hue = next((c for c in categorical if df[c].nunique() <= 8), None)

        candidates.append((
            lambda a=x, b=y, h=hue: _chart_scatter(df, a, b, h),
            f"Scatter plot of '{y}' vs '{x}' (|r| = {r:.2f}): shows the "
            "joint relationship of the two numerical columns."
        ))

    # 3. Category frequency
    if categorical:

        cat = min(categorical, key=lambda c: abs(df[c].nunique() - 5))

        candidates.append((
            lambda c=cat: _chart_bar(df, c),
            f"Bar chart of '{cat}': shows the sampled category frequencies "
            "of the main categorical column."
        ))

    # 4. Numeric vs category
    if numerical and group_columns:

        num = (continuous or numerical)[0]
        grp = next((g for g in group_columns if g != num), None)

        if grp is not None:

            candidates.append((
                lambda n=num, g=grp: _chart_box(df, n, g),
                f"Box plot of '{num}' grouped by '{grp}': compares the "
                "numerical spread across groups."
            ))

    # 5. Extra options used when the dataset lacks some column types
    if len(numerical) >= 3:

        corr = df[numerical].corr().abs()
        off_diagonal = ~np.eye(len(numerical), dtype=bool)
        stacked = corr.where(off_diagonal).stack().dropna()

        if not stacked.empty:

            x, y = stacked.idxmax()

            candidates.append((
                lambda a=x, b=y: _chart_scatter(df, a, b),
                f"Scatter plot of '{y}' vs '{x}': the most strongly correlated "
                f"pair (|r| = {stacked.max():.2f})."
            ))

    if len(categorical) >= 2:

        a, b = categorical[0], categorical[1]

        candidates.append((
            lambda x=a, y=b: _chart_crosstab(df, x, y),
            f"Cross-tab heatmap of '{a}' vs '{b}': shows how the two "
            "categorical columns co-occur."
        ))

    if group_columns:

        pie_col = group_columns[-1]

        candidates.append((
            lambda c=pie_col: _chart_pie(df, c),
            f"Pie chart of '{pie_col}': shows each group's share of the synthetic records."
        ))

    if len(numerical) >= 2:

        second = sorted(numerical, key=lambda c: -df[c].std())[1]

        candidates.append((
            lambda c=second: _chart_histogram(df, c),
            f"Histogram of '{second}': a second numerical distribution for comparison."
        ))

    # Fallbacks guarantee exactly three charts
    candidates.extend([
        (lambda: _chart_column_overview(df),
         "Unique-values-per-column chart: summarises the diversity of every column."),
        (lambda: _chart_dtype_overview(df),
         "Column type composition: proportion of numerical vs categorical columns."),
        (lambda: _chart_missing_overview(df),
         "Completeness chart: percentage of non-missing values per column."),
    ])

    paths, explanations = [], []

    for builder, reason in candidates:

        if len(paths) == 3:
            break

        try:
            path = builder()
        except Exception as error:
            print("Chart skipped:", error)
            plt.close("all")
            continue

        if path not in paths:
            paths.append(path)
            explanations.append(reason)

    synthetic_auto_charts = paths
    synthetic_chart_explanations = explanations

    report_data["synthetic_auto_charts"] = {
        "Charts": paths,
        "Reasons": explanations
    }

    log_activity(
        "Synthetic Auto Charts",
        f"{len(paths)} charts generated automatically."
    )

    return paths, explanations


print("AUTOMATIC SYNTHETIC CHARTS (3): READY")


# ############################################################
# NOTEBOOK CELL 8
# ############################################################

# ============================================================
# SYNData ARENA
# CELL 7: AI IMAGE ANALYSIS + SYNTHETIC IMAGE GENERATION
# (OFFLINE-FIRST)
# ============================================================
# Default: 100% offline. Image analysis uses local computer-vision
# statistics, synthetic images use seeded PIL augmentations.
# Optional: if BLIP / SD-Turbo are already in the local Hugging Face
# cache, they are loaded with local_files_only=True (still offline).
# Set USE_LOCAL_AI_MODELS = False to always use the pure offline engine.

import os
import gc
import uuid
import random
import importlib.util
import numpy as np
import pandas as pd

from PIL import Image, ImageOps, ImageEnhance, ImageFilter, ImageStat
from datetime import datetime
from IPython.display import display

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

USE_LOCAL_AI_MODELS = True

TORCH_AVAILABLE = importlib.util.find_spec("torch") is not None
TRANSFORMERS_AVAILABLE = importlib.util.find_spec("transformers") is not None
DIFFUSERS_AVAILABLE = importlib.util.find_spec("diffusers") is not None

if TORCH_AVAILABLE:
    import torch
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
else:
    torch = None
    DEVICE = "cpu"

# ------------------------------------------------------------
# 1. IMAGE STORAGE
# ------------------------------------------------------------

IMAGE_SYNTHETIC_DIR = os.path.join(BASE_DIR, "images", "synthetic")
os.makedirs(IMAGE_SYNTHETIC_DIR, exist_ok=True)

image_generation_pipeline = None
image_caption_processor = None
image_caption_model = None
image_caption_engine = None
image_generation_engine = None

synthetic_image_paths = []
image_dataset_metadata = []

print("=" * 65)
print("SYNData ARENA - IMAGE AI MODULE (OFFLINE-FIRST)")
print("=" * 65)
print("Processing device:", DEVICE)
print("torch:", TORCH_AVAILABLE, "| transformers:", TRANSFORMERS_AVAILABLE,
      "| diffusers:", DIFFUSERS_AVAILABLE)


# ------------------------------------------------------------
# 2. OFFLINE COMPUTER-VISION ANALYSIS
# ------------------------------------------------------------

COLOR_NAMES = {
    "red": (200, 40, 40), "orange": (230, 140, 40), "yellow": (230, 210, 60),
    "green": (60, 160, 70), "teal": (40, 150, 150), "blue": (50, 90, 200),
    "purple": (130, 60, 160), "pink": (230, 130, 170), "brown": (120, 80, 50),
    "black": (20, 20, 20), "gray": (128, 128, 128), "white": (240, 240, 240),
}


def _nearest_color_name(rgb):
    return min(
        COLOR_NAMES,
        key=lambda name: sum((a - b) ** 2 for a, b in zip(rgb, COLOR_NAMES[name]))
    )


def offline_image_features(image):
    image = image.convert("RGB")
    small = image.copy()
    small.thumbnail((256, 256))

    gray = small.convert("L")
    stat = ImageStat.Stat(gray)
    brightness = stat.mean[0]
    contrast = stat.stddev[0]

    edges = gray.filter(ImageFilter.FIND_EDGES)
    edge_density = float(np.mean(np.asarray(edges) > 40))

    arr = np.asarray(small).astype(float)
    rg = arr[..., 0] - arr[..., 1]
    yb = 0.5 * (arr[..., 0] + arr[..., 1]) - arr[..., 2]
    colorfulness = float(
        np.sqrt(rg.std() ** 2 + yb.std() ** 2)
        + 0.3 * np.sqrt(rg.mean() ** 2 + yb.mean() ** 2)
    )

    quantized = small.quantize(colors=5, method=Image.Quantize.MEDIANCUT)
    palette = quantized.getpalette()
    counts = sorted(quantized.getcolors(), reverse=True)
    dominant = []
    for count, idx in counts:
        rgb = tuple(palette[idx * 3: idx * 3 + 3])
        name = _nearest_color_name(rgb)
        if name not in dominant:
            dominant.append(name)
        if len(dominant) == 3:
            break

    width, height = image.size
    ratio = width / height
    orientation = (
        "landscape" if ratio > 1.15 else "portrait" if ratio < 0.87 else "square"
    )

    return {
        "brightness": round(brightness, 2),
        "contrast": round(contrast, 2),
        "edge_density": round(edge_density, 4),
        "colorfulness": round(colorfulness, 2),
        "dominant_colors": dominant,
        "orientation": orientation,
    }


def offline_caption(features):
    tone = (
        "bright" if features["brightness"] > 170
        else "dark" if features["brightness"] < 70 else "moderately lit"
    )
    contrast = (
        "high-contrast" if features["contrast"] > 65
        else "low-contrast" if features["contrast"] < 30 else "balanced"
    )
    detail = (
        "highly detailed, textured" if features["edge_density"] > 0.18
        else "smooth, simple" if features["edge_density"] < 0.05
        else "moderately detailed"
    )
    vivid = (
        "vivid" if features["colorfulness"] > 60
        else "muted" if features["colorfulness"] < 20 else "natural"
    )
    colors = " and ".join(features["dominant_colors"][:2]) or "mixed"
    return (
        f"a {tone}, {contrast} {features['orientation']} image with {vivid} "
        f"{colors} tones and {detail} content"
    )


# ------------------------------------------------------------
# 3. OPTIONAL LOCAL (CACHED) AI MODELS - NEVER DOWNLOAD
# ------------------------------------------------------------

def load_image_caption_model():
    global image_caption_processor, image_caption_model, image_caption_engine

    if image_caption_engine is not None:
        return image_caption_engine

    image_caption_engine = "offline-cv"

    if USE_LOCAL_AI_MODELS and TORCH_AVAILABLE and TRANSFORMERS_AVAILABLE:
        try:
            from transformers import BlipProcessor, BlipForConditionalGeneration
            name = "Salesforce/blip-image-captioning-base"
            image_caption_processor = BlipProcessor.from_pretrained(
                name, local_files_only=True
            )
            image_caption_model = BlipForConditionalGeneration.from_pretrained(
                name, local_files_only=True
            ).to("cpu").eval()
            image_caption_engine = "blip-local"
        except Exception:
            image_caption_processor = None
            image_caption_model = None

    print("Image analysis engine:", image_caption_engine)
    return image_caption_engine


def load_image_generation_model():
    global image_generation_pipeline, image_generation_engine

    if image_generation_engine is not None:
        return image_generation_engine

    image_generation_engine = "offline-augmentation"

    if USE_LOCAL_AI_MODELS and TORCH_AVAILABLE and DIFFUSERS_AVAILABLE:
        try:
            from diffusers import AutoPipelineForImage2Image
            dtype = torch.float16 if DEVICE == "cuda" else torch.float32
            image_generation_pipeline = AutoPipelineForImage2Image.from_pretrained(
                "stabilityai/sd-turbo",
                torch_dtype=dtype,
                local_files_only=True
            ).to(DEVICE)
            image_generation_pipeline.enable_attention_slicing()
            image_generation_engine = "sd-turbo-local"
        except Exception:
            image_generation_pipeline = None
            gc.collect()

    print("Image generation engine:", image_generation_engine)
    return image_generation_engine


# ------------------------------------------------------------
# 4. IMAGE ANALYSIS
# ------------------------------------------------------------

def analyze_uploaded_image():
    global image_analysis_result

    if uploaded_image is None:
        raise ValueError("Please upload an image using Cell 4 first.")

    image = uploaded_image.convert("RGB")
    features = offline_image_features(image)
    engine = load_image_caption_model()

    if engine == "blip-local":
        inputs = image_caption_processor(images=image, return_tensors="pt")
        with torch.inference_mode():
            output = image_caption_model.generate(**inputs, max_new_tokens=60)
        caption = image_caption_processor.decode(output[0], skip_special_tokens=True)
    else:
        caption = offline_caption(features)

    image_analysis_result = {
        "caption": caption,
        "engine": engine,
        "width": image.width,
        "height": image.height,
        "format": "RGB",
        **features,
        "analysis_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }

    report_data["image_analysis"] = image_analysis_result

    print("\n" + "=" * 65)
    print("AI IMAGE ANALYSIS RESULTS")
    print("=" * 65)
    for key, value in image_analysis_result.items():
        print(f"{key}: {value}")

    display(image)
    log_activity("Image Analysis", caption)
    return image_analysis_result


# ------------------------------------------------------------
# 5. OFFLINE SYNTHETIC IMAGE GENERATOR
# ------------------------------------------------------------

def offline_augment(image, seed, strength):
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)
    img = image.copy()
    width, height = img.size

    crop = 1.0 - 0.35 * strength * rng.random()
    cw, ch = int(width * crop), int(height * crop)
    left = rng.randint(0, width - cw)
    top = rng.randint(0, height - ch)
    img = img.crop((left, top, left + cw, top + ch)).resize(
        (width, height), Image.Resampling.LANCZOS
    )

    if rng.random() < 0.5:
        img = ImageOps.mirror(img)

    angle = rng.uniform(-25, 25) * strength
    img = img.rotate(angle, resample=Image.Resampling.BICUBIC, expand=False,
                     fillcolor=tuple(int(v) for v in ImageStat.Stat(img).mean[:3]))

    img = ImageEnhance.Brightness(img).enhance(1 + rng.uniform(-0.4, 0.4) * strength)
    img = ImageEnhance.Contrast(img).enhance(1 + rng.uniform(-0.4, 0.4) * strength)
    img = ImageEnhance.Color(img).enhance(1 + rng.uniform(-0.6, 0.6) * strength)
    img = ImageEnhance.Sharpness(img).enhance(1 + rng.uniform(-0.8, 0.8) * strength)

    arr = np.asarray(img).astype(np.float32)
    hue_shift = np_rng.uniform(-20, 20, size=3) * strength
    noise = np_rng.normal(0, 12 * strength, size=arr.shape)
    arr = np.clip(arr + hue_shift + noise, 0, 255).astype(np.uint8)
    img = Image.fromarray(arr)

    if rng.random() < 0.3 * strength:
        img = img.filter(ImageFilter.GaussianBlur(radius=0.8 * strength))

    return img


def generate_synthetic_images(number_of_images=3, prompt=None, variation_strength=0.55):
    global synthetic_image_paths, image_dataset_metadata

    if uploaded_image is None:
        raise ValueError("Please upload an image first.")

    number_of_images = int(number_of_images)
    if number_of_images < 1:
        raise ValueError("Enter at least 1 image.")

    variation_strength = float(variation_strength)
    if not 0.2 <= variation_strength <= 0.8:
        raise ValueError("Variation strength must be between 0.2 and 0.8.")

    engine = load_image_generation_model()
    os.makedirs(IMAGE_SYNTHETIC_DIR, exist_ok=True)

    source_image = ImageOps.fit(uploaded_image.convert("RGB"), (512, 512),
                                method=Image.Resampling.LANCZOS)

    if not prompt or not str(prompt).strip():
        prompt = (
            "A realistic, high-quality photograph of the same subject shown in "
            "the reference image, natural lighting, detailed textures, realistic colors"
        )

    model_label = (
        "stabilityai/sd-turbo (local cache)" if engine == "sd-turbo-local"
        else "Offline PIL augmentation engine"
    )

    new_paths, new_metadata, generated_batch = [], [], []
    print(f"Starting generation of {number_of_images} images with {model_label}...")

    for index in range(number_of_images):
        seed = 1000 + len(image_dataset_metadata) + index

        if engine == "sd-turbo-local":
            generator = torch.Generator(device=DEVICE).manual_seed(seed)
            with torch.inference_mode():
                result = image_generation_pipeline(
                    prompt=prompt, image=source_image, strength=variation_strength,
                    num_inference_steps=4, guidance_scale=0.0, generator=generator
                )
            generated_image = result.images[0].convert("RGB")
        else:
            generated_image = offline_augment(source_image, seed, variation_strength)

        filename = f"synthetic_image_{uuid.uuid4().hex[:12]}.png"
        image_path = os.path.join(IMAGE_SYNTHETIC_DIR, filename)
        generated_image.save(image_path, format="PNG")

        new_paths.append(image_path)
        generated_batch.append(generated_image)
        new_metadata.append({
            "filename": filename,
            "source_image": "uploaded_image",
            "prompt": prompt,
            "model": model_label,
            "variation_strength": variation_strength,
            "seed": seed,
            "width": generated_image.width,
            "height": generated_image.height,
            "generation_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        })
        print(f"Generated {index + 1}/{number_of_images}")

    synthetic_image_paths.extend(new_paths)
    image_dataset_metadata.extend(new_metadata)

    metadata_path = os.path.join(IMAGE_SYNTHETIC_DIR, "image_metadata.csv")
    pd.DataFrame(image_dataset_metadata).to_csv(metadata_path, index=False)

    report_data["synthetic_images"] = image_dataset_metadata
    log_activity("Synthetic Image Generation",
                 f"Generated {number_of_images} images ({model_label})")

    for index, generated_image in enumerate(generated_batch, start=1):
        print(f"\nGenerated Image {index}")
        display(generated_image)

    print("\nSynthetic image generation completed!")
    print("Images generated:", len(new_paths))
    print("Metadata:", metadata_path)
    return new_paths, metadata_path


# ------------------------------------------------------------
# 6. IMAGE DATASET SUMMARY / FILES
# ------------------------------------------------------------

def image_dataset_summary():
    if not synthetic_image_paths:
        print("No synthetic images generated yet.")
        return None
    summary = pd.DataFrame(image_dataset_metadata)
    print("\nSYNTHETIC IMAGE DATASET SUMMARY")
    print("=" * 65)
    print("Total Generated Images:", len(summary))
    display(summary)
    return summary


def get_synthetic_image_files():
    if not synthetic_image_paths:
        raise ValueError("Generate synthetic images before downloading.")
    return synthetic_image_paths


print("\nIMAGE ANALYSIS ENGINE: READY (offline)")
print("SYNTHETIC IMAGE GENERATION ENGINE: READY (offline, no image-count limit)")
print("Functions: analyze_uploaded_image(), generate_synthetic_images(n), "
      "image_dataset_summary(), get_synthetic_image_files()")


# ############################################################
# NOTEBOOK CELL 9
# ############################################################

# ============================================================
# CELL 7A: TEST IMAGE ANALYSIS AND SYNTHETIC IMAGE GENERATION
# ============================================================

if uploaded_image is None:
    print("Please upload an image using the Cell 4 upload interface.")
else:
    print("\n1. IMAGE ANALYSIS")
    image_results = analyze_uploaded_image()

    print("\n2. SYNTHETIC IMAGE GENERATION")
    generated_paths, metadata_path = generate_synthetic_images(number_of_images=3)

    print("\nGenerated image files:")
    for path in generated_paths:
        print(path)
    print("\nMetadata file:", metadata_path)

    print("\n3. IMAGE DATASET SUMMARY")
    image_dataset_summary()


# ############################################################
# NOTEBOOK CELL 10
# ############################################################

# ============================================================
# CELL 8: SYNData ARENA - MACHINE LEARNING TESTING ENGINE
# Four ML models | Classification | Regression
# Original vs Synthetic Dataset Comparison (TSTR)
# ============================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer

from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    r2_score,
    mean_absolute_error,
    mean_squared_error
)

import warnings
warnings.filterwarnings("ignore")

# ------------------------------------------------------------
# 1. GLOBAL RESULTS
# ------------------------------------------------------------

ml_results_original = {}
ml_results_synthetic = {}
ml_comparison_results = {}
best_model_result = None
ml_comparison_table = None
ml_comparison_graph = None

# ------------------------------------------------------------
# 2. AUTOMATIC TASK DETECTION
# ------------------------------------------------------------

def detect_ml_task(target_series):

    if (
        pd.api.types.is_object_dtype(target_series)
        or pd.api.types.is_bool_dtype(target_series)
        or pd.api.types.is_categorical_dtype(target_series)
    ):
        return "classification"

    unique_count = target_series.nunique()
    total_count = len(target_series)

    if unique_count <= min(15, max(2, int(total_count * 0.05))):
        return "classification"

    return "regression"


# ------------------------------------------------------------
# 3. DATA PREPROCESSING
# ------------------------------------------------------------

def prepare_ml_data(df, target_column):

    if df is None or df.empty:
        raise ValueError("Dataset is empty.")

    if target_column not in df.columns:
        raise ValueError(
            f"Target column '{target_column}' was not found."
        )

    data = df.copy()

    data = data.replace([np.inf, -np.inf], np.nan)
    data = data.dropna(subset=[target_column])

    if len(data) < 10:
        raise ValueError(
            "At least 10 valid rows are required for ML testing."
        )

    X = data.drop(columns=[target_column])
    y = data[target_column]

    if X.shape[1] == 0:
        raise ValueError("No feature columns available.")

    # Remove completely empty feature columns
    X = X.dropna(axis=1, how="all")

    if X.shape[1] == 0:
        raise ValueError("No usable feature columns available.")

    # Convert datetime columns into numeric timestamps
    for column in X.columns:
        if pd.api.types.is_datetime64_any_dtype(X[column]):
            X[column] = (
                pd.to_datetime(X[column]).astype("int64") / 10**9
            )

    # Identify numerical and categorical columns
    numerical_columns = X.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_columns = [
        col for col in X.columns
        if col not in numerical_columns
    ]

    numerical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    transformers = []

    if numerical_columns:
        transformers.append(
            ("numerical", numerical_pipeline, numerical_columns)
        )

    if categorical_columns:
        transformers.append(
            ("categorical", categorical_pipeline, categorical_columns)
        )

    preprocessor = ColumnTransformer(
        transformers=transformers,
        remainder="drop"
    )

    return X, y, preprocessor


# ------------------------------------------------------------
# 4. FOUR CLASSIFICATION MODELS
# ------------------------------------------------------------

def get_classification_models():

    return {
        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            random_state=42,
            n_jobs=-1
        ),

        "Logistic Regression": LogisticRegression(
            max_iter=2000,
            random_state=42
        ),

        "Decision Tree": DecisionTreeClassifier(
            random_state=42
        ),

        "KNN": KNeighborsClassifier(
            n_neighbors=5,
            n_jobs=-1
        )
    }


# ------------------------------------------------------------
# 5. FOUR REGRESSION MODELS
# ------------------------------------------------------------

def get_regression_models():

    return {
        "Random Forest": RandomForestRegressor(
            n_estimators=100,
            random_state=42,
            n_jobs=-1
        ),

        "Linear Regression": LinearRegression(),

        "Decision Tree": DecisionTreeRegressor(
            random_state=42
        ),

        "KNN": KNeighborsRegressor(
            n_neighbors=5,
            n_jobs=-1
        )
    }


# ------------------------------------------------------------
# 6. MODEL EVALUATION
# ------------------------------------------------------------

def evaluate_ml_models(
    X_train,
    y_train,
    X_test,
    y_test,
    preprocessor,
    task_type
):

    if task_type == "classification":
        models = get_classification_models()
    else:
        models = get_regression_models()

    results = {}
    fitted_models = {}

    for model_name, model in models.items():

        print(f"Training: {model_name}")

        try:
            pipeline = Pipeline([
                ("preprocessor", preprocessor),
                ("model", model)
            ])

            pipeline.fit(X_train, y_train)
            predictions = pipeline.predict(X_test)

            if task_type == "classification":

                scores = {
                    "Accuracy": accuracy_score(
                        y_test, predictions
                    ),
                    "Precision": precision_score(
                        y_test,
                        predictions,
                        average="weighted",
                        zero_division=0
                    ),
                    "Recall": recall_score(
                        y_test,
                        predictions,
                        average="weighted",
                        zero_division=0
                    ),
                    "F1 Score": f1_score(
                        y_test,
                        predictions,
                        average="weighted",
                        zero_division=0
                    )
                }

            else:

                mse = mean_squared_error(
                    y_test, predictions
                )

                scores = {
                    "R2 Score": (
                        r2_score(y_test, predictions)
                        if len(y_test) >= 2 else np.nan
                    ),
                    "MAE": mean_absolute_error(
                        y_test, predictions
                    ),
                    "MSE": mse,
                    "RMSE": np.sqrt(mse)
                }

            results[model_name] = scores
            fitted_models[model_name] = pipeline

            print("Completed:", model_name)

        except Exception as error:
            print(
                f"Could not train {model_name}: {error}"
            )

            results[model_name] = {
                "Error": str(error)
            }

    return results, fitted_models


# ------------------------------------------------------------
# 7. COMPLETE ORIGINAL VS SYNTHETIC ML TESTING
# ------------------------------------------------------------

def run_ml_testing(
    target_column,
    task_type="auto",
    test_size=0.20,
    random_state=42
):

    global ml_results_original
    global ml_results_synthetic
    global ml_comparison_results
    global best_model_result
    global ml_comparison_table
    global selected_target_column
    global detected_task_type

    # Use cleaned real data and generated synthetic data
    real_df = cleaned_dataset
    synthetic_df = synthetic_dataset

    if real_df is None:
        raise ValueError(
            "Please upload and clean a CSV dataset first."
        )

    if synthetic_df is None:
        raise ValueError(
            "Please generate synthetic CSV data using Cell 6 first."
        )

    if not 0.1 <= test_size <= 0.4:
        raise ValueError("Test size must be between 0.1 and 0.4.")

    selected_target_column = target_column

    # Determine task type
    if task_type == "auto":
        task_type = detect_ml_task(real_df[target_column])

    if task_type not in ["classification", "regression"]:
        raise ValueError(
            "Task type must be classification, regression or auto."
        )

    detected_task_type = task_type

    print("=" * 65)
    print("SYNDATA ARENA - MACHINE LEARNING TESTING")
    print("=" * 65)
    print("Target column:", target_column)
    print("Detected task:", task_type.upper())

    # Prepare real data
    X_real, y_real, preprocessor = prepare_ml_data(
        real_df, target_column
    )

    # Prepare synthetic data and align columns
    synthetic_aligned = synthetic_df.reindex(
        columns=real_df.columns
    )

    X_synthetic, y_synthetic, _ = prepare_ml_data(
        synthetic_aligned, target_column
    )

    # Ensure matching feature columns
    X_synthetic = X_synthetic.reindex(
        columns=X_real.columns
    )

    # Classification checks
    if task_type == "classification":

        if y_real.nunique() < 2:
            raise ValueError(
                "Classification requires at least two target classes."
            )

        if y_synthetic.nunique() < 2:
            raise ValueError(
                "Synthetic data must contain at least two target classes."
            )

        if not set(y_synthetic.unique()).issubset(
            set(y_real.unique())
        ):
            raise ValueError(
                "Synthetic target contains classes not present in real data."
            )

        stratify_values = (
            y_real
            if y_real.value_counts().min() >= 2
            else None
        )

    else:

        if not pd.api.types.is_numeric_dtype(y_real):
            raise ValueError(
                "Regression target must be numeric."
            )

        y_real = pd.to_numeric(y_real, errors="coerce")
        y_synthetic = pd.to_numeric(
            y_synthetic, errors="coerce"
        )

        valid_real = y_real.notna()
        X_real = X_real.loc[valid_real]
        y_real = y_real.loc[valid_real]

        valid_synthetic = y_synthetic.notna()
        X_synthetic = X_synthetic.loc[valid_synthetic]
        y_synthetic = y_synthetic.loc[valid_synthetic]

        stratify_values = None

    if len(X_real) < 10 or len(X_synthetic) < 2:
        raise ValueError(
            "Not enough valid records for model training."
        )

    # Split REAL dataset: same real test set for both experiments
    X_train_real, X_test_real, y_train_real, y_test_real = (
        train_test_split(
            X_real,
            y_real,
            test_size=test_size,
            random_state=random_state,
            stratify=stratify_values
        )
    )

    print("\nREAL DATA MODEL TESTING")
    print("-" * 50)

    ml_results_original, original_fitted = evaluate_ml_models(
        X_train_real,
        y_train_real,
        X_test_real,
        y_test_real,
        preprocessor,
        task_type
    )

    print("\nSYNTHETIC DATA MODEL TESTING")
    print("-" * 50)

    # Train on synthetic data, test on the same held-out real data
    ml_results_synthetic, synthetic_fitted = evaluate_ml_models(
        X_synthetic,
        y_synthetic,
        X_test_real,
        y_test_real,
        preprocessor,
        task_type
    )

    ml_comparison_results = {
        "task_type": task_type,
        "target": target_column,
        "original": ml_results_original,
        "synthetic": ml_results_synthetic,
        "real_test_rows": len(X_test_real),
        "original_training_rows": len(X_train_real),
        "synthetic_training_rows": len(X_synthetic)
    }

    # --------------------------------------------------------
    # 8. CREATE COMPARISON TABLE
    # --------------------------------------------------------

    rows = []

    for model_name in ml_results_original:

        original_scores = ml_results_original[model_name]
        synthetic_scores = ml_results_synthetic.get(
            model_name, {}
        )

        row = {
            "Model": model_name,
            "Original Data": "Success" if "Error" not in original_scores else "Failed",
            "Synthetic Data": "Success" if "Error" not in synthetic_scores else "Failed"
        }

        for metric, value in original_scores.items():
            if metric != "Error":
                row[f"Original {metric}"] = value

        for metric, value in synthetic_scores.items():
            if metric != "Error":
                row[f"Synthetic {metric}"] = value

        rows.append(row)

    ml_comparison_table = pd.DataFrame(rows)

    print("\n" + "=" * 65)
    print("MODEL PERFORMANCE COMPARISON")
    print("=" * 65)

    display(ml_comparison_table.round(4))

    # --------------------------------------------------------
    # 9. BEST MODEL RECOMMENDATION
    # --------------------------------------------------------

    primary_metric = (
        "Accuracy"
        if task_type == "classification"
        else "R2 Score"
    )

    successful_models = {
        name: scores
        for name, scores in ml_results_original.items()
        if primary_metric in scores
        and np.isfinite(scores[primary_metric])
    }

    if successful_models:

        best_name = max(
            successful_models,
            key=lambda name: successful_models[name][primary_metric]
        )

        best_model_result = {
            "model": best_name,
            "metric": primary_metric,
            "score": successful_models[best_name][primary_metric],
            "task_type": task_type
        }

        print("\nBEST MODEL ON REAL TRAINING DATA")
        print("Model:", best_name)
        print("Metric:", primary_metric)
        print("Score:", round(best_model_result["score"], 4))

    else:
        best_model_result = None
        print("\nNo model completed successfully for recommendation.")

    # --------------------------------------------------------
    # 10. PERFORMANCE COMPARISON GRAPH
    # --------------------------------------------------------

    graph_rows = []

    for model_name in ml_results_original:

        original_score = ml_results_original[model_name].get(
            primary_metric, np.nan
        )

        synthetic_score = ml_results_synthetic.get(
            model_name, {}
        ).get(primary_metric, np.nan)

        graph_rows.append({
            "Model": model_name,
            "Original Data": original_score,
            "Synthetic Data": synthetic_score
        })

    graph_df = pd.DataFrame(graph_rows).set_index("Model")

    ax = graph_df.plot(
        kind="bar",
        figsize=(11, 6),
        color=["#2878B5", "#F39C35"],
        edgecolor="black"
    )

    ax.set_title(
        f"Original vs Synthetic ML Performance ({primary_metric})"
    )
    ax.set_ylabel(primary_metric)
    ax.set_xlabel("Machine Learning Models")
    ax.legend(title="Training Dataset")
    ax.grid(axis="y", alpha=0.25)

    plt.xticks(rotation=20)
    plt.tight_layout()

    graph_path = os.path.join(
        BASE_DIR,
        "graphs",
        "ml_model_comparison.png"
    )

    plt.savefig(graph_path, dpi=200)
    plt.show()

    ml_comparison_graph = graph_path

    # Save results for PDF report
    report_data["ml_testing"] = ml_comparison_results
    report_data["ml_comparison_table"] = (
        ml_comparison_table.to_dict(orient="records")
    )
    report_data["best_model"] = best_model_result
    report_data["ml_graph"] = graph_path

    log_activity(
        "Machine Learning Testing",
        f"{task_type} | Target: {target_column}"
    )

    print("\nML TESTING COMPLETED")
    print("Comparison graph saved:", graph_path)

    return ml_comparison_table, graph_path


# ------------------------------------------------------------
# 11. MODULE READY
# ------------------------------------------------------------

print("=" * 65)
print("SYNData ARENA - ML TESTING ENGINE READY")
print("=" * 65)

print("Classification models:")
print("1. Random Forest")
print("2. Logistic Regression")
print("3. Decision Tree")
print("4. K-Nearest Neighbors")

print("\nRegression models:")
print("1. Random Forest")
print("2. Linear Regression")
print("3. Decision Tree")
print("4. K-Nearest Neighbors")

print("\nFeatures:")
print("- Automatic classification/regression detection")
print("- Original data model testing")
print("- Synthetic data model testing (TSTR)")
print("- Accuracy, Precision, Recall, F1")
print("- R2, MAE, MSE, RMSE")
print("- Model comparison graph")
print("- Best model recommendation")
print("- PDF report integration")

print("\nAvailable function:")
print("run_ml_testing(target_column, task_type='auto')")


# ############################################################
# NOTEBOOK CELL 11
# ############################################################

# ============================================================
# CELL 9: SYNBOT AI - OFFLINE KNOWLEDGE-BASED CHATBOT
# First-order logic KB + unify / forward / backward chaining
# + resolution refutation + TF-IDF intent recognition
# + dialogue management. No external APIs. Works offline.
# ============================================================

import re
import itertools
import numpy as np
import pandas as pd
import gradio as gr
from datetime import datetime
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

if "synbot_chat_history" not in globals():
    synbot_chat_history = []

# ------------------------------------------------------------
# 1. FIRST-ORDER LOGIC CORE
#    Atom  = tuple (predicate, arg1, arg2, ...)
#    Variable = string starting with "?"  (e.g. "?m")
# ------------------------------------------------------------

def is_variable(term):
    return isinstance(term, str) and term.startswith("?")


def substitute(term, theta):
    if is_variable(term):
        return substitute(theta[term], theta) if term in theta else term
    if isinstance(term, tuple):
        return tuple(substitute(t, theta) for t in term)
    return term


def _occurs(var, term, theta):
    if var == term:
        return True
    if is_variable(term) and term in theta:
        return _occurs(var, theta[term], theta)
    if isinstance(term, tuple):
        return any(_occurs(var, t, theta) for t in term)
    return False


def _unify_var(var, term, theta):
    if var in theta:
        return _unify(theta[var], term, theta)
    if is_variable(term) and term in theta:
        return _unify(var, theta[term], theta)
    if _occurs(var, term, theta):
        return None
    new_theta = dict(theta)
    new_theta[var] = term
    return new_theta


def _unify(x, y, theta):
    if theta is None:
        return None
    if x == y:
        return theta
    if is_variable(x):
        return _unify_var(x, y, theta)
    if is_variable(y):
        return _unify_var(y, x, theta)
    if isinstance(x, tuple) and isinstance(y, tuple) and len(x) == len(y):
        for a, b in zip(x, y):
            theta = _unify(a, b, theta)
            if theta is None:
                return None
        return theta
    return None


def unify(x, y, theta=None):
    """Return the most general unifier of x and y (dict) or None on failure."""
    return _unify(x, y, {} if theta is None else dict(theta))


def atom_variables(term):
    if is_variable(term):
        return [term]
    if isinstance(term, tuple):
        out = []
        for t in term:
            for v in atom_variables(t):
                if v not in out:
                    out.append(v)
        return out
    return []


def fmt_atom(atom):
    if not isinstance(atom, tuple):
        return str(atom)
    return f"{atom[0]}({', '.join(fmt_atom(a) for a in atom[1:])})"


def fmt_theta(theta, keep=None):
    items = {
        k: substitute(v, theta) for k, v in theta.items()
        if keep is None or k in keep
    }
    if not items:
        return "{}"
    return "{" + ", ".join(
        f"{re.sub(r'_r?[0-9]+$', '', k)}/{fmt_atom(v)}" for k, v in items.items()
    ) + "}"


class Rule:

    def __init__(self, name, premises, conclusion, text):
        self.name = name
        self.premises = list(premises)
        self.conclusion = conclusion
        self.text = text

    def __str__(self):
        body = " ∧ ".join(fmt_atom(p) for p in self.premises)
        return f"{self.name}: {body} ⇒ {fmt_atom(self.conclusion)}"


_rename_counter = itertools.count(1)


def standardize_apart(rule):
    n = next(_rename_counter)
    mapping = {v: f"{v}_{n}" for v in atom_variables(
        tuple([rule.conclusion] + rule.premises)
    )}
    return Rule(
        rule.name,
        [substitute(p, mapping) for p in rule.premises],
        substitute(rule.conclusion, mapping),
        rule.text
    )


class KnowledgeBase:

    def __init__(self):
        self.facts = []
        self.fact_source = {}
        self.rules = []

    def tell(self, atom, source="domain KB"):
        if atom not in self.fact_source:
            self.facts.append(atom)
            self.fact_source[atom] = source

    def add_rule(self, rule):
        self.rules.append(rule)

    def copy(self):
        kb = KnowledgeBase()
        for f in self.facts:
            kb.tell(f, self.fact_source[f])
        kb.rules = list(self.rules)
        return kb


# ------------------------------------------------------------
# 2. INFERENCE ENGINE
# ------------------------------------------------------------

def _match_premises(premises, facts, theta):
    if not premises:
        yield theta, []
        return
    first, rest = premises[0], premises[1:]
    for fact in facts:
        t = unify(first, fact, theta)
        if t is not None:
            for t2, used in _match_premises(rest, facts, t):
                yield t2, [fact] + used


def forward_chain(kb, max_iterations=50):
    """Data-driven inference: fire rules until no new facts appear.
    Returns (all_facts, derivations) where derivations maps each new fact
    to (rule, premise_facts, substitution, iteration)."""

    known = list(kb.facts)
    known_set = set(known)
    derivations = {}

    for iteration in range(1, max_iterations + 1):
        new_facts = []
        for rule in kb.rules:
            for theta, used in _match_premises(rule.premises, known, {}):
                conclusion = substitute(rule.conclusion, theta)
                if atom_variables(conclusion):
                    continue
                if conclusion not in known_set:
                    known_set.add(conclusion)
                    new_facts.append(conclusion)
                    derivations[conclusion] = (rule, used, theta, iteration)
        if not new_facts:
            break
        known.extend(new_facts)

    return known, derivations


def _bc_or(kb, goal, theta, depth, max_depth):
    if depth > max_depth:
        return
    for fact in kb.facts:
        t = unify(goal, fact, theta)
        if t is not None:
            yield t, {
                "type": "fact", "atom": fact,
                "source": kb.fact_source.get(fact, "KB")
            }
    for rule in kb.rules:
        r = standardize_apart(rule)
        t = unify(r.conclusion, goal, theta)
        if t is None:
            continue
        for t2, children in _bc_and(kb, r.premises, t, depth + 1, max_depth):
            yield t2, {
                "type": "rule", "rule": rule,
                "atom": substitute(goal, t2),
                "theta": {
                    k: substitute(v, t2) for k, v in t2.items()
                    if k in atom_variables(tuple([r.conclusion] + r.premises))
                },
                "children": children
            }


def _bc_and(kb, goals, theta, depth, max_depth):
    if not goals:
        yield theta, []
        return
    first, rest = goals[0], goals[1:]
    for t1, proof1 in _bc_or(kb, substitute(first, theta), theta, depth, max_depth):
        for t2, proofs in _bc_and(kb, rest, t1, depth, max_depth):
            yield t2, [proof1] + proofs


def backward_chain(kb, goal, max_answers=25, max_depth=10):
    """Goal-driven inference. Returns list of (substitution, proof_tree)."""
    goal_vars = atom_variables(goal)
    answers, seen = [], set()
    for theta, proof in _bc_or(kb, goal, {}, 0, max_depth):
        binding = {v: substitute(v, theta) for v in goal_vars}
        key = tuple(sorted((k, str(v)) for k, v in binding.items()))
        if key in seen:
            continue
        seen.add(key)
        answers.append((binding, proof))
        if len(answers) >= max_answers:
            break
    return answers


def format_proof(proof, indent=0):
    pad = "    " * indent
    if proof["type"] == "fact":
        return [f"{pad}✔ fact {fmt_atom(proof['atom'])}   [{proof['source']}]"]
    lines = [
        f"{pad}⇐ {fmt_atom(proof['atom'])} by rule {proof['rule'].name} "
        f"({proof['rule'].text}), θ = {fmt_theta(proof['theta'])}"
    ]
    for child in proof["children"]:
        lines.extend(format_proof(child, indent + 1))
    return lines


# ---- Resolution refutation (proof by contradiction) ----------

def kb_to_clauses(kb):
    clauses = []
    for fact in kb.facts:
        clauses.append(((("+", fact),), f"fact {fmt_atom(fact)}"))
    for rule in kb.rules:
        lits = tuple(("-", p) for p in rule.premises) + (("+", rule.conclusion),)
        clauses.append((lits, f"rule {rule.name}"))
    return clauses


def fmt_clause(clause):
    if not clause:
        return "□ (empty clause)"
    return " ∨ ".join(
        ("¬" if s == "-" else "") + fmt_atom(a) for s, a in clause
    )


def _rename_clause(clause):
    n = next(_rename_counter)
    vs = []
    for _, a in clause:
        for v in atom_variables(a):
            if v not in vs:
                vs.append(v)
    mapping = {v: f"{v}_r{n}" for v in vs}
    return tuple((s, substitute(a, mapping)) for s, a in clause)


def _canonical(clause):
    lits = sorted(set(clause), key=lambda l: (l[0], re.sub(r"\?\w+", "?", fmt_atom(l[1]))))
    mapping, out = {}, []
    for s, a in lits:
        for v in atom_variables(a):
            if v not in mapping:
                mapping[v] = f"?v{len(mapping)}"
        out.append((s, substitute(a, mapping)))
    return tuple(out)


def resolution_refutation(kb, goal, max_steps=3000):
    """Prove goal by contradiction: add ¬goal to the KB clauses and search
    for the empty clause (set-of-support linear resolution).
    Returns (proved, steps, binding)."""

    kb_clauses = kb_to_clauses(kb)
    negated = (("-", goal),)
    nodes = [{"clause": negated, "parent": None, "with": "negated goal", "theta": {}}]
    queue = [0]
    seen = {_canonical(negated)}
    steps = 0

    while queue and steps < max_steps:
        idx = queue.pop(0)
        current = nodes[idx]["clause"]
        for kb_clause, label in kb_clauses:
            renamed = _rename_clause(kb_clause)
            for i, (s1, a1) in enumerate(current):
                for j, (s2, a2) in enumerate(renamed):
                    if s1 == s2:
                        continue
                    theta = unify(a1, a2)
                    if theta is None:
                        continue
                    steps += 1
                    resolvent = tuple(
                        (s, substitute(a, theta))
                        for k, (s, a) in enumerate(current) if k != i
                    ) + tuple(
                        (s, substitute(a, theta))
                        for k, (s, a) in enumerate(renamed) if k != j
                    )
                    resolvent = tuple(dict.fromkeys(resolvent))
                    nodes.append({
                        "clause": resolvent, "parent": idx,
                        "with": label, "theta": theta
                    })
                    new_idx = len(nodes) - 1
                    if not resolvent:
                        chain, k = [], new_idx
                        while k is not None:
                            chain.append(nodes[k])
                            k = nodes[k]["parent"]
                        chain.reverse()
                        binding = {}
                        for node in chain:
                            binding.update(node["theta"])
                        goal_binding = {
                            v: substitute(v, binding) for v in atom_variables(goal)
                        }
                        lines = [f"0. Negate goal: {fmt_clause(negated)}"]
                        for n_, node in enumerate(chain[1:], start=1):
                            lines.append(
                                f"{n_}. Resolve with {node['with']}, "
                                f"θ = {fmt_theta(node['theta'])} → {fmt_clause(node['clause'])}"
                            )
                        lines.append("Contradiction reached, so the goal is PROVED.")
                        return True, lines, goal_binding
                    key = _canonical(resolvent)
                    if key not in seen:
                        seen.add(key)
                        queue.append(new_idx)

    return False, [
        f"0. Negate goal: {fmt_clause(negated)}",
        f"Explored {len(nodes) - 1} resolvents; no empty clause could be derived.",
        "No contradiction, so the goal is NOT entailed by the KB "
        "(closed-world assumption ⇒ answer NO)."
    ], {}


# ------------------------------------------------------------
# 3. DOMAIN KNOWLEDGE BASE (SynData Arena)
# ------------------------------------------------------------

MODEL_NAMES = {
    "random_forest": "Random Forest",
    "decision_tree": "Decision Tree",
    "knn": "K-Nearest Neighbors",
    "logistic_regression": "Logistic Regression",
    "linear_regression": "Linear Regression",
}

CONCEPTS = {
    "synthetic_data": "Artificially generated records that mimic the statistical "
                      "properties of the original data without copying real rows.",
    "tstr": "Train-on-Synthetic, Test-on-Real: models are trained on synthetic data "
            "and evaluated on a held-out real test set to measure utility.",
    "wasserstein_distance": "Earth mover's distance between two numerical "
                            "distributions; SynData Arena converts it to a % similarity.",
    "total_variation_distance": "Half the sum of absolute category-frequency "
                                "differences; used for categorical similarity.",
    "multivariate_gaussian_sampling": "Numerical columns are sampled jointly from a "
                                      "Gaussian with the original means and covariance, "
                                      "then clipped to the original range.",
    "frequency_weighted_sampling": "Categorical values are sampled with the same "
                                   "relative frequencies as the original column.",
    "data_quality_score": "0.7 × completeness score + 0.3 × non-duplicate score (0-100).",
    "accuracy": "Fraction of correct predictions (classification).",
    "precision": "Of the predicted positives, the fraction that are truly positive.",
    "recall": "Of the actual positives, the fraction the model found.",
    "f1_score": "Harmonic mean of precision and recall.",
    "r2_score": "Proportion of target variance explained by the model (regression).",
    "mae": "Mean absolute error between predictions and true values.",
    "mse": "Mean squared error between predictions and true values.",
    "rmse": "Square root of MSE, in the target's units.",
    "random_forest": "Ensemble of decision trees trained on bootstrap samples.",
    "decision_tree": "A tree of if/else splits; highly interpretable.",
    "knn": "Predicts from the k most similar training rows; distance based.",
    "logistic_regression": "Linear model producing class probabilities.",
    "linear_regression": "Linear model predicting a continuous target.",
}


def build_domain_kb():

    kb = KnowledgeBase()
    src = "domain KB"

    for m in MODEL_NAMES:
        kb.tell(("is_a", m, "ml_model"), src)

    for m, t in [
        ("random_forest", "classification"), ("random_forest", "regression"),
        ("decision_tree", "classification"), ("decision_tree", "regression"),
        ("knn", "classification"), ("knn", "regression"),
        ("logistic_regression", "classification"),
        ("linear_regression", "regression"),
    ]:
        kb.tell(("supports", m, t), src)

    for m, fam in [
        ("random_forest", "ensemble"), ("decision_tree", "tree"),
        ("knn", "distance_based"), ("logistic_regression", "linear"),
        ("linear_regression", "linear"),
    ]:
        kb.tell(("model_family", m, fam), src)

    for k in ["accuracy", "precision", "recall", "f1_score"]:
        kb.tell(("metric_for", k, "classification"), src)
    for k in ["r2_score", "mae", "mse", "rmse"]:
        kb.tell(("metric_for", k, "regression"), src)

    kb.tell(("generation_method", "numerical", "multivariate_gaussian_sampling"), src)
    kb.tell(("generation_method", "categorical", "frequency_weighted_sampling"), src)
    kb.tell(("generation_method", "identifier", "sequential_unique_ids"), src)

    kb.tell(("similarity_measure", "numerical", "wasserstein_distance"), src)
    kb.tell(("similarity_measure", "categorical", "total_variation_distance"), src)

    kb.tell(("cleaning_action", "missing_values", "imputation"), src)
    kb.tell(("cleaning_action", "duplicates", "duplicate_removal"), src)

    kb.tell(("evaluation_protocol", "tstr"), src)
    kb.tell(("image_model", "captioning", "offline_cv_analysis"), src)
    kb.tell(("image_model", "generation", "offline_pil_augmentation"), src)

    for c in CONCEPTS:
        kb.tell(("concept", c), src)

    rules = [
        Rule("R1", [("is_a", "?m", "ml_model"), ("supports", "?m", "?t")],
             ("suitable_for", "?m", "?t"),
             "a model that supports a task is suitable for it"),
        Rule("R2", [("suitable_for", "?m", "?t"), ("metric_for", "?k", "?t")],
             ("evaluated_by", "?m", "?k"),
             "a model is evaluated with the metrics of its tasks"),
        Rule("R3", [("model_family", "?m", "distance_based")],
             ("requires_scaling", "?m"),
             "distance-based models require feature scaling"),
        Rule("R4", [("model_family", "?m", "linear")],
             ("requires_scaling", "?m"),
             "linear models benefit from feature scaling"),
        Rule("R5", [("model_family", "?m", "tree")],
             ("interpretable", "?m"),
             "tree models are interpretable"),
        Rule("R6", [("model_family", "?m", "ensemble")],
             ("robust_to_overfitting", "?m"),
             "ensembles reduce overfitting"),
        Rule("R7", [("dataset", "?d"), ("has_issue", "?d", "?i")],
             ("needs_cleaning", "?d"),
             "a dataset with any quality issue needs cleaning"),
        Rule("R8", [("has_issue", "?d", "?i"), ("cleaning_action", "?i", "?a")],
             ("apply_action", "?d", "?a"),
             "each issue triggers its cleaning action"),
        Rule("R9", [("column_type", "?c", "?t"), ("generation_method", "?t", "?g")],
             ("generated_by", "?c", "?g"),
             "a column is generated with the method for its type"),
        Rule("R10", [("column_type", "?c", "?t"), ("similarity_measure", "?t", "?s")],
             ("compared_by", "?c", "?s"),
             "a column is compared with the measure for its type"),
        Rule("R11", [("synthetic", "?s"), ("similarity_level", "?s", "high")],
             ("high_fidelity", "?s"),
             "synthetic data with high similarity is high fidelity"),
        Rule("R12", [("synthetic", "?s"), ("no_copied_identifiers", "?s")],
             ("privacy_safe", "?s"),
             "synthetic data without copied identifiers is privacy safe"),
        Rule("R13", [("high_fidelity", "?s"), ("privacy_safe", "?s")],
             ("usable_for_ml", "?s"),
             "high-fidelity, privacy-safe synthetic data is usable for ML"),
        Rule("R14", [("target", "?y"), ("column_type", "?y", "categorical")],
             ("task_for", "?y", "classification"),
             "a categorical target implies classification"),
        Rule("R15", [("target", "?y"), ("column_type", "?y", "numerical")],
             ("task_for", "?y", "regression"),
             "a numerical target implies regression"),
        Rule("R16", [("task_for", "?y", "?t"), ("suitable_for", "?m", "?t")],
             ("candidate_model", "?y", "?m"),
             "models suitable for the target's task are candidates"),
        Rule("R17", [("synthetic", "?s"), ("similarity_level", "?s", "low")],
             ("needs_regeneration", "?s"),
             "low-similarity synthetic data should be regenerated"),
        Rule("R18", [("cleaned", "?d")],
             ("ready_for_synthesis", "?d"),
             "a cleaned dataset is ready for synthesis"),
        Rule("R19", [("synthetic", "?s"), ("derived_from", "?s", "?d"), ("cleaned", "?d")],
             ("ready_for_tstr", "?s"),
             "synthetic data derived from a cleaned dataset is ready for TSTR"),
    ]

    for r in rules:
        kb.add_rule(r)

    return kb


DOMAIN_KB = build_domain_kb()


def norm_name(value):
    return re.sub(r"[^a-z0-9]+", "_", str(value).strip().lower()).strip("_") or "blank"


def _column_kind(df, col):
    name = str(col).lower()
    if name == "id" or name.endswith("_id") or name.startswith("id_") or "identifier" in name:
        return "identifier"
    return "numerical" if pd.api.types.is_numeric_dtype(df[col]) else "categorical"


def build_session_kb():
    """Domain KB + facts extracted from the current SynData Arena state."""

    kb = DOMAIN_KB.copy()
    g = globals()
    src = "session data"

    original = g.get("original_dataset")
    cleaned = g.get("cleaned_dataset")
    synthetic = g.get("synthetic_dataset")

    if original is not None:
        kb.tell(("dataset", "original"), src)
        kb.tell(("row_count", "original", int(len(original))), src)
        kb.tell(("column_count", "original", int(original.shape[1])), src)
        missing = int(original.isnull().sum().sum())
        dups = int(original.duplicated().sum())
        kb.tell(("missing_count", "original", missing), src)
        kb.tell(("duplicate_count", "original", dups), src)
        if missing > 0:
            kb.tell(("has_issue", "original", "missing_values"), src)
        if dups > 0:
            kb.tell(("has_issue", "original", "duplicates"), src)

    if cleaned is not None:
        kb.tell(("dataset", "cleaned"), src)
        kb.tell(("cleaned", "cleaned"), src)
        kb.tell(("derived_from", "cleaned", "original"), src)
        kb.tell(("row_count", "cleaned", int(len(cleaned))), src)
        kb.tell(("column_count", "cleaned", int(cleaned.shape[1])), src)
        for col in cleaned.columns:
            kb.tell(("column_type", norm_name(col), _column_kind(cleaned, col)), src)

    if synthetic is not None:
        kb.tell(("synthetic", "synthetic"), src)
        kb.tell(("derived_from", "synthetic", "cleaned"), src)
        kb.tell(("row_count", "synthetic", int(len(synthetic))), src)
        kb.tell(("column_count", "synthetic", int(synthetic.shape[1])), src)

        copied = False
        if cleaned is not None:
            for col in cleaned.columns:
                if _column_kind(cleaned, col) == "identifier" and col in synthetic.columns:
                    overlap = set(cleaned[col].dropna().astype(str)) & set(
                        synthetic[col].dropna().astype(str)
                    )
                    if overlap:
                        copied = True
        if not copied:
            kb.tell(("no_copied_identifiers", "synthetic"), src)

        quality = g.get("synthetic_quality_results") or {}
        score = quality.get("Overall Statistical Similarity (%)")
        if score is not None:
            score = float(score)
            level = "high" if score >= 80 else "medium" if score >= 60 else "low"
            kb.tell(("similarity_score", "synthetic", round(score, 2)), src)
            kb.tell(("similarity_level", "synthetic", level), src)

    target = g.get("selected_target_column") or (g.get("ml_comparison_results") or {}).get("target")
    if target:
        kb.tell(("target", norm_name(target)), src)

    best = g.get("best_model_result")
    if best:
        model_id = norm_name(best.get("model", "")).replace("k_nearest_neighbors", "knn")
        kb.tell(("best_model", model_id, best.get("metric", ""), round(float(best.get("score", 0)), 4)), src)

    return kb


# ------------------------------------------------------------
# 4. INTENT RECOGNITION (keywords + regex + TF-IDF)
# ------------------------------------------------------------

INTENT_EXAMPLES = {
    "greeting": ["hi", "hello", "hey", "good morning", "hello synbot", "hey there"],
    "help": ["help", "what can you do", "show capabilities", "how do i use you",
             "what questions can i ask", "list your features"],
    "dataset_overview": ["how many rows", "how many columns", "dataset summary",
                         "tell me about my dataset", "dataset shape", "size of the dataset",
                         "describe the uploaded data", "record count"],
    "data_quality": ["missing values", "null values", "does my data need cleaning",
                     "duplicate rows", "data quality issues", "what cleaning is needed",
                     "is the dataset clean"],
    "column_type": ["what type is column", "column data type", "is this column numerical",
                    "is the column categorical", "type of column"],
    "generation_method": ["how is column generated", "how was synthetic data created",
                          "generation method", "how do you generate numerical columns",
                          "synthetic generation technique", "how are categorical columns sampled"],
    "synthetic_quality": ["how good is the synthetic data", "similarity score",
                          "quality of synthetic data", "is synthetic data usable for ml",
                          "high fidelity synthetic", "is the synthetic data privacy safe",
                          "should i regenerate synthetic data"],
    "model_suitability": ["is random forest suitable for classification",
                          "can knn do regression", "which models support classification",
                          "models for regression", "is the model suitable",
                          "can i use logistic regression", "which algorithms work for this task"],
    "model_property": ["does knn need scaling", "is decision tree interpretable",
                       "does random forest overfit", "requires feature scaling",
                       "which models need scaling", "which model is interpretable"],
    "metric_info": ["which metrics for regression", "how to evaluate classification",
                    "evaluation metrics", "which metric is used", "metrics for the model"],
    "ml_results": ["best model", "ml results", "which model performed best",
                   "tstr results", "model performance", "show ml testing results"],
    "recommend_model": ["which model should i use", "recommend a model for my target",
                        "what model for predicting", "suggest model for target column",
                        "candidate models for target"],
    "concept": ["what is tstr", "what is wasserstein distance", "explain synthetic data",
                "define rmse", "meaning of f1 score", "what does r2 mean", "explain concept"],
    "inference": ["what can you infer", "run forward chaining", "derive new facts",
                  "show inferred facts", "what do you know about my data"],
    "proof_demo": ["show proof demonstrations", "run demos", "proof by contradiction",
                   "demonstrate resolution", "show backward chaining demo"],
    "charts": ["which charts were generated", "explain the charts", "synthetic charts",
               "why these graphs", "visualizations"],
    "image": ["image analysis", "image caption", "synthetic images", "uploaded image"],
}

KEYWORD_RULES = [
    (r"(\?-|\bprove\b|\bquery\b)\s*[a-z_]+\s*\(", "logic_query"),
    (r"^\s*[a-z_]+\([^)]*\)\s*\??\s*$", "logic_query"),
    (r"\b(proof|proofs|demo|demos|demonstrat\w*|contradiction|resolution)\b", "proof_demo"),
    (r"^\s*(why|how did you (get|reach|know)|explain (your|the) (reasoning|answer)|show (your )?reasoning)\b", "explain_last"),
    (r"^\s*(hi|hello|hey|good (morning|afternoon|evening))\b[!. ]*$", "greeting"),
    (r"\b(infer|forward chain\w*|derive)\b", "inference"),
    (r"\b(scal(e|ing)|interpretab\w*|overfit\w*)\b", "model_property"),
    (r"\b(recommend|should i use|suggest)\b", "recommend_model"),
    (r"\b(chart|charts|graph|graphs|plot|plots|visuali[sz]ations?)\b", "charts"),
    (r"\b(missing|null|duplicates?|clean(ing)?)\b", "data_quality"),
    (r"\b(suitable|support(s|ed)?|can .* (do|handle))\b", "model_suitability"),
    (r"\b(metric|metrics|evaluate[ds]?)\b", "metric_info"),
    (r"\b(what is|what are|define|meaning of|what does)\b", "concept"),
]

_intent_labels, _intent_texts = [], []
for _intent, _examples in INTENT_EXAMPLES.items():
    for _e in _examples:
        _intent_labels.append(_intent)
        _intent_texts.append(_e)

INTENT_VECTORIZER = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
INTENT_MATRIX = INTENT_VECTORIZER.fit_transform(_intent_texts)


def tfidf_intent(text):
    vec = INTENT_VECTORIZER.transform([text.lower()])
    sims = cosine_similarity(vec, INTENT_MATRIX)[0]
    best = {}
    for label, score in zip(_intent_labels, sims):
        best[label] = max(best.get(label, 0.0), float(score))
    intent = max(best, key=best.get)
    return intent, best[intent]


def recognize_intent(text):
    lowered = text.lower().strip()
    for pattern, intent in KEYWORD_RULES:
        if re.search(pattern, lowered):
            if intent == "concept" and _extract_concept(lowered) is None:
                continue
            return intent, 1.0, f"keyword/regex rule /{pattern}/"
    intent, score = tfidf_intent(lowered)
    if score < 0.30:
        return "unsupported", score, "TF-IDF (below 0.30 threshold)"
    if intent == "concept" and _extract_concept(lowered) is None and not any(
            re.search(p, lowered) for p in MODEL_PATTERNS.values()):
        return "unsupported", score, "TF-IDF matched only generic words (no known concept)"
    return intent, score, "TF-IDF cosine similarity"


# ------------------------------------------------------------
# 5. ENTITY EXTRACTION
# ------------------------------------------------------------

MODEL_PATTERNS = {
    "random_forest": r"random\s*forests?|\brf\b",
    "decision_tree": r"decision\s*trees?",
    "knn": r"\bknn\b|k[\s-]*nearest|nearest\s*neighbou?rs?",
    "logistic_regression": r"logistic(\s*regression)?",
    "linear_regression": r"linear\s*regression",
}

TASK_PATTERNS = {
    "classification": r"classif\w*|categor\w* target",
    "regression": r"\bregression\b|\bregress\w*|continuous target|numeric target",
}

METRIC_PATTERNS = {
    "accuracy": r"\baccuracy\b", "precision": r"\bprecision\b", "recall": r"\brecall\b",
    "f1_score": r"\bf1(\s*score)?\b", "r2_score": r"\br2(\s*score)?\b|r-squared|r squared",
    "rmse": r"\brmse\b", "mse": r"\bmse\b", "mae": r"\bmae\b",
}

CONCEPT_PATTERNS = {
    "tstr": r"\btstr\b|train.on.synthetic",
    "wasserstein_distance": r"wasserstein",
    "total_variation_distance": r"total variation",
    "synthetic_data": r"synthetic data",
    "multivariate_gaussian_sampling": r"gaussian|multivariate",
    "frequency_weighted_sampling": r"frequency",
    "data_quality_score": r"quality score",
}


def _extract_concept(text):
    for key, pat in CONCEPT_PATTERNS.items():
        if re.search(pat, text):
            return key
    for key, pat in {**METRIC_PATTERNS, **MODEL_PATTERNS}.items():
        if re.search(pat, text):
            return key
    return None


def _dataset_columns():
    df = globals().get("cleaned_dataset")
    if df is None:
        df = globals().get("original_dataset")
    return [] if df is None else list(df.columns)


def extract_entities(text):
    lowered = text.lower()
    entities = {}
    remaining = lowered

    for key, pat in MODEL_PATTERNS.items():
        if re.search(pat, remaining):
            entities.setdefault("model", key)
            remaining = re.sub(pat, " ", remaining)

    for key, pat in TASK_PATTERNS.items():
        if re.search(pat, remaining):
            entities["task"] = key
            break

    for key, pat in METRIC_PATTERNS.items():
        if re.search(pat, lowered):
            entities["metric"] = key
            break

    concept = _extract_concept(lowered)
    if concept:
        entities["concept"] = concept

    for col in sorted(_dataset_columns(), key=lambda c: -len(str(c))):
        name = str(col).lower()
        if re.search(r"(?<![a-z0-9_])" + re.escape(name) + r"(?![a-z0-9_])", lowered) \
                or re.search(r"\b" + re.escape(name.replace("_", " ")) + r"\b", lowered):
            entities["column"] = norm_name(col)
            break

    for kind in ["numerical", "categorical", "identifier"]:
        if re.search(r"\b" + kind[:7], lowered):
            entities["column_kind"] = kind
            break

    if re.search(r"\bscal(e|ing)\b", lowered):
        entities["property"] = "requires_scaling"
    elif re.search(r"interpretab", lowered):
        entities["property"] = "interpretable"
    elif re.search(r"overfit", lowered):
        entities["property"] = "robust_to_overfitting"

    if re.search(r"\b(yes|yeah|yep|sure|ok(ay)?)\b", lowered):
        entities["affirm"] = True

    return entities


# ------------------------------------------------------------
# 6. DIALOGUE MANAGER
# ------------------------------------------------------------

def new_dialogue_state():
    return {
        "last_intent": None,
        "slots": {},
        "pending": None,
        "last_explanation": None,
        "turns": 0,
    }


synbot_state = new_dialogue_state()


class Reply:

    def __init__(self, answer, steps=None, ask=None):
        self.answer = answer
        self.steps = steps or []
        self.ask = ask


def _bc_answer(kb, goal, label=None):
    answers = backward_chain(kb, goal)
    steps = [f"Backward chaining goal: {fmt_atom(goal)}"]
    if not answers:
        steps.append("No fact or rule conclusion unifies with the goal → NO (closed world).")
        return answers, steps
    for binding, proof in answers[:6]:
        steps.append(f"Substitution {fmt_theta(binding) if binding else '{} (ground goal)'}:")
        steps.extend("    " + l for l in format_proof(proof))
    if len(answers) > 6:
        steps.append(f"... {len(answers) - 6} more proofs omitted.")
    return answers, steps


def _needs(entity, question, state, intent, slots):
    state["pending"] = {"intent": intent, "slots": dict(slots), "missing": entity}
    return Reply(question, [f"Slot '{entity}' is missing for intent '{intent}' → asking a follow-up question."], ask=True)


def h_greeting(slots, state, kb):
    return Reply("Hello! I'm SynBot, the offline reasoning assistant of SynData Arena. "
                 "Ask me about your dataset, synthetic data, ML models, metrics, or type "
                 "'show proof demonstrations'.", ["Matched greeting pattern; no inference needed."])


def h_help(slots, state, kb):
    return Reply(
        "I can answer (offline, via logical inference):\n"
        "- Dataset facts: 'How many rows does my dataset have?', 'Does my data need cleaning?'\n"
        "- Columns: 'What type is column age?', 'How is column income generated?'\n"
        "- Synthetic data: 'Is the synthetic data usable for ML?'\n"
        "- Models: 'Is KNN suitable for regression?', 'Does KNN need scaling?', "
        "'Which model should I use for target churn?'\n"
        "- Metrics & concepts: 'Which metrics for classification?', 'What is TSTR?'\n"
        "- Logic: 'prove suitable_for(knn, ?t)', 'What can you infer?', 'show proof demonstrations'\n"
        "- Follow-ups: 'What about decision tree?', 'Why?'",
        ["Help intent: listed supported intents."])


def h_dataset_overview(slots, state, kb):
    answers, steps = _bc_answer(kb, ("row_count", "?d", "?n"))
    if not answers:
        return Reply("No dataset has been uploaded yet, so I have no facts about rows or columns. "
                     "Upload a CSV in the 'CSV Upload' tab first.", steps)
    cols = {b["?d"]: b["?n"] for b, _ in backward_chain(kb, ("column_count", "?d", "?n"))}
    parts = [f"- {b['?d']}: {b['?n']} rows × {cols.get(b['?d'], '?')} columns" for b, _ in answers]
    steps.append("Also queried column_count(?d, ?n) for each dataset.")
    return Reply("Current datasets:\n" + "\n".join(parts), steps)


def h_data_quality(slots, state, kb):
    if not backward_chain(kb, ("dataset", "original")):
        return Reply("No dataset is loaded, so the fact dataset(original) is absent and I cannot "
                     "decide whether cleaning is needed. Please upload a CSV first.",
                     ["Goal dataset(original) failed → cannot reason about data quality."])
    answers, steps = _bc_answer(kb, ("needs_cleaning", "original"))
    miss = backward_chain(kb, ("missing_count", "original", "?n"))[0][0]["?n"]
    dup = backward_chain(kb, ("duplicate_count", "original", "?n"))[0][0]["?n"]
    if answers:
        acts, s2 = _bc_answer(kb, ("apply_action", "original", "?a"))
        steps += s2
        actions = ", ".join(b["?a"] for b, _ in acts)
        return Reply(f"YES — the original dataset needs cleaning ({miss} missing cells, "
                     f"{dup} duplicate rows). Actions applied: {actions}.", steps)
    return Reply(f"NO — the original dataset has no missing values or duplicates "
                 f"({miss} missing, {dup} duplicates), so no cleaning is required.", steps)


def h_column_type(slots, state, kb):
    if not _dataset_columns():
        return Reply("No dataset is loaded, so there are no column_type facts yet. Upload a CSV first.",
                     ["No column_type(?c, ?t) facts in KB."])
    col = slots.get("column")
    if not col:
        return _needs("column", "Which column do you mean? Available: "
                      + ", ".join(map(str, _dataset_columns()[:20])), state, "column_type", slots)
    answers, steps = _bc_answer(kb, ("column_type", col, "?t"))
    if not answers:
        return Reply(f"I have no type information for column '{col}'.", steps)
    t = answers[0][0]["?t"]
    gen = backward_chain(kb, ("generated_by", col, "?g"))
    cmp_ = backward_chain(kb, ("compared_by", col, "?s"))
    extra = ""
    if gen:
        extra += f" It is synthesised with {gen[0][0]['?g']}"
        steps += ["Derived generated_by via R9:"] + ["    " + l for l in format_proof(gen[0][1])]
    if cmp_:
        extra += f" and evaluated with {cmp_[0][0]['?s']}"
        steps += ["Derived compared_by via R10:"] + ["    " + l for l in format_proof(cmp_[0][1])]
    return Reply(f"Column '{col}' is {t}.{extra}.", steps)


def h_generation_method(slots, state, kb):
    col = slots.get("column")
    kind = slots.get("column_kind")
    if col:
        answers, steps = _bc_answer(kb, ("generated_by", col, "?g"))
        if answers:
            g = answers[0][0]["?g"]
            return Reply(f"Column '{col}' is generated using {g}: {CONCEPTS.get(g, '')}", steps)
        return Reply(f"I cannot find column '{col}' in the KB.", steps)
    if kind:
        answers, steps = _bc_answer(kb, ("generation_method", kind, "?g"))
        g = answers[0][0]["?g"]
        return Reply(f"{kind.capitalize()} columns are generated using {g}. {CONCEPTS.get(g, '')}", steps)
    return _needs("column", "Which column or column type (numerical / categorical / identifier) "
                  "do you want the generation method for?", state, "generation_method", slots)


def h_synthetic_quality(slots, state, kb):
    if not backward_chain(kb, ("synthetic", "synthetic")):
        return Reply("No synthetic dataset exists yet, so synthetic(synthetic) is not in the KB. "
                     "Generate synthetic data in the 'Synthetic CSV Generation' tab first.",
                     ["Goal synthetic(synthetic) failed."])
    score = backward_chain(kb, ("similarity_score", "synthetic", "?x"))
    level = backward_chain(kb, ("similarity_level", "synthetic", "?l"))
    proved, rsteps, _ = resolution_refutation(kb, ("usable_for_ml", "synthetic"))
    steps = ["Resolution refutation for usable_for_ml(synthetic):"] + ["    " + l for l in rsteps]
    regen = backward_chain(kb, ("needs_regeneration", "synthetic"))
    text = (f"Overall similarity: {score[0][0]['?x']}% ({level[0][0]['?l']}). " if score else
            "No quality score is available. ")
    text += ("YES — the synthetic data is usable for ML (high fidelity and privacy safe)."
             if proved else "NO — I cannot prove the synthetic data is usable for ML "
                            "(it must be both high fidelity and privacy safe).")
    if regen:
        text += " Recommendation: regenerate it (low similarity)."
    return Reply(text, steps)


def h_model_suitability(slots, state, kb):
    model, task = slots.get("model"), slots.get("task")
    if model and task:
        answers, steps = _bc_answer(kb, ("suitable_for", model, task))
        verdict = "YES" if answers else "NO"
        return Reply(f"{verdict} — {MODEL_NAMES[model]} is {'' if answers else 'not '}suitable for {task}.", steps)
    if task:
        answers, steps = _bc_answer(kb, ("suitable_for", "?m", task))
        names = ", ".join(MODEL_NAMES[b["?m"]] for b, _ in answers)
        return Reply(f"Models suitable for {task}: {names}.", steps)
    if model:
        return _needs("task", f"For which task should I check {MODEL_NAMES[model]} — "
                      "classification or regression?", state, "model_suitability", slots)
    return _needs("model", "Which model (Random Forest, Decision Tree, KNN, Logistic Regression, "
                  "Linear Regression) or task (classification / regression) do you mean?",
                  state, "model_suitability", slots)


def h_model_property(slots, state, kb):
    prop = slots.get("property") or "requires_scaling"
    model = slots.get("model")
    label = {"requires_scaling": "requires feature scaling", "interpretable": "is interpretable",
             "robust_to_overfitting": "is robust to overfitting"}[prop]
    if model:
        answers, steps = _bc_answer(kb, (prop, model))
        verdict = "YES" if answers else "NO"
        return Reply(f"{verdict} — {MODEL_NAMES[model]} {'' if answers else 'does not satisfy: '}{label}.", steps)
    answers, steps = _bc_answer(kb, (prop, "?m"))
    names = ", ".join(MODEL_NAMES[b["?m"]] for b, _ in answers)
    return Reply(f"Models that {label}: {names}.", steps)


def h_metric_info(slots, state, kb):
    metric, task, model = slots.get("metric"), slots.get("task"), slots.get("model")
    if metric:
        answers, steps = _bc_answer(kb, ("metric_for", metric, "?t"))
        t = answers[0][0]["?t"]
        return Reply(f"{metric} is a {t} metric. {CONCEPTS.get(metric, '')}", steps)
    if task:
        answers, steps = _bc_answer(kb, ("metric_for", "?k", task))
        return Reply(f"Metrics for {task}: " + ", ".join(b["?k"] for b, _ in answers) + ".", steps)
    if model:
        answers, steps = _bc_answer(kb, ("evaluated_by", model, "?k"))
        return Reply(f"{MODEL_NAMES[model]} is evaluated with: "
                     + ", ".join(b["?k"] for b, _ in answers) + ".", steps)
    return _needs("task", "Metrics for which task — classification or regression?",
                  state, "metric_info", slots)


def h_ml_results(slots, state, kb):
    answers, steps = _bc_answer(kb, ("best_model", "?m", "?metric", "?score"))
    if not answers:
        return Reply("ML testing has not been run yet, so there is no best_model fact. "
                     "Run it in the 'ML Testing' tab (select a target column first).", steps)
    b = answers[0][0]
    comp = globals().get("ml_comparison_results") or {}
    extra = ""
    if comp:
        extra = (f" Target: {comp.get('target')} ({comp.get('task_type')}); "
                 f"real-test rows: {comp.get('real_test_rows')}, "
                 f"synthetic training rows: {comp.get('synthetic_training_rows')} (TSTR).")
    name = MODEL_NAMES.get(b["?m"], b["?m"])
    return Reply(f"Best model on real data: {name} with {b['?metric']} = {b['?score']}.{extra}", steps)


def h_recommend_model(slots, state, kb):
    col = slots.get("column")
    if not col:
        targets = backward_chain(kb, ("target", "?y"))
        if targets:
            col = targets[0][0]["?y"]
    if not col:
        if not _dataset_columns():
            task = slots.get("task")
            if task:
                return h_model_suitability(slots, state, kb)
            return _needs("task", "No dataset is loaded. Is your prediction task classification "
                          "or regression?", state, "recommend_model", slots)
        return _needs("column", "Which target column do you want to predict? Available: "
                      + ", ".join(map(str, _dataset_columns()[:20])), state, "recommend_model", slots)
    query_kb = kb.copy()
    query_kb.tell(("target", col), "user query")
    answers, steps = _bc_answer(query_kb, ("candidate_model", col, "?m"))
    if not answers:
        return Reply(f"I cannot infer a task for target '{col}' (unknown or identifier column).", steps)
    names = ", ".join(MODEL_NAMES[b["?m"]] for b, _ in answers)
    best = backward_chain(kb, ("best_model", "?m", "?k", "?s"))
    ml_target = backward_chain(kb, ("target", col))
    tail = (f" ML testing on this target found "
            f"{MODEL_NAMES.get(best[0][0]['?m'], best[0][0]['?m'])} best."
            if best and ml_target else "")
    return Reply(f"For target '{col}' the candidate models are: {names}.{tail}", steps)


def h_concept(slots, state, kb):
    concept = slots.get("concept")
    if not concept:
        return _needs("concept", "Which concept should I explain (e.g. TSTR, Wasserstein distance, RMSE)?",
                      state, "concept", slots)
    answers, steps = _bc_answer(kb, ("concept", concept))
    return Reply(f"{concept.replace('_', ' ').upper() if len(concept) <= 4 else concept.replace('_', ' ').title()}: "
                 f"{CONCEPTS[concept]}", steps)


def h_inference(slots, state, kb):
    facts, derivations = forward_chain(kb)
    steps = [f"Forward chaining over {len(kb.facts)} facts and {len(kb.rules)} rules "
             f"derived {len(derivations)} new facts."]
    interesting = [f for f in derivations if f[0] not in ("evaluated_by",)]
    for fact in interesting[:25]:
        rule, used, theta, it = derivations[fact]
        steps.append(f"[iter {it}] {fmt_atom(fact)} by {rule.name} with "
                     f"θ={fmt_theta(theta)} from {', '.join(fmt_atom(u) for u in used)}")
    session = [fmt_atom(f) for f in interesting
               if any(a in ("original", "cleaned", "synthetic") for a in f[1:])
               or f[0] in ("generated_by", "compared_by", "candidate_model")]
    summary = ("Session conclusions: " + "; ".join(session[:12])) if session else \
        "No dataset is loaded, so only domain-level conclusions were derived."
    return Reply(f"I derived {len(derivations)} new facts. {summary}", steps)


def h_logic_query(slots, state, kb, text=""):
    match = re.search(r"([a-z_]+)\s*\(([^)]*)\)", text.lower())
    if not match:
        return Reply("Please write the query like: prove suitable_for(knn, ?t)", [])
    args = []
    for a in match.group(2).split(","):
        a = a.strip()
        if not a:
            continue
        if a.startswith("?"):
            args.append(a)
        elif re.fullmatch(r"-?\d+(\.\d+)?", a):
            args.append(float(a) if "." in a else int(a))
        else:
            args.append(norm_name(a))
    goal = tuple([match.group(1)] + args)
    answers, steps = _bc_answer(kb, goal)
    if atom_variables(goal):
        if not answers:
            return Reply(f"NO — no substitution makes {fmt_atom(goal)} true.", steps)
        subs = "; ".join(fmt_theta(b) for b, _ in answers[:10])
        return Reply(f"YES — {len(answers)} solution(s): {subs}", steps)
    proved, rsteps, _ = resolution_refutation(kb, goal)
    steps += ["Cross-check by resolution refutation:"] + ["    " + l for l in rsteps]
    return Reply(f"{'YES' if answers else 'NO'} — {fmt_atom(goal)} is "
                 f"{'entailed' if answers else 'not entailed'} by the knowledge base.", steps)


def h_charts(slots, state, kb):
    reasons = globals().get("synthetic_chart_explanations") or []
    if not reasons:
        return Reply("No synthetic charts exist yet. They are generated automatically after "
                     "synthetic data generation.", ["synthetic_chart_explanations is empty."])
    return Reply("Charts chosen automatically for the synthetic data:\n"
                 + "\n".join(f"{i}. {r}" for i, r in enumerate(reasons, 1)),
                 ["Read chart-selection reasons recorded by generate_synthetic_auto_charts()."])


def h_image(slots, state, kb):
    result = globals().get("image_analysis_result")
    meta = globals().get("image_dataset_metadata") or []
    answers, steps = _bc_answer(kb, ("image_model", "?task", "?model"))
    models = ", ".join(f"{b['?task']}: {b['?model']}" for b, _ in answers)
    if not result:
        return Reply(f"No image has been analysed yet. Image models: {models}.", steps)
    return Reply(f"Image analysis: {result}. Synthetic images generated: {len(meta)}. "
                 f"Models: {models}.", steps)


def h_explain_last(slots, state, kb):
    if not state.get("last_explanation"):
        return Reply("There is no previous answer to explain yet. Ask me a question first.", [])
    return Reply("Here is the full reasoning behind my previous answer:\n\n"
                 + state["last_explanation"], ["Retrieved explanation from dialogue context."])


def h_unsupported(slots, state, kb):
    return Reply("Sorry, that is outside what I can reason about. I only answer questions about "
                 "SynData Arena: datasets, cleaning, synthetic data, charts, ML models, metrics "
                 "and logic queries. Type 'help' for examples.",
                 ["No intent matched with enough confidence and no domain entities were found."])


HANDLERS = {
    "greeting": h_greeting, "help": h_help, "dataset_overview": h_dataset_overview,
    "data_quality": h_data_quality, "column_type": h_column_type,
    "generation_method": h_generation_method, "synthetic_quality": h_synthetic_quality,
    "model_suitability": h_model_suitability, "model_property": h_model_property,
    "metric_info": h_metric_info, "ml_results": h_ml_results,
    "recommend_model": h_recommend_model, "concept": h_concept, "inference": h_inference,
    "charts": h_charts, "image": h_image, "explain_last": h_explain_last,
    "unsupported": h_unsupported,
}

FOLLOW_UP_PATTERN = r"^\s*(what|how)\s+about\b|^\s*(and|also)\b|^\s*same (for|with)\b"


def synbot_respond(message, state=None):
    """Main dialogue manager. Returns the answer text (with explanation)."""

    state = synbot_state if state is None else state
    text = message.strip()
    state["turns"] += 1
    kb = build_session_kb()
    entities = extract_entities(text)
    intent, confidence, method = recognize_intent(text)
    slots = {}
    context_note = None

    content_entities = {k: v for k, v in entities.items() if k not in ("affirm",)}

    # 1. Fill a pending slot from the previous follow-up question
    if state["pending"] and intent in ("unsupported", state["pending"]["intent"]) or (
            state["pending"] and confidence < 1.0 and content_entities
            and intent not in ("greeting", "help")):
        pending = state["pending"]
        if content_entities:
            intent = pending["intent"]
            slots = {**pending["slots"], **content_entities}
            method = "dialogue context (answer to follow-up question)"
            context_note = f"Filled missing slot '{pending['missing']}' from your reply."
        state["pending"] = None

    # 2. Elliptical follow-up: "what about decision tree?"
    elif (re.search(FOLLOW_UP_PATTERN, text.lower()) or intent == "unsupported") \
            and state["last_intent"] and content_entities:
        intent = state["last_intent"]
        slots = {**state["slots"], **content_entities}
        method = "dialogue context (follow-up reuses previous intent)"
        context_note = f"Reused previous intent '{intent}' with new entities {content_entities}."
        state["pending"] = None

    else:
        state["pending"] = None
        slots = dict(entities)
        if intent == "unsupported" and content_entities.get("model") and content_entities.get("task"):
            intent, method = "model_suitability", "entity-based fallback (model + task found)"
        elif intent == "concept" and "concept" not in slots and content_entities.get("model"):
            slots["concept"] = content_entities["model"]

    if intent == "logic_query":
        reply = h_logic_query(slots, state, kb, text)
    elif intent == "proof_demo":
        reply = Reply(run_proof_demonstrations(), ["Ran the three built-in proof demonstrations."])
    else:
        reply = HANDLERS.get(intent, h_unsupported)(slots, state, kb)

    explanation_lines = [
        f"- Intent: {intent} (confidence {confidence:.2f}, method: {method})",
        f"- Entities/slots: {slots if slots else '{}'}",
    ]
    if context_note:
        explanation_lines.append(f"- Context: {context_note}")
    explanation_lines.append(f"- KB size: {len(kb.facts)} facts, {len(kb.rules)} rules")
    explanation_lines.append("- Reasoning steps:")
    explanation_lines.extend("    " + s for s in reply.steps)
    explanation = "\n".join(explanation_lines)

    if intent != "explain_last":
        state["last_explanation"] = explanation
        if not reply.ask:
            state["last_intent"] = intent
            state["slots"] = {k: v for k, v in slots.items() if k != "affirm"}

    if intent == "proof_demo":
        return reply.answer

    return f"{reply.answer}\n\n**How I reached this answer:**\n```\n{explanation}\n```"


# ------------------------------------------------------------
# 7. PROOF DEMONSTRATIONS (YES and NO examples)
# ------------------------------------------------------------

def build_demo_kb():
    kb = DOMAIN_KB.copy()
    src = "demo facts"
    kb.tell(("dataset", "sales_dataset"), src)
    kb.tell(("has_issue", "sales_dataset", "missing_values"), src)
    kb.tell(("dataset", "clean_hr_dataset"), src)
    kb.tell(("target", "churn"), src)
    kb.tell(("column_type", "churn", "categorical"), src)
    kb.tell(("target", "income"), src)
    kb.tell(("column_type", "income", "numerical"), src)
    kb.tell(("synthetic", "demo_synthetic"), src)
    kb.tell(("similarity_level", "demo_synthetic", "high"), src)
    kb.tell(("no_copied_identifiers", "demo_synthetic"), src)
    kb.tell(("synthetic", "noisy_synthetic"), src)
    kb.tell(("similarity_level", "noisy_synthetic", "low"), src)
    kb.tell(("no_copied_identifiers", "noisy_synthetic"), src)
    return kb


def run_proof_demonstrations():

    kb = build_demo_kb()
    out = ["## SynBot Proof Demonstrations",
           "Demo facts: dataset(sales_dataset), has_issue(sales_dataset, missing_values), "
           "dataset(clean_hr_dataset), target(churn), column_type(churn, categorical), "
           "target(income), column_type(income, numerical), synthetic(demo_synthetic), "
           "similarity_level(demo_synthetic, high), no_copied_identifiers(demo_synthetic), "
           "synthetic(noisy_synthetic), similarity_level(noisy_synthetic, low), "
           "no_copied_identifiers(noisy_synthetic)\n"]

    # Demo 1: forward chaining
    facts, derivations = forward_chain(kb)
    out.append("### Demo 1 — Forward chaining (data-driven)")
    out.append("```")
    for target in [("needs_cleaning", "sales_dataset"), ("apply_action", "sales_dataset", "imputation"),
                   ("task_for", "churn", "classification")]:
        rule, used, theta, it = derivations[target]
        out.append(f"[iter {it}] {fmt_atom(target)} ⇐ {rule.name} θ={fmt_theta(theta)} "
                   f"from {', '.join(fmt_atom(u) for u in used)}")
    yes_q = ("needs_cleaning", "sales_dataset")
    no_q = ("needs_cleaning", "clean_hr_dataset")
    out.append(f"Query {fmt_atom(yes_q)} in derived facts? {'YES' if yes_q in facts else 'NO'}")
    out.append(f"Query {fmt_atom(no_q)} in derived facts? {'YES' if no_q in facts else 'NO'} "
               "(clean_hr_dataset has no has_issue fact, so R7 never fires)")
    out.append(f"Total facts derived: {len(derivations)}")
    out.append("```")

    # Demo 2: backward chaining
    out.append("### Demo 2 — Backward chaining (goal-driven)")
    out.append("```")
    yes_goal = ("candidate_model", "churn", "logistic_regression")
    ans = backward_chain(kb, yes_goal)
    out.append(f"Goal {fmt_atom(yes_goal)} → {'YES' if ans else 'NO'}")
    if ans:
        out.extend(format_proof(ans[0][1]))
    no_goal = ("candidate_model", "income", "logistic_regression")
    ans_no = backward_chain(kb, no_goal)
    out.append(f"Goal {fmt_atom(no_goal)} → {'YES' if ans_no else 'NO'}")
    out.append("    task_for(income, regression) holds, but supports(logistic_regression, regression) "
               "is not in the KB, so R16 cannot be satisfied.")
    var_goal = ("candidate_model", "income", "?m")
    subs = [fmt_theta(b) for b, _ in backward_chain(kb, var_goal)]
    out.append(f"Goal {fmt_atom(var_goal)} substitutions: {', '.join(subs)}")
    out.append("```")

    # Demo 3: resolution refutation
    out.append("### Demo 3 — Resolution / proof by contradiction")
    out.append("```")
    for goal in [("usable_for_ml", "demo_synthetic"), ("usable_for_ml", "noisy_synthetic")]:
        proved, steps, _ = resolution_refutation(kb, goal)
        out.append(f"Goal {fmt_atom(goal)} → {'YES' if proved else 'NO'}")
        out.extend("    " + s for s in steps)
    out.append("```")

    return "\n".join(out)


# ------------------------------------------------------------
# 8. PUBLIC API (used by the integrated Gradio app)
# ------------------------------------------------------------

def ask_synbot(user_message):

    global synbot_chat_history, synbot_context

    if not user_message or not user_message.strip():
        return "Please enter a question."

    try:
        answer = synbot_respond(user_message)
    except Exception as error:
        answer = f"SynBot hit an internal error while reasoning: {error}"

    synbot_chat_history.append({"role": "user", "content": user_message.strip()})
    synbot_chat_history.append({"role": "assistant", "content": answer})
    synbot_context = {"turns": synbot_state["turns"], "last_intent": synbot_state["last_intent"]}

    if "log_activity" in globals():
        log_activity("SynBot Interaction", user_message[:100])

    return answer


def reset_synbot_chat():

    global synbot_chat_history, synbot_state

    synbot_chat_history = []
    synbot_state = new_dialogue_state()

    return "Conversation history cleared."


def make_chatbot(**kwargs):
    """Chatbot in 'messages' format across Gradio versions."""
    try:
        return gr.Chatbot(type="messages", **kwargs)
    except TypeError:
        return gr.Chatbot(**kwargs)


SYNBOT_TEST_QUERIES = [
    "Hello",                                             # greeting
    "How many rows does my dataset have?",               # factual (session)
    "What is TSTR?",                                     # factual (domain)
    "Is KNN suitable for regression?",                   # inference YES
    "Is logistic regression suitable for regression?",   # inference NO
    "What about decision tree?",                         # follow-up (context)
    "Is random forest suitable?",                        # missing information
    "classification",                                    # answer to follow-up
    "Does KNN need scaling?",                            # inference
    "Why?",                                              # explanation
    "Which metrics for classification?",                 # factual
    "prove candidate_model(churn, ?m)",                  # logic query NO (no target fact)
    "Is the synthetic data usable for ML?",              # resolution on session data
    "What can you infer?",                               # forward chaining
    "What's the weather in Paris today?",                # unsupported
]


def run_synbot_tests(queries=None, show_explanations=False):

    reset_synbot_chat()
    results = []

    for i, q in enumerate(queries or SYNBOT_TEST_QUERIES, 1):
        answer = ask_synbot(q)
        short = answer.split("\n\n**How I reached")[0]
        print(f"\n[{i}] USER: {q}")
        print(f"    INTENT: {synbot_state['last_intent'] if not synbot_state['pending'] else synbot_state['pending']['intent'] + ' (awaiting ' + synbot_state['pending']['missing'] + ')'}")
        print("    SYNBOT:", short.replace("\n", "\n            "))
        if show_explanations:
            print(answer[len(short):])
        results.append({"query": q, "answer": short})

    reset_synbot_chat()
    return pd.DataFrame(results)


# ------------------------------------------------------------
# 9. STANDALONE SYNBOT INTERFACE (kept for compatibility)
# ------------------------------------------------------------

with gr.Blocks(title="SynBot AI - SynData Arena") as synbot_interface:

    gr.Markdown("# SynBot AI (Offline Reasoning Engine)")

    chatbot = make_chatbot(label="SynBot Conversation", height=450)
    message_input = gr.Textbox(label="Ask SynBot", lines=2)

    with gr.Row():
        send_button = gr.Button("Send Message", variant="primary")
        clear_button = gr.Button("Clear Conversation")

    def chat_response(message, history):
        history = list(history or [])
        if not message or not message.strip():
            return history, ""
        answer = ask_synbot(message)
        history.append({"role": "user", "content": message})
        history.append({"role": "assistant", "content": answer})
        return history, ""

    send_button.click(chat_response, [message_input, chatbot], [chatbot, message_input])
    message_input.submit(chat_response, [message_input, chatbot], [chatbot, message_input])
    clear_button.click(lambda: (reset_synbot_chat(), [])[1], outputs=chatbot)


print("=" * 65)
print("SYNDATA ARENA - SYNBOT AI READY (OFFLINE)")
print("=" * 65)
print("Engine: First-order logic KB + unify / forward_chain / backward_chain / resolution")
print(f"Knowledge base: {len(DOMAIN_KB.facts)} facts, {len(DOMAIN_KB.rules)} rules")
print("Intent recognition: regex keywords + TF-IDF")
print("No external API is used.")

print("\nRunning built-in chatbot tests...")
synbot_test_results = run_synbot_tests()


# ############################################################
# NOTEBOOK CELL 12
# ############################################################

# ============================================================
# CELL 10: PDF REPORT GENERATION
# SynData Arena - Complete Project Report
# ============================================================

import os
import json
import pandas as pd
import numpy as np
from datetime import datetime

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    PageBreak,
    Image as ReportImage
)

# ------------------------------------------------------------
# 1. REPORT CONFIGURATION
# ------------------------------------------------------------

REPORT_DIR = os.path.join(BASE_DIR, "reports")
os.makedirs(REPORT_DIR, exist_ok=True)

PDF_REPORT_PATH = os.path.join(
    REPORT_DIR,
    "SynData_Arena_Complete_Report.pdf"
)

styles = getSampleStyleSheet()

styles.add(ParagraphStyle(
    name="ProjectTitle",
    parent=styles["Title"],
    fontSize=23,
    leading=30,
    alignment=TA_CENTER,
    textColor=colors.HexColor("#17365D"),
    spaceAfter=18
))

styles.add(ParagraphStyle(
    name="SectionHeading",
    parent=styles["Heading2"],
    fontSize=15,
    leading=19,
    textColor=colors.HexColor("#1F4E79"),
    spaceBefore=14,
    spaceAfter=8
))

styles.add(ParagraphStyle(
    name="NormalCustom",
    parent=styles["BodyText"],
    fontSize=9,
    leading=14,
    spaceAfter=6
))

styles.add(ParagraphStyle(
    name="SmallCustom",
    parent=styles["BodyText"],
    fontSize=7,
    leading=10
))


# ------------------------------------------------------------
# 2. SAFE VALUE CONVERSION
# ------------------------------------------------------------

def report_safe_value(value):

    if isinstance(value, (np.integer,)):
        return int(value)

    if isinstance(value, (np.floating,)):
        return round(float(value), 4)

    if isinstance(value, (np.bool_,)):
        return bool(value)

    if isinstance(value, (dict, list, tuple)):
        return json.dumps(
            value,
            default=str
        )

    if pd.isna(value):
        return "N/A"

    return str(value)


def report_paragraph(value):

    value = report_safe_value(value)

    value = str(value).replace("&", "&amp;")
    value = value.replace("<", "&lt;")
    value = value.replace(">", "&gt;")
    value = value.replace("\n", "<br/>")

    return Paragraph(
        value,
        styles["NormalCustom"]
    )


# ------------------------------------------------------------
# 3. TABLE BUILDER
# ------------------------------------------------------------

def create_report_table(data, col_widths=None):

    if not data:
        return None

    formatted_data = []

    for row in data:

        formatted_row = []

        for item in row:

            formatted_row.append(
                Paragraph(
                    str(report_safe_value(item)),
                    styles["SmallCustom"]
                )
            )

        formatted_data.append(formatted_row)

    table = Table(
        formatted_data,
        colWidths=col_widths,
        repeatRows=1
    )

    table.setStyle(TableStyle([

        ("BACKGROUND", (0, 0), (-1, 0),
         colors.HexColor("#17365D")),

        ("TEXTCOLOR", (0, 0), (-1, 0),
         colors.white),

        ("GRID", (0, 0), (-1, -1), 0.5,
         colors.grey),

        ("VALIGN", (0, 0), (-1, -1), "TOP"),

        ("LEFTPADDING", (0, 0), (-1, -1), 5),

        ("RIGHTPADDING", (0, 0), (-1, -1), 5),

        ("TOPPADDING", (0, 0), (-1, -1), 6),

        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),

        ("ROWBACKGROUNDS", (0, 1), (-1, -1),
         [colors.white, colors.HexColor("#EAF0F6")])

    ]))

    return table


# ------------------------------------------------------------
# 4. DATASET OVERVIEW
# ------------------------------------------------------------

def add_dataset_overview(story):

    story.append(
        Paragraph(
            "1. Original Dataset Overview",
            styles["SectionHeading"]
        )
    )

    if original_dataset is None:

        story.append(
            report_paragraph(
                "No original CSV dataset was uploaded."
            )
        )

        return

    df = original_dataset

    numeric_columns = df.select_dtypes(
        include=np.number
    ).columns.tolist()

    categorical_columns = df.select_dtypes(
        exclude=np.number
    ).columns.tolist()

    overview = [
        ["Property", "Value"],
        ["Total records", len(df)],
        ["Total columns", len(df.columns)],
        ["Numerical columns", len(numeric_columns)],
        ["Categorical columns", len(categorical_columns)],
        ["Missing values", int(df.isnull().sum().sum())],
        ["Duplicate rows", int(df.duplicated().sum())]
    ]

    story.append(create_report_table(overview))
    story.append(Spacer(1, 10))

    story.append(
        Paragraph(
            "Column Information",
            styles["Heading3"]
        )
    )

    column_data = [
        ["Column", "Data Type", "Missing Values"]
    ]

    for column in df.columns:

        column_data.append([
            column,
            str(df[column].dtype),
            int(df[column].isnull().sum())
        ])

    story.append(create_report_table(column_data))


# ------------------------------------------------------------
# 5. DATA CLEANING AND QUALITY
# ------------------------------------------------------------

def add_cleaning_section(story):

    story.append(
        Paragraph(
            "2. Data Cleaning and Quality Assessment",
            styles["SectionHeading"]
        )
    )

    if cleaned_dataset is None:

        story.append(
            report_paragraph(
                "Data cleaning has not been completed."
            )
        )

        return

    cleaning_info = report_data.get(
        "cleaning",
        {}
    )

    data = [
        ["Property", "Value"],
        ["Original records", len(original_dataset)
         if original_dataset is not None else "N/A"],
        ["Cleaned records", len(cleaned_dataset)],
        ["Remaining missing values",
         int(cleaned_dataset.isnull().sum().sum())],
        ["Remaining duplicates",
         int(cleaned_dataset.duplicated().sum())]
    ]

    for key, value in cleaning_info.items():

        if key not in ["details"]:
            data.append([key, value])

    story.append(create_report_table(data))

    if dataset_analysis_results:

        quality = dataset_analysis_results.get(
            "quality_score"
        )

        if quality is not None:

            story.append(
                report_paragraph(
                    f"Dataset quality score: {quality}"
                )
            )


# ------------------------------------------------------------
# 6. DATASET ANALYSIS AND GRAPHS
# ------------------------------------------------------------

def add_analysis_section(story):

    story.append(
        Paragraph(
            "3. Dataset Analysis",
            styles["SectionHeading"]
        )
    )

    if not dataset_analysis_results:

        story.append(
            report_paragraph(
                "Dataset analysis results are not available."
            )
        )

    else:

        story.append(
            report_paragraph(
                "Dataset analysis includes statistical summaries, "
                "column information, missing-value analysis and "
                "visual exploration."
            )
        )

        for key, value in dataset_analysis_results.items():

            if key in ["graphs", "figures"]:
                continue

            if isinstance(value, (str, int, float, np.number)):

                story.append(
                    report_paragraph(
                        f"{key}: {report_safe_value(value)}"
                    )
                )

    story.append(
        Paragraph(
            "Dataset Visualizations",
            styles["Heading3"]
        )
    )

    graph_paths = []

    if isinstance(generated_graphs, list):

        for graph in generated_graphs:

            if isinstance(graph, str) and os.path.exists(graph):
                graph_paths.append(graph)

    if graph_paths:

        for graph_path in graph_paths:

            try:

                story.append(
                    ReportImage(
                        graph_path,
                        width=6.0 * inch,
                        height=3.5 * inch,
                        kind="proportional"
                    )
                )

                story.append(Spacer(1, 10))

            except Exception as error:

                story.append(
                    report_paragraph(
                        f"Could not include graph: {error}"
                    )
                )

    else:

        story.append(
            report_paragraph(
                "No saved dataset visualization files were found."
            )
        )


# ------------------------------------------------------------
# 7. SYNTHETIC DATA GENERATION
# ------------------------------------------------------------

def add_synthetic_section(story):

    story.append(
        Paragraph(
            "4. Synthetic Data Generation",
            styles["SectionHeading"]
        )
    )

    if synthetic_dataset is None:

        story.append(
            report_paragraph(
                "Synthetic CSV data has not been generated."
            )
        )

        return

    generation_info = report_data.get(
        "generation",
        {}
    )

    data = [
        ["Property", "Value"],
        ["Generated records", len(synthetic_dataset)],
        ["Number of columns", len(synthetic_dataset.columns)],
        ["Missing values",
         int(synthetic_dataset.isnull().sum().sum())],
        ["Duplicate rows",
         int(synthetic_dataset.duplicated().sum())]
    ]

    if isinstance(generation_info, dict):

        for key, value in generation_info.items():

            if key not in [
                "path",
                "file_path"
            ]:

                data.append([key, value])

    story.append(create_report_table(data))


# ------------------------------------------------------------
# 8. SYNTHETIC QUALITY EVALUATION
# ------------------------------------------------------------

def add_quality_comparison(story):

    story.append(
        Paragraph(
            "5. Original vs Synthetic Data Quality",
            styles["SectionHeading"]
        )
    )

    if not synthetic_quality_results:

        story.append(
            report_paragraph(
                "Synthetic data quality evaluation is not available."
            )
        )

        return

    quality_data = [
        ["Evaluation", "Result"]
    ]

    for key, value in synthetic_quality_results.items():

        if isinstance(value, (str, int, float, np.number)):

            quality_data.append([
                key,
                report_safe_value(value)
            ])

    if len(quality_data) > 1:

        story.append(
            create_report_table(quality_data)
        )

    else:

        story.append(
            report_paragraph(
                json.dumps(
                    synthetic_quality_results,
                    indent=2,
                    default=str
                )
            )
        )


# ------------------------------------------------------------
# 9. MACHINE LEARNING RESULTS
# ------------------------------------------------------------

def add_ml_section(story):

    story.append(
        Paragraph(
            "6. Machine Learning Evaluation",
            styles["SectionHeading"]
        )
    )

    story.append(
        report_paragraph(
            "The platform supports Random Forest, Logistic or "
            "Linear Regression, Decision Tree and K-Nearest "
            "Neighbors depending on the detected prediction task."
        )
    )

    # Original results
    story.append(
        Paragraph(
            "Original Dataset Model Results",
            styles["Heading3"]
        )
    )

    if ml_results_original:

        original_rows = [
            ["Model", "Metrics"]
        ]

        for model, result in ml_results_original.items():

            original_rows.append([
                model,
                json.dumps(result, default=str)
            ])

        story.append(
            create_report_table(original_rows)
        )

    else:

        story.append(
            report_paragraph(
                "Original dataset ML results are not available."
            )
        )

    # Synthetic results
    story.append(
        Paragraph(
            "Synthetic Dataset Model Results (TSTR)",
            styles["Heading3"]
        )
    )

    if ml_results_synthetic:

        synthetic_rows = [
            ["Model", "Metrics"]
        ]

        for model, result in ml_results_synthetic.items():

            synthetic_rows.append([
                model,
                json.dumps(result, default=str)
            ])

        story.append(
            create_report_table(synthetic_rows)
        )

    else:

        story.append(
            report_paragraph(
                "Synthetic dataset ML results are not available."
            )
        )

    # Combined comparison
    if ml_comparison_results:

        story.append(
            Paragraph(
                "Model Comparison",
                styles["Heading3"]
            )
        )

        story.append(
            report_paragraph(
                json.dumps(
                    ml_comparison_results,
                    indent=2,
                    default=str
                )
            )
        )

    # Best model
    if best_model_result:

        story.append(
            Paragraph(
                "Best Model Recommendation",
                styles["Heading3"]
            )
        )

        story.append(
            report_paragraph(
                json.dumps(
                    best_model_result,
                    indent=2,
                    default=str
                )
            )
        )


# ------------------------------------------------------------
# 10. IMAGE ANALYSIS AND SYNTHETIC IMAGES
# ------------------------------------------------------------

def add_image_section(story):

    story.append(
        Paragraph(
            "7. Image Analysis and Synthetic Image Generation",
            styles["SectionHeading"]
        )
    )

    if image_analysis_result:

        story.append(
            report_paragraph(
                f"Image analysis: {image_analysis_result}"
            )
        )

    else:

        story.append(
            report_paragraph(
                "No image analysis results are available."
            )
        )

    if image_dataset_metadata:

        story.append(
            report_paragraph(
                f"Number of synthetic images generated: "
                f"{len(image_dataset_metadata)}"
            )
        )

        image_rows = [
            ["Image", "Prompt", "Source"]
        ]

        for item in image_dataset_metadata[:30]:

            image_rows.append([
                os.path.basename(
                    str(item.get("path", "Image"))
                ),
                item.get("prompt", "N/A"),
                item.get("source", "Uploaded image")
            ])

        story.append(
            create_report_table(image_rows)
        )


# ------------------------------------------------------------
# 11. PROJECT CONCLUSION
# ------------------------------------------------------------

def add_conclusion(story):

    story.append(
        Paragraph(
            "8. Conclusion",
            styles["SectionHeading"]
        )
    )

    conclusion = """
    SynData Arena provides an integrated environment for dataset
    analysis, automatic data cleaning, synthetic data generation
    and machine learning evaluation.

    The platform evaluates generated synthetic data by comparing
    its statistical characteristics with the original dataset.
    It also supports machine learning evaluation using models
    trained on original data and synthetic data.

    Image analysis and synthetic image generation are provided
    as separate capabilities. The results in this report reflect
    the modules that were actually executed during the session.
    """

    story.append(
        report_paragraph(conclusion)
    )


# ------------------------------------------------------------
# 12. GENERATE COMPLETE PDF REPORT
# ------------------------------------------------------------

def generate_pdf_report():

    story = []

    # Cover page
    story.append(Spacer(1, 1.0 * inch))

    story.append(
        Paragraph(
            "SYNDATA ARENA",
            styles["ProjectTitle"]
        )
    )

    story.append(
        Paragraph(
            "An AI-Powered Synthetic Data Generation "
            "and ML Testing Platform",
            styles["Heading2"]
        )
    )

    story.append(Spacer(1, 0.4 * inch))

    story.append(
        Paragraph(
            "Complete Project Report",
            styles["Heading1"]
        )
    )

    story.append(Spacer(1, 0.3 * inch))

    story.append(
        report_paragraph(
            f"Report generated: "
            f"{datetime.now().strftime('%d %B %Y, %I:%M %p')}"
        )
    )

    story.append(
        report_paragraph(
            f"Session ID: {SESSION_ID}"
        )
    )

    story.append(
        report_paragraph(
            f"Project Version: {PROJECT_VERSION}"
        )
    )

    story.append(PageBreak())

    # Report sections
    add_dataset_overview(story)

    add_cleaning_section(story)

    add_analysis_section(story)

    add_synthetic_section(story)

    add_quality_comparison(story)

    add_ml_section(story)

    add_image_section(story)

    add_conclusion(story)

    # Footer
    def add_page_footer(canvas, doc):

        canvas.saveState()

        canvas.setFont("Helvetica", 8)

        canvas.setFillColor(
            colors.HexColor("#666666")
        )

        canvas.drawString(
            0.65 * inch,
            0.4 * inch,
            "SynData Arena - Complete Project Report"
        )

        canvas.drawRightString(
            7.85 * inch,
            0.4 * inch,
            f"Page {doc.page}"
        )

        canvas.restoreState()

    # Create PDF
    document = SimpleDocTemplate(
        PDF_REPORT_PATH,
        pagesize=A4,
        rightMargin=0.55 * inch,
        leftMargin=0.55 * inch,
        topMargin=0.65 * inch,
        bottomMargin=0.7 * inch
    )

    document.build(
        story,
        onFirstPage=add_page_footer,
        onLaterPages=add_page_footer
    )

    report_data["pdf_report"] = {
        "path": PDF_REPORT_PATH,
        "generated_at": datetime.now().isoformat()
    }

    if "log_activity" in globals():
        log_activity(
            "PDF Report Generated",
            PDF_REPORT_PATH
        )

    return PDF_REPORT_PATH


# ------------------------------------------------------------
# 13. REPORT GENERATION INTERFACE
# ------------------------------------------------------------

def generate_report_interface():

    try:

        report_path = generate_pdf_report()

        return (
            report_path,
            "PDF report generated successfully!"
        )

    except Exception as error:

        return (
            None,
            f"Report generation failed: {str(error)}"
        )


with gr.Blocks(
    title="SynData Arena - PDF Report"
) as report_interface:

    gr.Markdown(
        """
        # SynData Arena - PDF Report
        Generate a complete report containing the results
        produced by the platform.
        """
    )

    generate_report_button = gr.Button(
        "Generate Complete PDF Report",
        variant="primary"
    )

    report_download = gr.File(
        label="Download Your PDF Report"
    )

    report_status = gr.Textbox(
        label="Report Status",
        interactive=False
    )

    generate_report_button.click(
        generate_report_interface,
        outputs=[
            report_download,
            report_status
        ]
    )


# ------------------------------------------------------------
# 14. MODULE STATUS
# ------------------------------------------------------------

print("=" * 65)
print("SYNDATA ARENA - PDF REPORT MODULE READY")
print("=" * 65)

print("Report format: PDF")
print("Report library: ReportLab")
print("Report directory:", REPORT_DIR)

print("\nIncluded sections:")
print("1. Project introduction")
print("2. Original dataset overview")
print("3. Data cleaning and quality")
print("4. Dataset analysis and graphs")
print("5. Synthetic data generation")
print("6. Original vs synthetic quality")
print("7. Machine learning evaluation")
print("8. Image analysis and generation")
print("9. Project conclusion")

print("\nAvailable function:")
print("generate_pdf_report()")

print("\nPDF report interface created successfully.")


# ############################################################
# NOTEBOOK CELL 13
# ############################################################

# ============================================================
# CELL 11: FINAL INTEGRATED SYNDATA ARENA APPLICATION
# ============================================================

import os
import json
import gradio as gr
import pandas as pd
import numpy as np
from types import SimpleNamespace

# ------------------------------------------------------------
# 1. VALIDATE REQUIRED MODULES
# ------------------------------------------------------------

required_functions = [
    "upload_csv",
    "clean_dataset",
    "analyze_dataset",
    "generate_synthetic_data",
    "evaluate_synthetic_quality",
    "plot_synthetic_comparison",
    "upload_image_file",
    "analyze_uploaded_image",
    "generate_synthetic_images",
    "run_ml_testing",
    "generate_synthetic_auto_charts",
    "ask_synbot",
    "reset_synbot_chat",
    "run_proof_demonstrations",
    "run_synbot_tests",
    "make_chatbot",
    "generate_pdf_report"
]

missing_functions = [
    name for name in required_functions
    if name not in globals()
]

if missing_functions:
    raise RuntimeError(
        "Some modules are missing. Run the earlier cells first: "
        + ", ".join(missing_functions)
    )

# ------------------------------------------------------------
# 2. HELPER FUNCTIONS
# ------------------------------------------------------------

def safe_json(value):

    def convert(obj):

        if isinstance(obj, (np.integer,)):
            return int(obj)

        if isinstance(obj, (np.floating,)):
            return float(obj)

        if isinstance(obj, (np.bool_,)):
            return bool(obj)

        if isinstance(obj, np.ndarray):
            return obj.tolist()

        if isinstance(obj, pd.DataFrame):
            return obj.to_dict(orient="records")

        if isinstance(obj, pd.Series):
            return obj.to_dict()

        if isinstance(obj, (list, tuple)):
            return [convert(x) for x in obj]

        if isinstance(obj, dict):
            return {
                str(k): convert(v)
                for k, v in obj.items()
            }

        if pd.isna(obj):
            return None

        return str(obj)

    try:
        return json.dumps(
            convert(value),
            indent=2,
            default=str
        )
    except Exception:
        return str(value)


def get_dataset_status():

    if original_dataset is None:
        return "No CSV dataset uploaded."

    return (
        f"Original dataset: {len(original_dataset)} rows, "
        f"{len(original_dataset.columns)} columns\n"
        f"Cleaned dataset: "
        f"{len(cleaned_dataset) if cleaned_dataset is not None else 0} rows\n"
        f"Synthetic dataset: "
        f"{len(synthetic_dataset) if synthetic_dataset is not None else 0} rows"
    )


# ------------------------------------------------------------
# 3. CSV UPLOAD AND AUTOMATIC ANALYSIS
# ------------------------------------------------------------

def app_upload_csv(file_path):

    if not file_path:
        return (
            "Please upload a CSV file.",
            None,
            "",
            gr.update(choices=[], value=None),
            ""
        )

    try:

        file_object = SimpleNamespace(name=file_path)

        summary, preview, dtypes = upload_csv(file_object)

        # Automatic cleaning
        clean_dataset(original_dataset)

        # Automatic dataset analysis
        analysis_output = analyze_dataset(cleaned_dataset)

        target_choices = list(cleaned_dataset.columns)

        analysis_summary = (
            "Dataset uploaded, cleaned and analysed successfully.\n\n"
            + get_dataset_status()
            + "\n\nAnalysis results:\n"
            + safe_json(dataset_analysis_results)
        )

        return (
            str(summary),
            preview,
            str(dtypes),
            gr.update(
                choices=target_choices,
                value=None
            ),
            analysis_summary
        )

    except Exception as error:

        return (
            f"CSV processing error: {error}",
            None,
            "",
            gr.update(choices=[], value=None),
            ""
        )


# ------------------------------------------------------------
# 4. SYNTHETIC CSV GENERATION
# ------------------------------------------------------------

def app_generate_synthetic(number_of_records):

    try:

        if cleaned_dataset is None:
            raise ValueError(
                "Upload and clean a CSV dataset first."
            )

        number_of_records = int(number_of_records)

        synthetic_df, synthetic_path = generate_synthetic_data(
            number_of_records
        )

        quality_results = evaluate_synthetic_quality(
            cleaned_dataset,
            synthetic_df
        )

        comparison_graphs = plot_synthetic_comparison(
            cleaned_dataset,
            synthetic_df
        )

        chart_paths, chart_reasons = generate_synthetic_auto_charts(
            synthetic_df
        )

        chart_text = "\n".join(
            f"Chart {i}: {reason}"
            for i, reason in enumerate(chart_reasons, 1)
        )

        status = (
            "Synthetic CSV generated successfully!\n\n"
            f"Generated records: {len(synthetic_df)}\n"
            f"Columns: {len(synthetic_df.columns)}\n"
            f"Saved file: {synthetic_path}\n\n"
            "Synthetic quality evaluation:\n"
            + safe_json(quality_results)
        )

        return (
            synthetic_df,
            synthetic_path,
            status,
            chart_paths,
            chart_text
        )

    except Exception as error:

        return (
            None,
            None,
            f"Synthetic generation failed: {error}",
            [],
            ""
        )


# ------------------------------------------------------------
# 5. ORIGINAL AND SYNTHETIC ML TESTING
# ------------------------------------------------------------

def app_run_ml(target_column, task_type):

    try:

        if cleaned_dataset is None:
            raise ValueError(
                "Upload and clean a CSV dataset first."
            )

        if not target_column:
            raise ValueError(
                "Please select a target column."
            )

        result = run_ml_testing(
            target_column=target_column,
            task_type=task_type
        )

        status = (
            "ML testing function executed.\n\n"
            f"Target column: {target_column}\n"
            f"Task type: {task_type}\n\n"
            "Returned results:\n"
            + safe_json(result)
            + "\n\nStored original results:\n"
            + safe_json(ml_results_original)
            + "\n\nStored synthetic results:\n"
            + safe_json(ml_results_synthetic)
            + "\n\nComparison results:\n"
            + safe_json(ml_comparison_results)
            + "\n\nBest model:\n"
            + safe_json(best_model_result)
        )

        return status

    except Exception as error:

        return f"ML testing failed: {error}"


# ------------------------------------------------------------
# 6. IMAGE UPLOAD AND ANALYSIS
# ------------------------------------------------------------

def app_upload_image(file_path):

    if not file_path:
        return None, "Please upload an image."

    try:

        file_object = SimpleNamespace(name=file_path)

        summary, preview = upload_image_file(file_object)

        caption = analyze_uploaded_image()

        status = (
            str(summary)
            + "\n\nImage analysis:\n"
            + str(caption)
        )

        return preview, status

    except Exception as error:

        return None, f"Image processing failed: {error}"


# ------------------------------------------------------------
# 7. SYNTHETIC IMAGE GENERATION
# ------------------------------------------------------------

def app_generate_images(number_of_images, prompt, strength):

    try:

        if uploaded_image is None:
            raise ValueError(
                "Upload an image before generating synthetic images."
            )

        new_paths, metadata_path = generate_synthetic_images(
            number_of_images=int(number_of_images),
            prompt=prompt if prompt.strip() else None,
            variation_strength=float(strength)
        )

        status = (
            "Synthetic image generation completed.\n\n"
            f"Images generated in this operation: {len(new_paths)}\n"
            f"Total generated images: {len(synthetic_image_paths)}\n"
            f"Metadata file: {metadata_path}"
        )

        return new_paths, status

    except Exception as error:

        return [], f"Image generation failed: {error}"


# ------------------------------------------------------------
# 8. SYNBOT CHAT
# ------------------------------------------------------------

def app_chat(message, history):

    history = list(history or [])

    if not message or not message.strip():
        return history, ""

    answer = ask_synbot(message)

    history.append({"role": "user", "content": message})
    history.append({"role": "assistant", "content": answer})

    return history, ""


def app_proof_demos():

    return run_proof_demonstrations()


def app_run_chat_tests():

    results = run_synbot_tests()

    lines = ["## SynBot Test Queries", ""]

    for i, row in results.iterrows():
        lines.append(f"**{i + 1}. {row['query']}**  ")
        lines.append(row["answer"].replace("\n", "  \n"))
        lines.append("")

    return "\n".join(lines)


def app_clear_chat():

    reset_synbot_chat()

    return []


# ------------------------------------------------------------
# 9. PDF REPORT
# ------------------------------------------------------------

def app_generate_report():

    try:

        report_path = generate_pdf_report()

        if not os.path.exists(report_path):
            raise FileNotFoundError(
                "PDF report was not created."
            )

        return (
            report_path,
            "Complete PDF report generated successfully."
        )

    except Exception as error:

        return (
            None,
            f"PDF generation failed: {error}"
        )


# ------------------------------------------------------------
# 10. BUILD FINAL GRADIO APPLICATION
# ------------------------------------------------------------

with gr.Blocks(
    title="SynData Arena",
    theme=gr.themes.Soft()
) as syndata_app:

    gr.Markdown(
        """
        # SynData Arena
        ### An AI-Powered Synthetic Data Generation and ML Testing Platform

        Analyse datasets, generate synthetic data, evaluate machine
        learning models, create synthetic images and interact with SynBot AI.
        """
    )

    # ========================================================
    # TAB 1: DASHBOARD
    # ========================================================

    with gr.Tab("Dashboard"):

        gr.Markdown("## Project Dashboard")

        dashboard_status = gr.Textbox(
            label="Current Project Status",
            value=get_dataset_status(),
            lines=5,
            interactive=False
        )

        refresh_dashboard = gr.Button(
            "Refresh Dashboard"
        )

        refresh_dashboard.click(
            get_dataset_status,
            outputs=dashboard_status
        )

        gr.Markdown(
            """
            **Platform Modules**

            - Dataset Upload and Analysis
            - Automatic Data Cleaning
            - Synthetic CSV Generation
            - Synthetic Image Generation
            - Original and Synthetic ML Testing
            - Automatic Synthetic Data Charts (3)
            - SynBot AI Assistant (offline logic engine)
            - PDF Report Generation
            """
        )

    # ========================================================
    # TAB 2: CSV UPLOAD
    # ========================================================

    with gr.Tab("CSV Upload"):

        gr.Markdown("## Upload Original Dataset")

        csv_file = gr.File(
            label="Upload CSV Dataset",
            file_types=[".csv"],
            type="filepath"
        )

        upload_csv_button = gr.Button(
            "Upload, Clean and Analyse",
            variant="primary"
        )

        csv_summary = gr.Textbox(
            label="Dataset Summary",
            lines=5
        )

        csv_preview = gr.Dataframe(
            label="Dataset Preview"
        )

        csv_dtypes = gr.Textbox(
            label="Column Data Types",
            lines=5
        )

        csv_analysis_status = gr.Textbox(
            label="Analysis and Cleaning Results",
            lines=12
        )

        target_column = gr.Dropdown(
            label="Select ML Target Column",
            choices=[],
            interactive=True
        )

        upload_csv_button.click(
            app_upload_csv,
            inputs=csv_file,
            outputs=[
                csv_summary,
                csv_preview,
                csv_dtypes,
                target_column,
                csv_analysis_status
            ]
        )

    # ========================================================
    # TAB 3: DATASET ANALYSIS
    # ========================================================

    with gr.Tab("Dataset Analysis"):

        gr.Markdown("## Dataset Analysis")

        analysis_button = gr.Button(
            "Run Dataset Analysis",
            variant="primary"
        )

        analysis_output = gr.JSON(
            label="Dataset Analysis Results"
        )

        analysis_button.click(
            lambda: dataset_analysis_results,
            outputs=analysis_output
        )

        gr.Markdown(
            "Dataset visualizations generated during analysis:"
        )

        analysis_gallery = gr.Gallery(
            label="Dataset Graphs",
            columns=2,
            height="auto"
        )

        def get_analysis_graphs():

            paths = []

            for item in generated_graphs:

                if isinstance(item, str) and os.path.exists(item):
                    paths.append(item)

            return paths

        analysis_button.click(
            get_analysis_graphs,
            outputs=analysis_gallery
        )

    # ========================================================
    # TAB 4: SYNTHETIC CSV GENERATION
    # ========================================================

    with gr.Tab("Synthetic CSV Generation"):

        gr.Markdown("## Generate Synthetic Dataset")

        record_count = gr.Slider(
            minimum=1,
            maximum=10000,
            step=1,
            value=500,
            label="Number of Synthetic Records"
        )

        generate_csv_button = gr.Button(
            "Generate Synthetic CSV",
            variant="primary"
        )

        synthetic_preview = gr.Dataframe(
            label="Synthetic Dataset Preview"
        )

        synthetic_download = gr.File(
            label="Download Synthetic CSV"
        )

        synthetic_status = gr.Textbox(
            label="Generation and Quality Results",
            lines=12
        )

        gr.Markdown(
            "### Automatic Synthetic Data Charts\n"
            "SynData Arena picks 3 charts based on the synthetic columns."
        )

        synthetic_chart_gallery = gr.Gallery(
            label="Auto-Selected Synthetic Charts",
            columns=3,
            height="auto"
        )

        synthetic_chart_reasons = gr.Textbox(
            label="Why These Charts Were Chosen",
            lines=4
        )

        generate_csv_button.click(
            app_generate_synthetic,
            inputs=record_count,
            outputs=[
                synthetic_preview,
                synthetic_download,
                synthetic_status,
                synthetic_chart_gallery,
                synthetic_chart_reasons
            ]
        )

    # ========================================================
    # TAB 5: IMAGE ANALYSIS
    # ========================================================

    with gr.Tab("Image Analysis"):

        gr.Markdown("## Upload and Analyse Image")

        image_file = gr.File(
            label="Upload Image",
            file_types=[
                ".jpg",
                ".jpeg",
                ".png"
            ],
            type="filepath"
        )

        analyse_image_button = gr.Button(
            "Analyse Uploaded Image",
            variant="primary"
        )

        original_image_preview = gr.Image(
            label="Uploaded Image"
        )

        image_analysis_status = gr.Textbox(
            label="Image Analysis Results",
            lines=6
        )

        analyse_image_button.click(
            app_upload_image,
            inputs=image_file,
            outputs=[
                original_image_preview,
                image_analysis_status
            ]
        )

    # ========================================================
    # TAB 6: SYNTHETIC IMAGE GENERATION
    # ========================================================

    with gr.Tab("Synthetic Image Generation"):

        gr.Markdown("## Generate Synthetic Images")

        image_count = gr.Number(
            label="Number of Images to Generate",
            value=3,
            precision=0
        )

        image_prompt = gr.Textbox(
            label="Generation Prompt (Optional)",
            placeholder="Describe the image variations you want..."
        )

        image_strength = gr.Slider(
            minimum=0.2,
            maximum=0.8,
            step=0.05,
            value=0.55,
            label="Variation Strength"
        )

        generate_images_button = gr.Button(
            "Generate Synthetic Images",
            variant="primary"
        )

        generated_image_gallery = gr.Gallery(
            label="Generated Synthetic Images",
            columns=3,
            height="auto"
        )

        image_generation_status = gr.Textbox(
            label="Image Generation Status",
            lines=5
        )

        generate_images_button.click(
            app_generate_images,
            inputs=[
                image_count,
                image_prompt,
                image_strength
            ],
            outputs=[
                generated_image_gallery,
                image_generation_status
            ]
        )

    # ========================================================
    # TAB 7: MACHINE LEARNING TESTING
    # ========================================================

    with gr.Tab("ML Testing"):

        gr.Markdown(
            """
            ## Machine Learning Testing

            Select a target column and run the ML engine.
            Original data testing and synthetic-data testing
            (TSTR) will be performed by the ML engine.
            """
        )

        ml_target = gr.Dropdown(
            label="Target Column",
            choices=[],
            interactive=True
        )

        ml_task = gr.Dropdown(
            label="Prediction Task",
            choices=[
                "auto",
                "classification",
                "regression"
            ],
            value="auto"
        )

        run_ml_button = gr.Button(
            "Run ML Testing",
            variant="primary"
        )

        ml_results_display = gr.Textbox(
            label="ML Testing and Model Comparison Results",
            lines=25
        )

        # Populate target choices from uploaded data
        def refresh_ml_targets():

            if cleaned_dataset is None:
                return gr.update(
                    choices=[],
                    value=None
                )

            return gr.update(
                choices=list(cleaned_dataset.columns),
                value=None
            )

        refresh_ml_button = gr.Button(
            "Refresh Target Columns"
        )

        refresh_ml_button.click(
            refresh_ml_targets,
            outputs=ml_target
        )

        run_ml_button.click(
            app_run_ml,
            inputs=[
                ml_target,
                ml_task
            ],
            outputs=ml_results_display
        )

    # ========================================================
    # TAB 8: SYNBOT AI
    # ========================================================

    with gr.Tab("SynBot AI"):

        gr.Markdown(
            """
            ## SynBot AI (Offline Reasoning Engine)
            Knowledge base + unification, forward chaining, backward
            chaining and resolution. No external API is used.

            Try: *Is KNN suitable for regression?* → *What about decision tree?* →
            *Why?* · *Is random forest suitable?* · *Does my data need cleaning?* ·
            *prove suitable_for(knn, ?t)* · *What can you infer?*
            """
        )

        synbot_chatbot = make_chatbot(
            label="SynBot Conversation",
            height=450
        )

        synbot_message = gr.Textbox(
            label="Ask SynBot",
            placeholder="Type your question here...",
            lines=2
        )

        with gr.Row():

            synbot_send = gr.Button(
                "Send",
                variant="primary"
            )

            synbot_clear = gr.Button(
                "Clear Conversation"
            )

        synbot_send.click(
            app_chat,
            inputs=[
                synbot_message,
                synbot_chatbot
            ],
            outputs=[
                synbot_chatbot,
                synbot_message
            ]
        )

        synbot_message.submit(
            app_chat,
            inputs=[
                synbot_message,
                synbot_chatbot
            ],
            outputs=[
                synbot_chatbot,
                synbot_message
            ]
        )

        synbot_clear.click(
            app_clear_chat,
            outputs=synbot_chatbot
        )

        with gr.Row():

            proof_button = gr.Button(
                "Run 3 Proof Demonstrations"
            )

            test_button = gr.Button(
                "Run SynBot Test Queries"
            )

        logic_output = gr.Markdown()

        proof_button.click(
            app_proof_demos,
            outputs=logic_output
        )

        test_button.click(
            app_run_chat_tests,
            outputs=logic_output
        )

    # ========================================================
    # TAB 9: PDF REPORT
    # ========================================================

    with gr.Tab("PDF Report"):

        gr.Markdown(
            """
            ## Complete Project Report

            Generate a PDF containing the available dataset,
            synthetic generation, quality evaluation,
            ML testing and image analysis results.
            """
        )

        report_button = gr.Button(
            "Generate Complete PDF Report",
            variant="primary"
        )

        report_file = gr.File(
            label="Download PDF Report"
        )

        report_status = gr.Textbox(
            label="Report Status",
            interactive=False
        )

        report_button.click(
            app_generate_report,
            outputs=[
                report_file,
                report_status
            ]
        )


# ------------------------------------------------------------
# 11. FINAL APPLICATION STATUS
# ------------------------------------------------------------

print("=" * 70)
print("SYNDATA ARENA - INTEGRATED APPLICATION CREATED")
print("=" * 70)

print("\nIntegrated modules:")
print("1. Dashboard")
print("2. CSV Upload")
print("3. Dataset Analysis")
print("4. Synthetic CSV Generation")
print("5. Image Analysis")
print("6. Synthetic Image Generation")
print("7. Machine Learning Testing")
print("8. SynBot AI")
print("9. PDF Report")

print("\nApplication is ready for integration testing.")
print("Public sharing is intentionally disabled at this stage.")

# Do not create a public URL yet.
syndata_app.launch(
    share=False,
    debug=False
)
