# 🧠 SentiScope – Sentiment Analysis Using Machine Learning

## 1. Project Description

SentiScope is a machine-learning-based sentiment analysis project that converts written opinions from social media posts, reviews, and other text into structured sentiment insights. It supports text analysis, CSV dataset processing, comparison of machine-learning models, performance visualizations, and explainable AI.

The system classifies text into sentiment categories available in the selected dataset. For datasets containing the usual three classes, the output is **Positive, Negative, or Neutral**.

## 2. Objectives

- Analyze text data and identify its sentiment.
- Clean and preprocess raw text before model training.
- Convert text into numerical features using TF-IDF.
- Train and compare multiple machine-learning algorithms.
- Select the best-performing model using Macro F1-score.
- Display model evaluation results and charts.
- Use LIME and SHAP to help explain model predictions.
- Demonstrate distributed text processing and aggregation with Apache Spark.
- Provide an interface for text analysis and dataset-based insights.

## 3. Technologies Used

| Area | Technologies |
|---|---|
| Programming language | Python |
| Data processing | Pandas, NumPy |
| Natural Language Processing | NLTK |
| Feature extraction | TF-IDF (scikit-learn) |
| Machine learning | Logistic Regression, Linear SVM, Naive Bayes, Random Forest |
| Explainable AI | LIME, SHAP |
| Big Data processing | Apache Spark (PySpark) |
| Interface and charts | Gradio, Plotly, Matplotlib, Seaborn |
| Model storage | Joblib |
| Dataset format | CSV |

## 4. Software Requirements

- Python 3.10 or later (a compatible Python environment is recommended).
- Jupyter Notebook or Google Colab.
- Internet connection when installing libraries or downloading NLTK resources.
- A computer with sufficient memory for the selected dataset and model training.
- Required Python packages:

```bash
pip install pandas numpy scikit-learn nltk matplotlib seaborn gradio joblib lime shap pyspark plotly
```

Some notebook cells install additional packages themselves. In Google Colab, run the notebook cells in order and upload the dataset when prompted.

## 5. Installation and Execution Instructions

### Option A: Google Colab

1. Open Google Colab: https://colab.research.google.com/
2. Upload `AnalyzerSentimentsTRW(2).ipynb` to Colab.
3. Open the notebook.
4. Run the cells sequentially, starting with the library installation cell.
5. When prompted, upload a CSV dataset containing text and sentiment-label columns.
6. Allow the notebook to preprocess the data, create TF-IDF features, train the models, and calculate evaluation metrics.
7. Run the explainable-AI and PySpark sections to view their outputs.
8. Run the interface-related cells to initialize the SentiScope interface.

### Option B: Jupyter Notebook

1. Install Python and Jupyter Notebook.
2. Save the project notebook and CSV dataset in your working folder.
3. Install the packages listed in the Software Requirements section.
4. Start Jupyter Notebook:

```bash
jupyter notebook
```

5. Open `AnalyzerSentimentsTRW(2).ipynb` and execute its cells from top to bottom.
6. Upload or provide the CSV dataset when requested.

### Deployed Interface

The project notebook includes this deployed application address:

https://analyzer-sentiment-analysis.onrender.com/

The hosted service may take some time to wake up if it has been idle.

> Note: The supplied notebook is a notebook-based workflow. The commands above explain how to execute that notebook; they do not assume that a separate `app.py` file is included in this repository.

## 6. Dataset Details

SentiScope accepts a CSV file containing text data and sentiment labels.

**Expected columns:**
- A text column named one of: `Text`, `Review`, `Tweet`, `Content`, or `Comment`.
- A sentiment column named one of: `Sentiment`, `Label`, `Polarity`, or `Class`.

Column names are matched without regard to capitalization or surrounding spaces. If the notebook cannot identify the columns, update the column mapping in the notebook.

**Dataset preparation performed by the notebook:**
- Removes rows with missing or empty text and labels.
- Removes duplicate text-label rows.
- Normalizes labels and maps common numeric labels (`0`, `1`, `2`, `-1`, `4`) to negative, neutral, and positive labels.
- Removes classes with fewer than two examples before stratified splitting.
- Cleans text by lowercasing, removing URLs, HTML tags, numbers and special characters, removing English stop words, and applying lemmatization.
- Splits the data into 80% training and 20% testing, using `random_state=42` and stratification.

**TF-IDF feature details from the notebook:**
- Maximum features: 15,000
- N-gram range: (1, 2)
- Training matrix shape: `(39665, 15000)`
- Testing matrix shape: `(9917, 15000)`
- Vocabulary size: `15000`

These shapes describe the reported run and may change when a different dataset or preprocessing configuration is used.

## 7. Model Evaluation Results

The following results are the reported evaluation scores for the four trained models.

| Model | Accuracy | Macro F1 |
|---|---:|---:|
| Logistic Regression | 0.8919 | 0.9039 |
| Linear SVM | **0.9110** | **0.9146** |
| Naive Bayes | 0.8777 | 0.8777 |
| Random Forest | 0.8632 | 0.8632 |

**Selected model: Linear SVM**, based on the highest reported Macro F1-score of **0.9146**.

The interface also displays model metrics and charts from its evaluation data. Values shown in a particular dashboard run may differ from the table above if the evaluation file, dataset, or training run is different.

## 8. Expected Output

After successful execution, the project is expected to provide:

- Sentiment predictions for entered text.
- Sentiment analysis of uploaded CSV data.
- Sentiment categories and prediction summaries based on the dataset labels.
- Comparison of Logistic Regression, Linear SVM, Naive Bayes, and Random Forest.
- Accuracy and Macro F1 evaluation results.
- Performance charts and model comparison visualizations.
- Saved trained model files in the `analyzer_models/` folder.
- A model evaluation file named `analyzer_metrics.csv`.
- LIME explanations for individual text predictions.
- SHAP feature-importance explanations for the Logistic Regression model.
- PySpark-based text cleaning and sentiment-label aggregation.

## 9. Project Files and Generated Artifacts

The notebook saves trained models in an `analyzer_models/` directory and evaluation metrics in `analyzer_metrics.csv`. The exact files present depend on which notebook cells have been executed.

## 10. Future Enhancements

- Support additional languages and larger social-media datasets.
- Improve model performance through further experimentation and tuning.
- Add more data sources and real-time sentiment monitoring.
- Extend explainability and reporting features.
- Improve scalability for larger datasets and distributed workloads.

---

**Project:** SentiScope – Sentiment Analysis Using Machine Learning for Large-Scale Social Media
