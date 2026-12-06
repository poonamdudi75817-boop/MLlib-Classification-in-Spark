# MLlib Classification Experimentation -- Adult Income Prediction

## Project Overview

This project uses Apache Spark and PySpark MLlib to build a
classification model with the Adult Income Dataset from the UCI Machine
Learning Repository. The goal is to predict whether a person's annual
income is \$50,000 or below (label 0), or above \$50,000 (label 1). The
project was completed in Google Colab using PySpark 4.0.5.

## Dataset

-   **Dataset:** Adult Income Dataset
-   **Source:** [UCI Machine Learning Repository --
    Adult](https://archive.ics.uci.edu/dataset/2/adult)
-   **Original data:** 32,561 rows and 15 columns
-   **After cleaning:** 30,139 rows
-   **After adding the label column:** 16 columns

### Data Preparation

1.  Loaded the dataset into a Spark DataFrame.
2.  Checked the rows, columns and data types.
3.  Removed extra spaces from text values.
4.  Replaced `?` missing-value markers with null values.
5.  Removed rows with missing `workclass`, `occupation` or
    `native_country`.
6.  Removed duplicate records.
7.  Created a `label` column: 0 for income of \$50K or below, and 1 for
    income above \$50K.
8.  Split the data into 80% training data and 20% testing data.

After cleaning, there were 30,139 rows: 24,239 training rows and 5,900
testing rows.

## Tools and Technologies

-   Python
-   Google Colab
-   Apache Spark / PySpark 4.0.5
-   Spark MLlib
-   Matplotlib for graphs

## Model and Pipeline

The classification algorithm is **Logistic Regression**. The
preprocessing pipeline includes: - **Imputer:** fills missing numerical
values. - **StringIndexer:** converts category text into numeric
indexes. - **OneHotEncoder:** encodes categorical features. -
**VectorAssembler:** combines features into one vector. -
**StandardScaler:** scales feature values. - **Logistic Regression:**
predicts the income class.

## Hyperparameter Tuning

Cross Validation was used to test these Logistic Regression settings:

  Parameter           Values
  ------------------- ----------------
  `regParam`          0.01, 0.1, 0.5
  `elasticNetParam`   0.0, 0.5, 1.0
  Folds               3
  Total model fits    27

## Model Results

The following values were recorded in the notebook outputs:

  Measure                Result
  -------------------- --------
  Original model AUC     0.9023
  Tuned model AUC        0.9015
  F1 Score               0.8406
  Accuracy               0.8468

The recorded original AUC (0.9023) was slightly higher than the tuned
model AUC (0.9015).

## Spark Performance Experiment

The notebook tested caching by running count operations repeatedly:

  Run                                   Time
  ------------------------- ----------------
  First run after caching     3.5603 seconds
  Second run                  0.6155 seconds
  Additional run 1            0.5726 seconds
  Additional run 2            0.6482 seconds
  Additional run 3            0.7532 seconds

These are the times recorded in this notebook run. Times can vary
depending on the Colab runtime and available resources.

Other recorded Spark details: - Spark version: `4.0.5` - Application ID:
`local-1796497642366` - Dataset partitions reported: `2` - Cleaned
dataset rows: `30,139`

### Spark UI Note

The Spark UI server returned HTTP status `200` when checked from inside
the notebook. However, the internal hostname and Colab proxy link did
not open successfully in the browser. Do not claim that a Spark UI
screenshot is included unless you capture one separately.

## Suggested GitHub Repository Structure

``` text
MLlib-Classification-Experiment/
├── README.md
├── Untitled0.ipynb
├── MLlib_Classification_Execution_Logs.txt
├── classification_results.csv
├── Performance_Graphs.png
└── screenshots/
    └── (add notebook output screenshots here)
```

Upload only files that you have actually saved. The cleaned dataset and
result files may need to be downloaded from Colab before adding them to
GitHub.

## How to Run

1.  Open [Google Colab](https://colab.research.google.com/).

2.  Upload or open `Untitled0.ipynb`.

3.  Install PySpark if needed:

    ``` python
    !pip install pyspark
    ```

4.  Run the notebook cells from top to bottom.

5.  Make sure the Adult dataset is available from the UCI link above, or
    upload the dataset if the notebook uses a local file path.

6.  Review the model results and performance graphs.

## Files to Include in Submission

-   Completed Jupyter notebook (`.ipynb`)
-   This `README.md`
-   `MLlib_Classification_Execution_Logs.txt`
-   Model result and graph files, if saved
-   Notebook output screenshots and Spark UI screenshots, if available
-   Written project report

## Conclusion

This project demonstrates how PySpark can be used to clean data, prepare
features, train a Logistic Regression model, tune parameters and
evaluate predictions. It also includes a performance experiment to
observe the effect of caching on repeated data operations.

## References

-   Dataset: [Adult -- UCI Machine Learning
    Repository](https://archive.ics.uci.edu/dataset/2/adult)
-   Framework: [Apache Spark](https://spark.apache.org/)

# MLlib-Classification-in-Spark
