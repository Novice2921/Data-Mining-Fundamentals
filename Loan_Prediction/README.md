# 1. What does the report have?

This report goes through the tutorial on how to run the github repository consisting of running a python program that uses Machine Learning and Deep Learning algorithms on a dataset with a train/test split approach to go through patterns and determine the efficiency of these algorithms based on these conditions. These are the following algorithms I decided to use:
K-Nearest Algorithm
Random Forest
Support Vector Machine
Long Short Term Memory

# 2. How did I obtain the dataset?
The dataset was taken from Kaggle, and consists of over 600+ records of various factors about customers who were eligible for loan or not. Such dataset was filtered in terms of columns to study from, standardized after  train/test split and then performed a 10-fold algorithm in order to find out values and determine an average as accurate as possible.

Kaggle URL for the dataset: https://www.kaggle.com/datasets/avineshprabhakaran/loan-eligibility-prediction

# 3. Algorithm overview
- K-Nearest Neighbours: This type of algorithm groups data based on the similarity, hence the name “Nearest Neighbours” where K is a random number.
- Random Forest: This algorithm reads in all the patterns and forms nodes with them based on their uniqueness. This helps us label newer data better as it goes through established pattern nodes.
- Support Vector Machine: This algorithm uses a vector in order to make a distinction between data in order to consider them into separate classes or patterns. Such type of distinction helps us eliminate outliers and easier distinction.
- Long Short Term Memory: This algorithm has lots of smaller intervals that can give it a time advantage over other learning algorithms as it could have so many intervals, it could also go through larger samples of data and thus learn and detect patterns easier.

# 4. Implementation
The program will read the dataset, which is a CSV file of a dataset taken from Kaggle, and then that dataset with have its columns filtered in order to study only the binary classified models that also serve as attributes. 
After the columns are filtered, the dataset is split into training and testing where the algorithms are only applied on the training dataset through a 10-iteration looped Stratified K-fold Algorithm. In order to determine the performance, there are defined metrics that will be calculated for each algorithm and compared with each other after each iteration.

# 5. Method Description
The performance of the algorithms is evaluated using the values of various metrics such as TP, TN, FP, FN, Accuracy, Precision, F1, FPR, FNR, Specificity, Balanced Accuracy, TSS, HSS, ROC, AUC. These metrics are calculated in a 10-iteration loop Stratified K-Fols Algorithm and then the values are displayed as followed:
Tabular Values of all metrics by each algorithms after each iteration. (10 tables)
Tabular Values of metrics for each algorithm across all iterations.(4 tables)
Tabular Values of average of metrics for each algorithm. (1 table)

# 6. How to run the program?
Once the repository has been cloned and python environment has been setup, follow these steps to run the program:
    
    cd Loan_Prediction
    python3 loan_predictor_ml.py

Unlike the `bf_apriori_fp.py`'s program, this program will not ask you for an input. Rather, it will start going through the CSVfile and will state bunch of runtime texts, which do not have to be worried about. The program will show in a tabular format, the value of all metrics by the 4 Machine Learning algorithms for 10 iterations, followed by an overview of all the values in 4 tables, and then the ROC-AUC graphs of each of the algorithms, that look similar to the outputs shown in the `Screenshots` folder.

# 7. Overall Performance and Conclusion
Comparing the average values of the metrics, each of these algorithms are really similar to each other in this dataset. They have almost identical accuracy and error rate (difference of at most 0.01). So it is difficult to make any distinction between which method is more efficient. In order to determine that, there might need to be way more records, since this dataset only has over 600+. However, this doesnt mean that this test is invalid, as it also tells us how incredibly efficient and important these algorithms are in not just the context of this program, but Machine Learning in general. Although there are some things that I would like to improvise on in the near future:

- I would like to try this on a non Binary dataset. Even though Binary classification helps us prevent making a mess of our dataset, I would like to perform such operations on a larger set of patterns and test out the accuracy of these algorithms on an even larger dataset. I would also likely try out other algorithms and maybe even more metrics and iterations in order to come to a definitive conclusion about which algorithm works better in such circumstances.
