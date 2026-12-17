import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, GridSearchCV, train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve, brier_score_loss, auc
import matplotlib.pyplot as plt
from keras.models import Sequential
from keras.layers import LSTM, Dense, Dropout
from keras.optimizers import Adam

#I use all the columns that have binary values like 0/1, True/False, Yes/No or some other binary combo while also making sure to have as much appropriate fields as possible
loan = pd.read_csv('./CSVfile/Loan_Eligibility_Prediction.csv', usecols=['Customer_ID', 'Gender', 'Married', 'Dependents', 'Education', 'Self_Employed', 'Applicant_Income', 'Coapplicant_Income', 'Loan_Amount', 'Loan_Amount_Term', 'Credit_History', 'Loan_Status'])

#This is for converting all the binary fields that arent 0/1 into 0.1 using Label Encoder. 
binary_columns = ['Gender', 'Married', 'Education', 'Self_Employed', 'Loan_Status']
label_encoder = LabelEncoder()
#This finds all the unique values and maps them to binary, so Yes/No, True/False and likewise would become 0/1 and easy to count and group into
for col in binary_columns: loan[col] = label_encoder.fit_transform(loan[col])

#The remaining columns here will be used to study for patterns and improve the prediction rate of the model
features = loan.drop(columns=['Customer_ID', 'Loan_Status'])
#Since this is the final decision whether to approve the loan or not based on all the features, I will consider this as a label
labels = loan['Loan_Status']

#10% test split with stratification
features_train_all, features_test_all, labels_train_all, labels_test_all = train_test_split(features, labels, test_size=0.1,random_state=21, stratify=labels)

#Reset indices
for dataset in [features_train_all, features_test_all, labels_train_all, labels_test_all]:
    dataset.reset_index(drop=True, inplace=True)

#Standardize based ONLY on training data
train_mean = features_train_all.mean()
train_std  = features_train_all.std(ddof=0)

features_train_all_std = (features_train_all - train_mean) / train_std
features_test_all_std  = (features_test_all - train_mean) / train_std

#This is the setup for the K-Nearest Neighbours algorithm
knn_params = {"n_neighbors": list(range(1,16))}
knn_model = KNeighborsClassifier()
knn_cv = GridSearchCV(knn_model, knn_params, cv=10, n_jobs=-1)
knn_cv.fit(features_train_all_std, labels_train_all)
best_n_neighbors = knn_cv.best_params_['n_neighbors']
print("Best KNN n_neighbors:", best_n_neighbors)

#This is the setup for the Random Forest algorithm
random_forest_parameters = {
    "n_estimators": [10,20,30,40,50,60,70,80,90,100],
    "min_samples_split": [2,4,6,8,10]
}
random_forest_model = RandomForestClassifier(random_state=21)
rf_cv = GridSearchCV(random_forest_model, random_forest_parameters, cv=10, n_jobs=-1)
rf_cv.fit(features_train_all_std, labels_train_all)
best_parameters_random_forest = rf_cv.best_params_
print("Best RF params:", best_parameters_random_forest)

#This is the search for the Support Vector Machine Algorithm
svm_parameters = {"kernel": ["linear"], "C": list(range(1,11))}
svm_model = SVC(probability=True)
svm_gridsearch = GridSearchCV(svm_model, svm_parameters, cv=10, n_jobs=-1)
svm_gridsearch.fit(features_train_all_std, labels_train_all)
best_parameters_svm = svm_gridsearch.best_params_
print("Best SVM params:", best_parameters_svm)

#This function is for calculating all the necessary metrics: TP, TN, FP, FN, TPR, TNR, FPR, FNR, Precision, F!_Measure, Accuracy, Error_rate, BACC, TSS, HSS
def calc_metrics(cm):
    TP, FN = cm[0][0], cm[0][1]
    FP, TN = cm[1][0], cm[1][1]

    TPR = TP / (TP + FN) if (TP + FN) > 0 else 0
    TNR = TN / (TN + FP) if (TN + FP) > 0 else 0
    FPR = FP / (TN + FP) if (TN + FP) > 0 else 0
    FNR = FN / (TP + FN) if (TP + FN) > 0 else 0
    Precision = TP / (TP + FP) if (TP + FP) > 0 else 0
    F1_measure = 2*TP/(2*TP + FP + FN) if (2*TP + FP + FN) > 0 else 0
    Accuracy = (TP + TN) / (TP + TN + FP + FN)
    Error_rate = (FP + FN) / (TP + TN + FP + FN)
    BACC = (TPR + TNR)/2
    TSS = TPR - FPR
    HSS = 2*(TP*TN - FP*FN) / ((TP + FN)*(FN + TN) + (TP + FP)*(FP + TN)) if ((TP + FN)*(FN + TN) + (TP + FP)*(FP + TN)) !=0 else 0

    return [TP, TN, FP, FN, TPR, TNR, FPR, FNR, Precision, F1_measure, Accuracy, Error_rate, BACC, TSS, HSS]

#This function  gets some additional metrics like the brier score loss, ROC/AUC
def get_metrics(model, features_train, features_test, labels_train, labels_test, LSTM_flag):
    metrics = []

    if LSTM_flag == 1:
        Xtrain, Xtest, ytrain, ytest = map(np.array, [features_train, features_test, labels_train, labels_test])
        Xtrain_reshaped = Xtrain.reshape(len(Xtrain), Xtrain.shape[1], 1)
        Xtest_reshaped = Xtest.reshape(len(Xtest), Xtest.shape[1], 1)

        model.fit(Xtrain_reshaped, ytrain, epochs=50, validation_data=(Xtest_reshaped, ytest), verbose=0)
        predict_prob = model.predict(Xtest_reshaped)
        pred_labels = (predict_prob > 0.5).astype(int)

        cm = confusion_matrix(ytest, pred_labels, labels=[1, 0])
        lstm_brier_score = brier_score_loss(ytest, predict_prob)
        lstm_roc_auc = roc_auc_score(ytest, predict_prob)
        lstm_acc_by_package = model.evaluate(Xtest_reshaped, ytest, verbose=0)[1] 

        metrics.extend(calc_metrics(cm))
        metrics.extend([lstm_brier_score, lstm_roc_auc, lstm_acc_by_package])

    else:
        model.fit(features_train, labels_train)
        predicted = model.predict(features_test)
        cm = confusion_matrix(labels_test, predicted, labels=[1, 0])
        model_brier_score = brier_score_loss(labels_test, model.predict_proba(features_test)[:,1])
        model_roc_auc = roc_auc_score(labels_test, model.predict_proba(features_test)[:,1])
        acc_by_package = model.score(features_test, labels_test)

        metrics.extend(calc_metrics(cm))
        metrics.extend([model_brier_score, model_roc_auc, acc_by_package])

    return metrics

#Using the Stratified K-Fold Algorithm, we use about 10 folds to get the values of the respective metrics with each algorithm
cv_stratified = StratifiedKFold(n_splits=10, shuffle=True, random_state=21)
metric_columns = ['TP', 'TN', 'FP', 'FN', 'TPR', 'TNR', 'FPR', 'FNR', 'Precision', 'F1_measure', 'Accuracy', 'Error_rate', 'BACC', 'TSS', 'HSS', 'Brier_score', 'AUC', 'Acc_by_package_fn']

#Initializing the lists to store metric values per algorithm
knn_metrics_list, random_forest_metrics_list, svm_metrics_list, lstm_metrics_list = [], [], [], []

for iter_num, (train_index, test_index) in enumerate(cv_stratified.split(features_train_all_std, labels_train_all), start=1):
    features_train, features_test = features_train_all_std.iloc[train_index, :], features_train_all_std.iloc[test_index,:]
    labels_train, labels_test = labels_train_all[train_index], labels_train_all[test_index]

    #We have the instance of the models above, now we initialize the models and pass data to it
    knn_model = KNeighborsClassifier(n_neighbors=best_n_neighbors)
    random_forest_model = RandomForestClassifier(min_samples_split=best_parameters_random_forest['min_samples_split'], n_estimators=best_parameters_random_forest['n_estimators'])
    svm_model = SVC(C=best_parameters_svm['C'], kernel='linear', probability=True)
    lstm_model = Sequential()
    lstm_model.add(LSTM(64, activation='relu', input_shape=(features_train.shape[1], 1), return_sequences=False))
    lstm_model.add(Dense(1, activation='sigmoid'))
    lstm_model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])

    knn_metrics = get_metrics(knn_model, features_train, features_test, labels_train, labels_test, 0)
    random_forest_metrics = get_metrics(random_forest_model, features_train, features_test, labels_train, labels_test, 0)
    svm_metrics = get_metrics(svm_model, features_train, features_test, labels_train, labels_test, 0)
    lstm_metrics = get_metrics(lstm_model, features_train, features_test, labels_train, labels_test, 1)

    knn_metrics_list.append(knn_metrics)
    random_forest_metrics_list.append(random_forest_metrics)
    svm_metrics_list.append(svm_metrics)
    lstm_metrics_list.append(lstm_metrics)

    all_metrics_list = pd.DataFrame([knn_metrics, random_forest_metrics, svm_metrics, lstm_metrics], columns=metric_columns, index=['KNN','RF','SVM','LSTM'])

    #This statement shows the values of the metrics per algorithm per iteration
    print('\nMetrics for all Algorithms in Iteration', iter_num, '\n')
    print(round(all_metrics_list, 2))

#Now lets show the values of the metrics of all algorithms's 10 iterations separately as 4 tables instead of 10
iteration_index = ['loop1', 'loop2', 'loop3', 'loop4', 'loop5', 'loop6', 'loop7', 'loop8', 'loop9', 'loop10']
algorithm_name = ['KNN', 'Random_Forest', 'SVM', 'LSTM']
#Creating a list for each algorithm separately
knn_metrics_overall = pd.DataFrame(knn_metrics_list, columns = metric_columns, index = iteration_index)
random_forest_metrics_overall = pd.DataFrame(random_forest_metrics_list, columns = metric_columns, index = iteration_index)
svm_metrics_overall = pd.DataFrame(svm_metrics_list, columns = metric_columns, index = iteration_index)
lstm_metrics_overall = pd.DataFrame(lstm_metrics_list, columns = metric_columns, index = iteration_index)

for i, metrics in enumerate([knn_metrics_overall, random_forest_metrics_overall, svm_metrics_overall, lstm_metrics_overall], start=1):
    print('\nValues of Metrics in all iterations for Algorithm', algorithm_name[i-1], '\n')
    print(round(metrics, 2))

#This below block is to display the avergae value of each metric per algorithm
#Starting with calculating the average of all metris for each algorithm
knn_metrics_average = knn_metrics_overall.mean()
random_forest_metrics_average = random_forest_metrics_overall.mean()
svm_metrics_average = svm_metrics_overall.mean()
lstm_metrics_average = lstm_metrics_overall.mean()

overall_average_metrics = pd.DataFrame({'KNN': knn_metrics_average, 'RF': random_forest_metrics_average, 'SVM': svm_metrics_average, 'LSTM': lstm_metrics_average}, index = metric_columns)

print('\nAverage Value of all Metrics for each Algorithm\n')
print(round(overall_average_metrics, 2))

#This bock computes the ROC curve line for all the algorithms
#1. KNN
knn_model = KNeighborsClassifier(n_neighbors=best_n_neighbors)
knn_model.fit(features_train_all_std, labels_train_all)
y_score = knn_model.predict_proba(features_test_all_std)[:, 1]
fpr, tpr, _ = roc_curve(labels_test_all, y_score)
roc_auc = auc(fpr, tpr)

plt.figure(figsize=(8, 8))
plt.plot(fpr, tpr, color='darkorange', lw=2, label='ROC curve (area = {:.2f})'.format(roc_auc))
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('KNN ROC Curve')
plt.legend(loc='lower right')
plt.show()

#2. Random Forest
random_forest_model = RandomForestClassifier(min_samples_split=best_parameters_random_forest['min_samples_split'], n_estimators=best_parameters_random_forest['n_estimators'])
random_forest_model.fit(features_train_all_std, labels_train_all)
y_score_rf = random_forest_model.predict_proba(features_test_all_std)[:, 1]
fpr_random_forest, tpr_random_forest, _ = roc_curve(labels_test_all, y_score_rf)
roc_auc_rf = auc(fpr_random_forest, tpr_random_forest)

plt.figure()
plt.plot(fpr_random_forest, tpr_random_forest, color="darkorange", label="Random Forest ROC curve (area = {:.2f})".format(roc_auc_rf))
plt.plot([0, 1], [0, 1], color="navy", linestyle="--")
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("Random Forest ROC Curve")
plt.legend(loc="lower right")
plt.show()

#3. SVM
svm_model = SVC(C=best_parameters_svm['C'], kernel='linear', probability=True)
svm_model.fit(features_train_all_std, labels_train_all)
y_score_svm = svm_model.predict_proba(features_test_all_std)[:, 1]
fpr_svm, tpr_svm, _ = roc_curve(labels_test_all, y_score_svm)
roc_auc_svm = auc(fpr_svm, tpr_svm)

plt.figure()
plt.plot(fpr_svm, tpr_svm, color="darkorange", label="AUC (area = {:.2f})".format(roc_auc_svm))
plt.plot([0, 1], [0, 1], color="navy", linestyle="--")
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("SVM ROC Curve")
plt.legend(loc="lower right")
plt.show()


#4. LSTM
lstm_model = Sequential()
lstm_model.add(LSTM(64, activation='relu', input_shape=(features_train.shape[1], 1), return_sequences=False))
lstm_model.add(Dense(1, activation='sigmoid'))
lstm_model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])

#Covering the data into a numpy array
X_train_array = features_train_all_std.to_numpy()
X_test_array = features_test_all_std.to_numpy()
Y_train_array = labels_train_all.to_numpy()
Y_test_array = labels_test_all.to_numpy()

#Reshaping the data
input_shape = X_train_array.shape
input_train = X_train_array.reshape(len(X_train_array), input_shape[1], 1)
input_test = X_test_array.reshape(len(X_test_array), input_shape[1], 1)
output_train = Y_train_array
output_test = Y_test_array

lstm_model.fit(input_train, output_train, epochs=50, validation_data=(input_test, output_test), verbose=0)
predict_lstm = lstm_model.predict(input_test)
fpr_lstm, tpr_lstm, _ = roc_curve(labels_test_all, predict_lstm)
roc_auc_lstm = auc(fpr_lstm, tpr_lstm)

plt.figure()
plt.plot(fpr_lstm, tpr_lstm, color="darkorange", label="AUC (area = {:.2f})".format(roc_auc_lstm))
plt.plot([0, 1], [0, 1], color="navy", linestyle="--")
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("LSTM ROC Curve")
plt.legend(loc="lower right")
plt.show()