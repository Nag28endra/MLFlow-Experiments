import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.datasets import load_wine
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

mlflow.set_tracking_uri('http://127.0.0.1:5000/')

# load the dataset
data = load_wine()
X = data.data
y = data.target

# Split the training and testing data
X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=42)

# Define Parameters for RandomForest
max_depth = 10
n_estimators = 10


with mlflow.start_run():
    # create model object
    classifier = RandomForestClassifier(max_depth=max_depth,n_estimators=n_estimators)
    
    #train the model
    classifier.fit(X_train,y_train)

    # predict test set
    y_pred = classifier.predict(X_test)

    accuracy = accuracy_score(y_test,y_pred)

    # track the accuracy to mlfow using below syntax
    mlflow.log_metric('accuracy',accuracy)

    # log parameters of model
    mlflow.log_param('max_depth',max_depth)
    mlflow.log_param('n_estimators',n_estimators)

    # creating confusing matrix
    cm = confusion_matrix(y_test,y_pred)
    plt.figure(figsize=(6,6))
    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues',
        xticklabels=data.target_names,
        yticklabels=data.target_names
    )
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.title('Confusion Matrix')


    plt.savefig('confusion-matrix.png')


    # create artifacts in mlflow
    mlflow.log_artifact('confusion-matrix.png')
    mlflow.log_artifact(__file__)



    
