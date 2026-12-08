# Passenger Survival Status in the Titanic Journey using Deep Learning

A binary classification Deep Learning project built with TensorFlow and Keras to predict whether a passenger survived the Titanic disaster using the `huge_1M_titanic.csv` dataset.

Dataset link: "https://www.kaggle.com/datasets/marcpaulo/titanic-huge-dataset-1m-passengers"

---

## Project Overview

This repository covers an end-to-end Deep Learning workflow—from preprocessing categorical and numerical passenger features to training a multi-layer Artificial Neural Network (ANN) with early stopping and deploying saved artifacts for standalone inference.

---

## Tech Stack

* **Deep Learning:** TensorFlow, Keras, Keras Tuner
* **Data Manipulation & Preprocessing:** Pandas, NumPy, Scikit-learn
* **Model & Transformer Serialization:** Pickle (`pickle`), HDF5 (`.h5`)
* **Environment:** Python, Jupyter Notebook / Google Colab / VS Code

---

## Repository Structure

Passenger-Survival-Status-in-the-Titanic-Journey-using-Deep-Learning/
│
├── DL_Project.ipynb        # Data preprocessing, encoding/scaling, ANN training, and           hyperparameter tuning
├── huge_1M_titanic.csv     # Titanic passenger dataset
├── label_encoder.pkl       # Fitted LabelEncoder for binary categorical columns
├── onehot_encoder.pkl      # Fitted OneHotEncoder for multi-class categorical columns
├── scaler_encoder.pkl      # Fitted StandardScaler for numerical feature standardization
├── requirements.txt        # Project dependencies
└── README.md               # Project documentation

Data Preprocessing PipelineTo prevent data leakage and ensure consistent transformations during inference, all encoders and scalers are fitted exclusively on the training set (x_train) and saved as .pkl files:Categorical 

Encoding:
LabelEncoder converts binary categorical attributes into numeric labels (0 / 1).
OneHotEncoder converts multi-category features into binary indicator columns.

Feature Scaling:StandardScaler standardizes input features to mean = 0 and standard deviation = 1, so high-magnitude features do not dominate gradient updates.

Dataset Splitting:Data is partitioned into training (x_train, y_train), validation (x_valid, y_valid), and testing sets to monitor generalization during training.

Neural Network Architecture
The model is implemented using the Keras Sequential API with ReLU-activated hidden layers and a Sigmoid output neuron for binary probability estimation:

Layer,Type,Units,Activation,Purpose
Hidden Layer 1,Dense,128,relu,"Accepts input features (input_shape=(x_train.shape[1],)) and learns high-level feature representations"
Hidden Layer 2,Dense,64,relu,Compresses and refines intermediate patterns
Hidden Layer 3,Dense,32,relu,Extracts compact non-linear feature combinations
Output Layer,Dense,1,sigmoid,Outputs survival probability between 0 and 1

Training & Compilation Configuration
Optimizer: Adam(learning_rate=0.01) (also benchmarked against SGD, RMSprop, AdamW, Adadelta, Adagrad, and Adamax using keras_tuner.RandomSearch)

Loss Function: binary_crossentropy

Evaluation Metric: accuracy

Regularization Callback: 
EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True) — halts training if validation loss stops improving for 5 consecutive epochs and restores the best weights.

Training Setup: Trained for 10 epochs with validation tracking on (x_valid, y_valid).

How to Run Locally
Clone the repository:
git clone [https://github.com/NidaEram/Passenger-Survival-Status-in-the-Titanic-Journey-using-Deep-Learning.git](https://github.com/NidaEram/Passenger-Survival-Status-in-the-Titanic-Journey-using-Deep-Learning.git)
cd Passenger-Survival-Status-in-the-Titanic-Journey-using-Deep-Learning

Create a virtual environment and install dependencies:
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt

Author
'Nida Eram'