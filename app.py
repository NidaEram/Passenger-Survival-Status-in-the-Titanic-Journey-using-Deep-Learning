import streamlit as st
import pandas as pd
import pickle
from tensorflow.keras.models import load_model


st.title("Passenger Survival Chance in the Titanic Journey")

pclass=st.slider("Enter the Passenger Class for the User",1,3)

gender=st.selectbox("Enter the Passenger Gender",['male','female'])

sibsp=st.slider("Enter the Passenger total number of Sibling and Spouse",1,8)

parch=st.slider("Enter the Passenger total number of Parents and Child",0,6)

fare=st.number_input("Enter the Fare of Passenger")

embarked=st.selectbox("Enter the Passenger station from where they started the Journey",['Southampton','Chebourg','Queenstown'])

data=pd.DataFrame([{'Pclass':pclass,'Sex':gender,'SibSp':sibsp,'Parch':parch,'Fare':fare,'Embarked':embarked}])

if st .button('Data'):
    st.write(data)

model=load_model('model.h5')

with open("label_encoder.pkl" ,'rb') as file:
    label=pickle.load(file)

with open("onehot_encoder.pkl" ,'rb') as file:
    onehot=pickle.load(file)

with open("scaler_encoder.pkl" ,'rb') as file:
    scaler=pickle.load(file)

data['Sex']=label.transform(data['Sex'])

embarked=onehot.transform(data[['Embarked']])
embarked=pd.DataFrame(embarked,columns=onehot.get_feature_names_out())

data=pd.concat([data.drop(columns=['Embarked']),embarked],axis=1)

data[['Pclass','SibSp','Parch','Fare']]=scaler.transform(data[['Pclass','SibSp','Parch','Fare']])

y=model.predict(data)

y[0][0]

def Chance(y):
    if y>0.5:
        return ("The Passenger will Survive the Journey")
    else:
        return("The Passenger won't Sutvive the Journey")

if st.button("Predict Sutrvival Chance"):
    st.write("Probability of Passenger Survival Chance",y)
    st.write(Chance(y))


