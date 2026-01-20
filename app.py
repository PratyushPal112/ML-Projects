import gradio as gr
import pandas as pd
import pickle
import numpy as np

#Load the model

with open('model.pkl','rb') as file:
    model=pickle.load(file)



#main Logic
def predict_diabetes(Pregnancies,Glucose,BloodPressure,SkinThickness,Insulin,BMI,DiabetesPedigreeFunction,Age):
    input_data=pd.DataFrame([[Pregnancies,Glucose,BloodPressure,SkinThickness,Insulin,BMI,DiabetesPedigreeFunction,Age]]
                            ,columns=['Pregnancies','Glucose','BloodPressure','SkinThickness','Insulin','BMI','DiabetesPedigreeFunction','Age'])
    prediction=model.predict(input_data)[0]
    if prediction == 1:
        return "The person is diabetic"
    else:
        return "The person is not diabetic"
    

inputs=[
    gr.Number(label="Pregnancies"),
    gr.Number(label="Glucose"),
    gr.Number(label="BloodPressure"),
    gr.Number(label="SkinThickness"),
    gr.Number(label="Insulin"),
    gr.Number(label="BMI"),
    gr.Number(label="DiabetesPedigreeFunction"),
    gr.Number(label="Age"),
]


#interface

app=gr.Interface(
    fn=predict_diabetes,
    inputs=inputs,
    outputs=gr.Textbox(label="Prediction"),
    title="Diabetes Prediction",
)



#Launch

app.launch()