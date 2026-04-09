import nltk
import pandas as pd
import pickle
import streamlit as st
import re
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer


st.title('Streamlit Project')
st.write('News Classification')

nltk.download('stopwords')
words = stopwords.words("english")
stemmer = PorterStemmer()


#Open the file in binary read mode
with open('LogisticRegression.pickle','rb') as f:
    model=pickle.load(f)

#taking input from users
data= st.text_area("Enter News for classification")
if st.button('Submit'):
    d={'predict_news':[data]}
    df= pd.DataFrame(d)

    
    df['predict_news'] = list(map(lambda x: " ".join([i for i in x.lower().split() if i not in words]), df['predict_news']))
    df['predict_news'] = df['predict_news'].apply(lambda x: " ".join([stemmer.stem(i) for i in re.sub("[^a-zA-Z]", " ", x).split() if i not in words]).lower())

    predict_news_catagory = model.predict(df['predict_news'])
    st.write( predict_news_catagory)
