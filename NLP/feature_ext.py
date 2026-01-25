import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer

df = pd.DataFrame({'text':['people watch marvel','marvel watch marvel','people write comment','marvel write comment'],'output':[1,1,0,0]})

cv = CountVectorizer()

bow = cv.fit_transform(df['text'])

print("Vocabulary : ",cv.vocabulary_)

print(bow[0].toarray())

text = "marvel watch and write comment of marvel"

print(cv.transform([text]).toarray())