import nltk
from nltk.corpus import stopwords

# nltk.download('stopwords')

text = "There was an idea. To bring together, a group of remarkable people. To see if they could become something more. That we couldn't"

def remove_stopwords(text: str):
    new_text = []
    for w in text.split():
        if w in stopwords.words('english'):
            new_text.append('')
        else:
            new_text.append(w)
            
    return " ".join(new_text)

print(text)
print(remove_stopwords(text))