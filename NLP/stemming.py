import nltk
from nltk.stem.porter import PorterStemmer
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

# nltk.download('wordnet')

wl = WordNetLemmatizer()

ps = PorterStemmer()

def stem_words(text):
    return " ".join([ps.stem(word) for word in text.split()])

text = "There was an idea. To bring together, a group of remarkable people. To see if they could become something more. That we couldn't"

print(text)

print("Porter Steaming : ",stem_words(text))

sen = nltk.word_tokenize(text)
for w in sen:
    if w in ",.;?!":
        sen.remove(w)
        
print("Lemmatization normal : ",end="")
        
# for w in sen:
#     print(wl.lemmatize(sen))

lem = [wl.lemmatize(w) for w in word_tokenize(text)]
print(" ".join(lem))

lemv = [wl.lemmatize(w,pos='v') for w in word_tokenize(text)]
print("Lemmatization verb : "," ".join(lemv))