import spacy
# from nltk.tokenize import sent_tokenize,word_tokenize

text = "There was an idea. To bring together, a group of remarkable people. To see if they could become something more. That we couldn't"

# sents = sent_tokenize(text)

# print(sents)

# print(s for s in sents)

nlp = spacy.load('en_core_web_sm')

doc = nlp(text)

for t in doc:
    print(t)