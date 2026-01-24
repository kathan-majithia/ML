from textblob import TextBlob

text = "ceratin conditions during several genraions are odified in the same manenr"

tb = TextBlob(text)

print(tb.correct())