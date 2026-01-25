import string,time

text = "There was an idea. To bring together, a group of remarkable people. To see if they could become something more. That we couldn't"

exclude = string.punctuation

def remove_punc(text):
    for ch in exclude:
        text = text.replace(ch,'')
    return text

print(text)

print(remove_punc(text))