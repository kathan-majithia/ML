import emoji

text = "Congratulations 🎊 👏 💐"

print(text)

print(text.encode('utf-8'))

print("New method : ",emoji.demojize(text))