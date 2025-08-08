import pandas as pd
import gensim

w2v_model=gensim.models.Word2Vec.load("word2vec.model")

word=input("Enter word whose synonym you want:- ")
print(w2v_model.wv.most_similar(word)[0][0],'\n',w2v_model.wv.most_similar(word)[1][0],sep='')
