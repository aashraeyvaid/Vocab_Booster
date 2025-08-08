import sqlite3
import pandas as pd
import numpy as np
import re
from concurrent.futures import ProcessPoolExecutor
import gensim

connector = sqlite3.connect('../Machine_Learning/AmazonReviewDataset/database.sqlite')
data = pd.read_sql_query('select * from Reviews', connector)

sorted_data = data.sort_values('ProductId', ascending=True)
deduped_data = sorted_data.drop_duplicates(subset=['ProductId', 'Time', 'Text', 'ProfileName'], keep='first', inplace=False)
deduped_data = deduped_data[deduped_data['HelpfulnessNumerator'] <= deduped_data['HelpfulnessDenominator']]

def cleanhtml(sentence):
    clean = re.compile("<.*?>")
    cleantext = re.sub(clean, ' ', sentence)
    return cleantext

def cleanpunc(sentence):
    cleaned = re.sub(r"[2!\'\"#]", '', sentence)
    cleaned = re.sub(r"[.,()\/]", ' ', cleaned)
    return cleaned

def process_sentence(sentence):
    filtered_sentence = []
    sentence = cleanhtml(sentence)
    for word in sentence.split():
        for filtered_word in cleanpunc(word).split():
            if filtered_word.isalpha():
                filtered_sentence.append(filtered_word.lower())
    return filtered_sentence

texts = deduped_data['Text'].tolist()

# Use ProcessPoolExecutor
with ProcessPoolExecutor(max_workers=7) as executor:
    list_of_sent = list(executor.map(process_sentence, texts))


#excel creation
# df = pd.DataFrame({'tokens': [' '.join(sent) for sent in list_of_sent]})
# df.to_excel('cleaned_texts.xlsx', index=False)
# print("Excel file saved.")

    

print(list_of_sent[0])

w2v_model=gensim.models.Word2Vec(list_of_sent,min_count=2,vector_size=100,workers=7)
w2v_model.save("word2vec.model")
