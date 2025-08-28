from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv
from sklearn.metrics.pairwise import cosine_similarity #cosine_similarity hum use krty hein 2 emddings k darmyan similarity nikalny k liye 
import numpy as np
load_dotenv()
embedding = OpenAIEmbeddings(model = 'text-embedding-3-large', dimensions = 300 )

documents = [
    "Babar Azam ko duniya ke best batsmen mein se ek mana jata hai, unki cover drive world-class hoti hai.",
    "Shaheen Afridi fast bowling ka ek strong pillar hai, new ball se wickets lena unka style hai.",
    "Shadab Khan ek brilliant all-rounder hai jo batting, bowling aur fielding mein equally acha hai.",
    "Mohammad Rizwan apni consistency aur fighting spirit ke liye mashhoor hai, khas taur pe T20 cricket mein.",
    "Fakhar Zaman ek explosive opener hai jo apni attacking batting se opposition ko pressure mein dal deta hai."
]

query = 'tell me about Fakhar Zaman'

doc_embeddings = embedding.embed_documents(documents)
query_embedding = embedding.embed_query(query)
scores = cosine_similarity([query_embedding], doc_embeddings)[0]       #[0] is liye use hoa k pehly yah 2D list mein tha ab yah [0] sy single list mein answer ayy ga 
index , score = sorted(list(enumerate(scores)),key=lambda x:x[1])[-1] 
 # pehly enumerate bnana he k jis mein embeddings hongi ub ko ek manually index de dena phir list mein daal dena phir ussy sort kr lena using lambda function k like is time embedding mein
 # 2 cheezein hein ek index or doosra vectore number [1]means k vector number k base prr hum ny sorting krli he phir baad mein [-1] is liye lagaay k list ascending order mein he lekin hamein 
 # similarilty means k most jo bari value ho gi woh chahiye ho gi to is k liye hamein descending order chahiye jo k [-1] ka mtlb he k sab sy bari vaue de do or in sab ko do cheezon mein rakh diya phir 
print(query)
print(documents[index])
print("similarity score is :" ,score)


