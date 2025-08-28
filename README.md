Document Similarity with OpenAI Embeddings

This project demonstrates how to use OpenAI Embeddings with cosine similarity to find the most relevant document for a given query.

What This Code Does

Load Environment Variables
dotenv is used to securely load the OpenAI API key from the .env file.
Create Embeddings

The OpenAIEmbeddings class generates embeddings (numerical vector representation) for:
A list of documents.
The input query.
Cosine Similarity Calculation

cosine_similarity from sklearn is used to measure similarity between the query embedding and all document embeddings.
It returns similarity scores (values between -1 and 1). Higher values mean more similarity.
Find the Most Relevant Document

enumerate(scores) pairs each document index with its similarity score.
Sorting is done based on the similarity score (lambda x: x[1]).
[-1] ensures that we select the document with the highest similarity score.
Final Output
The query is printed.
The most relevant document is displayed.
The similarity score is shown.

Example Output
Query: tell me about Fakhar Zaman  
Document: Fakhar Zaman is an explosive opener who puts pressure on the opposition with his attacking batting.  
Similarity Score: 0.92