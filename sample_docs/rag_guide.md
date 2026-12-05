# A Short Guide to Retrieval-Augmented Generation

## What is RAG?
Retrieval-Augmented Generation (RAG) is a technique that gives a large language model relevant information from an external knowledge source before it answers. Instead of relying only on what it learned during training, the model reads passages retrieved for the current question and bases its answer on them.

## Why use RAG?
Language models have a training cutoff and know nothing about private documents. They can also produce confident but false statements, known as hallucinations. RAG reduces these problems because the answer is grounded in retrieved text, and users can check the cited sources. Updating the knowledge only requires re-indexing documents, which is much cheaper than fine-tuning a model.

## The indexing phase
Indexing happens before any question is asked. Documents are loaded and their text is extracted. The text is split into chunks. Each chunk is converted into an embedding, a list of numbers that represents its meaning. The embeddings are saved in a vector store such as FAISS, Chroma or Pinecone.

## Chunking
Chunking splits long documents into smaller pieces so that retrieval can return only the relevant parts. Chunks that are too large mix several topics together and waste the model's context. Chunks that are too small lose meaning. Chunk overlap repeats a little text between neighbouring chunks, so a sentence or idea that falls on a boundary is not cut off from its context.

## Embeddings and similarity
Texts with similar meanings have embeddings that point in similar directions. Cosine similarity measures the angle between two embeddings. A higher score means the two texts are more closely related.

## The query phase
When a user asks a question, the question is embedded with the same model used for the documents. The vector store returns the top-k most similar chunks. These chunks are placed into a prompt together with the question, and the language model generates the final answer.

## Limitations of RAG
RAG can only be as good as its retrieval. If the right chunk is not retrieved, the answer will be incomplete or missing. Scanned documents without a text layer need optical character recognition. Questions that require reading an entire document, such as counting every occurrence of something, are difficult because only a few chunks are retrieved. Models can still misread the context, so important answers should be verified.

## Improving a RAG system
Common improvements include hybrid search that combines keywords with embeddings, re-ranking retrieved chunks with a second model, rewriting follow-up questions so they stand alone, and measuring quality with an evaluation set of questions and expected answers.
