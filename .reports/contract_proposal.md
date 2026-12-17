Technical Proposal: AI-Powered Contract Question Answering System
1. Problem Statement
The company needs a system to answer questions from 60-page contracts quickly and accurately. Manually searching lengthy documents takes time and effort.

2. Recommended Approach
I recommend using Retrieval-Augmented Generation (RAG) with a Large Language Model (LLM).

The system will:

Accept a 60-page PDF contract.
Extract text from the document.
Split the text into smaller chunks.
Generate embeddings for each chunk.
Store embeddings in a vector database.
Retrieve relevant sections using semantic search.
Generate answers using an LLM.
Provide page references for verification.
3. Data Requirements
Original contract PDF.
Extracted contract text.
Document page numbers.
Text chunks and embeddings.
Sample questions and verified answers for testing.
4. Evaluation Metrics
Answer Accuracy: Target 90%.
Retrieval Precision: Target 85%.
Response Time: Under 5 seconds.
Every answer should include supporting page references.
The system should admit uncertainty when information is unavailable.
5. Estimated Build Time
Activity	Estimated Time
PDF Text Extraction	4 Hours
Text Chunking	3 Hours
Embedding Generation	4 Hours
Vector Search	4 Hours
LLM Integration	4 Hours
Testing and Evaluation	5 Hours
Total	24 Hours
6. Key Trade-offs
Advantages:

Faster document searching.
Answers based on contract content.
Page references improve verification.
Handles natural language questions.
Limitations:

Incorrect answers are still possible.
Large documents require processing and storage.
LLM usage involves API costs.
Human legal review is necessary for important decisions.
7. Why Not Just Ask ChatGPT?
A general ChatGPT conversation may not consistently provide controlled document retrieval, page-level traceability, or company-specific access controls.

A RAG-based solution retrieves relevant contract sections before generating answers. This improves traceability and helps reduce unsupported responses.

8. Conclusion
A RAG-based Contract Q&A system is recommended because it combines semantic search with LLM capabilities.

Human legal professionals must review important answers before making legal decisions.