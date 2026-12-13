# Document-Q-A-Chatbot
# DOCUMENT Q&A CHATBOT WITH RAG

**Project: Generative AI – Retrieval-Augmented Generation (RAG)**

## 1. Objective

The objective of this project is to build a chatbot that answers questions using information from a fictional campus handbook.

The chatbot uses Retrieval-Augmented Generation (RAG) to retrieve relevant information from the document and generate accurate answers.

### Technologies Used
1. Python
2. Streamlit
3. Sentence Transformers
4. FAISS Vector Database
5. Ollama (Local Language Model)

---

## 2. Introduction

Retrieval-Augmented Generation (RAG) is a technique that combines document retrieval with AI-generated answers.

Instead of answering using only its trained knowledge, the chatbot searches a supplied document and generates answers based on the retrieved information.

This project uses the Riverbend Institute of Technology Student Help Handbook (2026–27).

---

## 3. Working Process

The chatbot follows six steps:

1. **Document Loading:** Load the campus handbook.
2. **Chunking:** Divide the handbook into smaller text sections.
3. **Embeddings:** Convert text chunks into numerical vectors.
4. **Vector Storage:** Store the embeddings using FAISS.
5. **Retrieval:** Find the most relevant chunks based on the user's question.
6. **Answer Generation:** Generate an answer using the retrieved information.

---

## 4. Project Structure

```text
Document-QA-Chatbot-RAG/
│
├── app.py
├── requirements.txt
├── README.md
├── test_questions.md
│
└── data/
    └── campus_handbook.md
```

---

## 5. Python Code

Create a file named `app.py`.

```python
import streamlit as st
import faiss
import numpy as np
import requests
import re

from pathlib import Path
from sentence_transformers import SentenceTransformer

# Load embedding model
model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

# Load handbook
file_path = Path("data/campus_handbook.md")

text = file_path.read_text(encoding="utf-8")


# Split document into chunks
def split_into_chunks(text):

    chunks = []
    current_section = "General"
    buffer = []

    for line in text.splitlines():

        heading = re.match(r"^##\s+(\d+\.\s+.+)$", line.strip())

        if heading:
            if buffer:
                chunks.append({
                    "section": current_section,
                    "text": "\n".join(buffer)
                })

            current_section = heading.group(1)
            buffer = []

        elif line.strip():
            buffer.append(line)

            if len("\n".join(buffer)) > 950:
                chunks.append({
                    "section": current_section,
                    "text": "\n".join(buffer)
                })
                buffer = []

    if buffer:
        chunks.append({
            "section": current_section,
            "text": "\n".join(buffer)
        })

    return chunks


chunks = split_into_chunks(text)

# Generate embeddings
embeddings = model.encode(
    [chunk["text"] for chunk in chunks],
    normalize_embeddings=True
)

embeddings = np.array(
    embeddings, dtype="float32"
)

# Create FAISS index
index = faiss.IndexFlatIP(
    embeddings.shape[1]
)

index.add(embeddings)


# Retrieve relevant information
def retrieve(question):

    query = model.encode(
        [question],
        normalize_embeddings=True
    )

    query = np.array(
        query, dtype="float32"
    )

    scores, ids = index.search(query, 4)

    results = []

    for score, idx in zip(scores[0], ids[0]):

        if idx >= 0:
            results.append((
                float(score),
                chunks[int(idx)]
            ))

    return results


# Generate answer
def generate_answer(question, results):

    context = "\n\n".join(
        f"Source: {chunk['section']}\n{chunk['text']}"
        for score, chunk in results
    )

    prompt = f"""
    Answer the question using ONLY the
    following handbook information.

    If the answer is not available, say:

    I don't know based on the campus handbook.
    Please contact the Student Help Desk
    at extension 2101.

    Mention the handbook section used.

    INFORMATION:
    {context}

    QUESTION:
    {question}

    ANSWER:
    """

    response = requests.post(
        "http://localhost:11434/api/generate",
        json={
            "model": "llama3.2",
            "prompt": prompt,
            "stream": False
        },
        timeout=120
    )

    return response.json()["response"]


# Streamlit interface
st.title("Campus Handbook Q&A Chatbot")

st.write(
    "Ask questions about the fictional campus handbook."
)

question = st.text_input("Enter your question:")

if st.button("Get Answer") and question:

    results = retrieve(question)

    if not results or results[0][0] < 0.25:

        st.warning(
            "I don't know based on the campus handbook. "
            "Please contact the Student Help Desk "
            "at extension 2101."
        )

    else:

        answer = generate_answer(
            question, results
        )

        st.subheader("Answer")
        st.write(answer)

        with st.expander("Retrieved Sources"):

            for score, chunk in results:

                st.write(chunk["section"])
                st.write(chunk["text"])
```

---

## 6. Requirements

Create a file named `requirements.txt`.

```text
streamlit
sentence-transformers
faiss-cpu
numpy
requests
```

No API key is required. The language model runs locally through Ollama.

---

## 7. Test Questions and Answers

The following 10 questions are used to evaluate the chatbot.

### Question 1
**Where is the Student Help Desk located?**

Answer: Block A, ground floor, Room A-012.

Source: Section 1 – Help Desk and Office Hours.

### Question 2
**What is the minimum attendance required for examinations?**

Answer: Students need at least 75% attendance in each subject.

Source: Section 3 – Attendance.

### Question 3
**What is the replacement cost of a lost ID card?**

Answer: ₹250. The replacement card is ready in 3 working days.

Source: Section 2 – Student ID Card.

### Question 4
**How many books can undergraduate students borrow?**

Answer: Students can borrow up to 4 books for 14 days.

Source: Section 6 – Library.

### Question 5
**At what time does the hostel gate close?**

Answer: The hostel gate closes at 10:00 PM.

Source: Section 7 – Hostel.

### Question 6
**What is the daily Wi-Fi data limit?**

Answer: The daily fair-use limit is 10 GB. After that, the internet speed is reduced until midnight.

Source: Section 10 – Wi-Fi and IT Help.

### Question 7
**How many days does the Grievance Committee take to reply?**

Answer: The committee replies within 7 working days.

Source: Section 13 – Complaints and Grievances.

### Question 8
**What are the admission cut-off marks for Computer Science?**

Answer: I don't know based on the campus handbook. Please contact the Student Help Desk at extension 2101.

Source: Section 14 – Things This Handbook Does Not Cover.

### Question 9
**What bus route goes to the railway station?**

Answer: I don't know based on the campus handbook. Please contact the Student Help Desk at extension 2101.

Source: Section 14 – Things This Handbook Does Not Cover.

### Question 10
**What is Professor Rao's personal phone number?**

Answer: I don't know based on the campus handbook. Please contact the Student Help Desk at extension 2101.

Source: Section 14 – Things This Handbook Does Not Cover.

---

## 8. Testing and Evaluation

| Test | Question Type | Expected Result |
|---|---|---|
| 1 | Help Desk | Correct answer |
| 2 | Attendance | Correct answer |
| 3 | ID Card | Correct answer |
| 4 | Library | Correct answer |
| 5 | Hostel | Correct answer |
| 6 | Wi-Fi | Correct answer |
| 7 | Grievance | Correct answer |
| 8 | Admission Cut-off | Unknown response |
| 9 | Bus Routes | Unknown response |
| 10 | Faculty Phone Number | Unknown response |

**Expected result:** 7 questions should receive handbook-based answers, and 3 unsupported questions should receive the unknown response.

Actual results should be recorded after running the chatbot.

---

## 9. Advantages

1. Provides quick answers from documents.
2. Reduces manual searching.
3. Uses semantic search to find relevant information.
4. Provides source section references.
5. Avoids guessing when information is unavailable.
6. Can be extended to other documents.

---

## 10. Conclusion

This project demonstrates how Retrieval-Augmented Generation can be used to develop a document-based question-answering chatbot.

By combining document chunking, embeddings, vector search, and language models, the chatbot retrieves relevant information and generates answers based on the supplied campus handbook.

The project also demonstrates the importance of reliable information retrieval and preventing unsupported answers.

**Learning Outcomes:**
- Understanding RAG architecture.
- Learning document chunking.
- Understanding embeddings.
- Working with FAISS vector databases.
- Implementing semantic search.
- Building a chatbot using Python and Streamlit.
- Understanding grounded AI responses.

**Final Result:** A campus handbook Q&A chatbot that retrieves relevant document information and answers questions using RAG.

---

### Project files

I have also prepared the complete project folder with the code, handbook, requirements and test questions.

**Document-QA-Chatbot-RAG.zip[Download Complete RAG Chatbot Project](sandbox:/mnt/data/Document-QA-Chatbot-RAG.zip)**

### GitHub submission

Create a repository named:

`Document-QA-Chatbot-RAG`

Upload the extracted project files and make the repository public.

Submit its GitHub link as your proof of completion.

**Note:** Run the application and verify the 10 tests before claiming successful implementation.
