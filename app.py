import streamlit as st
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import string

# Download necessary NLTK datasets
@st.cache_resource
def setup_nltk():
    nltk.download('punkt')
    nltk.download('stopwords')
    nltk.download('wordnet')
    nltk.download('punkt_tab')

setup_nltk()

lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))

# FAQ Knowledge Base
FAQS = [
    {
        "question": "What services does CodeAlpha provide?",
        "answer": "CodeAlpha is a software development company that offers internship programs, hands-on AI projects, and technology solutions."
    },
    {
        "question": "How do I submit my completed internship tasks?",
        "answer": "Tasks must be submitted using the official Submission Form shared in your WhatsApp group, along with a GitHub repo link and LinkedIn project video."
    },
    {
        "question": "How many tasks do I need to complete to get a certificate?",
        "answer": "To receive your completion certificate, you must complete at least 2 or 3 of the assigned tasks. Submitting only 1 task is considered incomplete."
    },
    {
        "question": "What perks are provided upon completing the internship?",
        "answer": "Perks include an Internship Offer Letter, QR-verified Completion Certificate, Unique ID Certificate, LOR (performance-based), resume support, and job opportunities."
    },
    {
        "question": "What is the naming convention for the GitHub repository?",
        "answer": "Your source code must be uploaded to GitHub in a public repository named 'CodeAlpha_ProjectName'."
    },
    {
        "question": "Who can I contact for support or inquiries?",
        "answer": "You can reach out via WhatsApp at +91 9336576683 or email services@codealpha.tech / services.codealpha@gmail.com."
    }
]

faq_questions = [faq["question"] for faq in FAQS]

def preprocess_text(text: str) -> str:
    text = text.lower().translate(str.maketrans('', '', string.punctuation))
    tokens = word_tokenize(text)
    cleaned_tokens = [lemmatizer.lemmatize(token) for token in tokens if token not in stop_words]
    return " ".join(cleaned_tokens)

def get_best_faq_response(user_query: str, threshold: float = 0.2) -> str:
    processed_faqs = [preprocess_text(q) for q in faq_questions]
    processed_query = preprocess_text(user_query)

    if not processed_query.strip():
        return "Please ask a specific question so I can assist you."

    vectorizer = TfidfVectorizer()
    all_docs = processed_faqs + [processed_query]
    tfidf_matrix = vectorizer.fit_transform(all_docs)

    faq_vectors = tfidf_matrix[:-1]
    query_vector = tfidf_matrix[-1]
    similarities = cosine_similarity(query_vector, faq_vectors)[0]

    best_index = similarities.argmax()
    best_score = similarities[best_index]

    if best_score < threshold:
        return "I'm sorry, I couldn't find a close answer to your question. Please feel free to reach out to our support team!"

    return FAQS[best_index]["answer"]

# UI Setup
st.set_page_config(page_title="FAQ Assistant Chatbot", page_icon="🤖")
st.title("🤖 FAQ Assistant Chatbot")
st.markdown("Ask any questions regarding the internship program, rules, perks, or submissions.")

if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "Hello! How can I help you today regarding CodeAlpha FAQs?"}
    ]

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])

if user_input := st.chat_input("Type your question here..."):
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.write(user_input)

    response = get_best_faq_response(user_input)
    st.session_state.messages.append({"role": "assistant", "content": response})
    with st.chat_message("assistant"):
        st.write(response)