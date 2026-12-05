"""Conventional (rule-based) chatbot that works alongside the RAG pipeline.

It handles everyday conversation such as greetings and thanks with fixed replies.
Every other message is treated as a question for the RAG pipeline, so facts always
come from the user's documents and not from the language model's general knowledge.
"""

import re

HELP = (
    "I answer questions about **your documents**. Upload a PDF, DOCX, TXT or Markdown file "
    "in the sidebar, click **Process documents**, then ask me anything about it. "
    "I show the passages each answer came from."
)

NO_DOCUMENTS = (
    "I only answer from your documents, and none are loaded yet. Upload a file in the sidebar "
    "and click **Process documents**, or click **Try the sample document**."
)

# (pattern, reply). A pattern must match the whole message, so that
# "hi, what is the refund policy?" still goes to the RAG pipeline.
INTENTS = [
    (
        r"(hi+|hello+|hey+|good (morning|afternoon|evening))( there| bot)?",
        "Hello! How can I help you with your documents?",
    ),
    (
        r"(aoa|salam|assalam ?[ou]? ?alaikum|asslam ?[ou]? ?alaikum)",
        "Wa alaikum assalam! How can I help you with your documents?",
    ),
    (
        r"(how are you|how r u|kya hal hai|kaise ho)( doing)?( today)?",
        "I'm doing well, thank you! What would you like to know from your documents?",
    ),
    (
        r"(ok |okay )?(thanks|thank you|thank u|thx|shukriya|jazakallah)( so much| very much| a lot)?",
        "You're welcome! Ask me anything else about your documents.",
    ),
    (
        r"(bye|goodbye|good bye|see you( later)?|allah hafiz|khuda hafiz)",
        "Goodbye! Come back whenever you have more questions.",
    ),
    (r"(who|what) are you|what( i|')?s your name", "I'm a RAG chatbot. " + HELP),
    (r"help( me)?|what can you do|how (do|can) i use (this|you)", HELP),
]


def conventional_reply(message: str) -> str | None:
    """Return a fixed reply for small talk, or None if the message needs the documents."""
    text = re.sub(r"[^\w\s']", " ", message.lower())
    text = " ".join(text.split())
    for pattern, reply in INTENTS:
        if re.fullmatch(pattern, text):
            return reply
    return None
