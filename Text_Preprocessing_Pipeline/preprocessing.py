import re
import string
import logging
import nltk

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer, PorterStemmer

# Download required resources (first run only)
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('omw-1.4')

logging.basicConfig(level=logging.INFO, format='%(message)s')


class TextPreprocessor:
    def __init__(self):
        self.stop_words = set(stopwords.words('english'))
        self.lemmatizer = WordNetLemmatizer()
        self.stemmer = PorterStemmer()

    def clean_text(self, text: str) -> str:
        """
        Lowercase, remove punctuation, special chars, numbers, extra spaces
        """
        text = text.lower()

        text = re.sub(r'\d+', '', text)

        text = text.translate(str.maketrans('', '', string.punctuation))

        text = re.sub(r'[^a-zA-Z\s]', '', text)

        text = re.sub(r'\s+', ' ', text).strip()

        logging.info(f"[Cleaned] {text}")

        return text

    def custom_tokenize(self, text: str) -> list:
        """
        Regex-based custom tokenizer
        """
        tokens = re.findall(r'\b\w+\b', text)

        logging.info(f"[Tokens] {tokens}")

        return tokens

    def remove_stopwords(self, tokens: list) -> list:
        filtered = [word for word in tokens if word not in self.stop_words]

        logging.info(f"[Stopwords Removed] {filtered}")

        return filtered

    def lemmatize_tokens(self, tokens: list) -> list:
        lemmas = [self.lemmatizer.lemmatize(word) for word in tokens]

        logging.info(f"[Lemmatized] {lemmas}")

        return lemmas

    def stem_tokens(self, tokens: list) -> list:
        stems = [self.stemmer.stem(word) for word in tokens]

        logging.info(f"[Stemmed] {stems}")

        return stems

    def preprocess(self, text: str) -> list:
        if not text or not text.strip():
            return []

        cleaned = self.clean_text(text)

        tokens = self.custom_tokenize(cleaned)

        filtered = self.remove_stopwords(tokens)

        lemmas = self.lemmatize_tokens(filtered)

        return lemmas