import pandas as pd
import string
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

def preprocess_text(text, lemmatizer, stop_words):
    text = text.lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    tokens = word_tokenize(text)
    cleaned_tokens = [lemmatizer.lemmatize(word) for word in tokens if word not in stop_words]
    return " ".join(cleaned_tokens)

print("Loading data...")
df = pd.read_csv('customer_tickets.csv')

print("Preprocessing text...")
lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))
df['cleaned_text'] = df['ticket_text'].apply(lambda x: preprocess_text(x, lemmatizer, stop_words))

print("Extracting features...")
tfidf = TfidfVectorizer(max_features=1000)
X = tfidf.fit_transform(df['cleaned_text']).toarray()

y_cat = df['category']
y_prio = df['priority']

print("Training models...")
clf_category = LogisticRegression(max_iter=1000)
clf_category.fit(X, y_cat)

clf_priority = RandomForestClassifier(n_estimators=100, random_state=42)
clf_priority.fit(X, y_prio)

print("Generating predictions...")
df['predicted_category'] = clf_category.predict(X)
df['predicted_priority'] = clf_priority.predict(X)

print("Saving results to predicted_tickets.csv...")
output_df = df[['ticket_text', 'category', 'predicted_category', 'priority', 'predicted_priority']]
output_df.to_csv('predicted_tickets.csv', index=False)
print("Finished!")
