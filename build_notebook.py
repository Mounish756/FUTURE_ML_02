import nbformat as nbf

nb = nbf.v4.new_notebook()

# Markdown and Code Cells
cells = []

cells.append(nbf.v4.new_markdown_cell("""# Customer Support Ticket Classification
This notebook demonstrates a complete NLP pipeline to classify customer support tickets into **Categories** and **Priority Levels**.

## 1. Import Libraries"""))

cells.append(nbf.v4.new_code_cell("""import pandas as pd
import numpy as np
import string
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns

# Download required NLTK resources silently
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)
"""))

cells.append(nbf.v4.new_markdown_cell("""## 2. Load and Explore Dataset"""))

cells.append(nbf.v4.new_code_cell("""df = pd.read_csv('customer_tickets.csv')
print(f"Dataset Shape: {df.shape}")
df.head()
"""))

cells.append(nbf.v4.new_code_cell("""# Class distribution
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
sns.countplot(x='category', data=df, ax=axes[0])
axes[0].set_title('Distribution of Categories')
axes[0].tick_params(axis='x', rotation=45)

sns.countplot(x='priority', data=df, ax=axes[1], order=['Low', 'Medium', 'High'])
axes[1].set_title('Distribution of Priorities')
plt.tight_layout()
plt.show()
"""))

cells.append(nbf.v4.new_markdown_cell("""## 3. Text Preprocessing
We clean the text by lowercasing, removing punctuation, stopwords, and lemmatizing the words."""))

cells.append(nbf.v4.new_code_cell("""lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))

def preprocess_text(text):
    # Lowercase
    text = text.lower()
    # Remove punctuation
    text = text.translate(str.maketrans('', '', string.punctuation))
    # Tokenize
    tokens = word_tokenize(text)
    # Remove stopwords and lemmatize
    cleaned_tokens = [lemmatizer.lemmatize(word) for word in tokens if word not in stop_words]
    return " ".join(cleaned_tokens)

df['cleaned_text'] = df['ticket_text'].apply(preprocess_text)
df[['ticket_text', 'cleaned_text']].head()
"""))

cells.append(nbf.v4.new_markdown_cell("""## 4. Feature Extraction
We will use TF-IDF (Term Frequency-Inverse Document Frequency) to vectorize the text."""))

cells.append(nbf.v4.new_code_cell("""tfidf = TfidfVectorizer(max_features=1000)
X = tfidf.fit_transform(df['cleaned_text']).toarray()

# Targets
y_cat = df['category']
y_prio = df['priority']
"""))

cells.append(nbf.v4.new_markdown_cell("""## 5. Model Building & Evaluation
We build two separate models. One for **Category** and one for **Priority**."""))

cells.append(nbf.v4.new_markdown_cell("""### 5.1 Category Classification"""))

cells.append(nbf.v4.new_code_cell("""X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(X, y_cat, test_size=0.2, random_state=42)

clf_category = LogisticRegression(max_iter=1000)
clf_category.fit(X_train_c, y_train_c)
y_pred_c = clf_category.predict(X_test_c)

print("Category Classification Report:")
print(classification_report(y_test_c, y_pred_c))

cm_c = confusion_matrix(y_test_c, y_pred_c)
plt.figure(figsize=(6,4))
sns.heatmap(cm_c, annot=True, fmt='d', xticklabels=clf_category.classes_, yticklabels=clf_category.classes_)
plt.title("Category Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("True")
plt.show()
"""))

cells.append(nbf.v4.new_markdown_cell("""### 5.2 Priority Classification"""))

cells.append(nbf.v4.new_code_cell("""X_train_p, X_test_p, y_train_p, y_test_p = train_test_split(X, y_prio, test_size=0.2, random_state=42)

clf_priority = RandomForestClassifier(n_estimators=100, random_state=42)
clf_priority.fit(X_train_p, y_train_p)
y_pred_p = clf_priority.predict(X_test_p)

print("Priority Classification Report:")
print(classification_report(y_test_p, y_pred_p))

cm_p = confusion_matrix(y_test_p, y_pred_p)
plt.figure(figsize=(6,4))
sns.heatmap(cm_p, annot=True, fmt='d', xticklabels=clf_priority.classes_, yticklabels=clf_priority.classes_)
plt.title("Priority Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("True")
plt.show()
"""))

cells.append(nbf.v4.new_markdown_cell("""## 6. Inference Pipeline
A function to process a new ticket and predict its category and priority."""))

cells.append(nbf.v4.new_code_cell("""def classify_ticket(ticket_text):
    cleaned = preprocess_text(ticket_text)
    vectorized = tfidf.transform([cleaned]).toarray()
    
    category = clf_category.predict(vectorized)[0]
    priority = clf_priority.predict(vectorized)[0]
    
    return {
        "Ticket": ticket_text,
        "Predicted Category": category,
        "Predicted Priority": priority
    }

# Test the pipeline
new_tickets = [
    "I need a refund for the double charge on my account.",
    "The application is crashing every time I open the reports dashboard.",
    "What are the pricing options for students?"
]

for t in new_tickets:
    print(classify_ticket(t))
"""))

nb['cells'] = cells

with open('ticket_classification.ipynb', 'w') as f:
    nbf.write(nb, f)

print("Jupyter Notebook 'ticket_classification.ipynb' generated successfully.")
