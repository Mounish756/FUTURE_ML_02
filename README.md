# 🎫 Customer Support Ticket Classification System

## 📌 Overview

This project is an NLP-based system that automatically classifies customer support tickets into predefined categories and assigns priority levels (High / Medium / Low). It helps organizations handle large volumes of support requests efficiently and respond faster to critical issues.

---

## 🚀 Features

* 🧹 Text preprocessing (cleaning, tokenization, stopword removal)
* 🧠 Ticket classification using Machine Learning
* ⚡ Priority assignment (High / Medium / Low)
* 📊 Model evaluation (Accuracy, Precision, Recall, F1-score)
* 🔮 Real-time prediction of new tickets

---

## 🛠️ Tech Stack

* **Programming Language:** Python
* **Libraries:** NLTK, Scikit-learn, Pandas
* **Tools:** Jupyter Notebook
* **Model:** Naive Bayes (MultinomialNB)
* **Feature Extraction:** TF-IDF

---

## 🧠 How It Works

1. Input customer support ticket (text)
2. Perform text preprocessing (cleaning & tokenization)
3. Convert text into numerical features using TF-IDF
4. Train a machine learning model for classification
5. Assign priority based on keywords or logic
6. Output category and priority level

---

## 📂 Project Structure

```
ticket-classifier/
│
├── data/
│   └── tickets.csv
│
├── notebook/
│   └── ticket_classifier.ipynb
│
├── model/
│   ├── model.pkl
│   └── tfidf.pkl
│
└── app.py
```

---

## 📊 Example Output

**Input:**

```
My payment failed and app crashed
```

**Output:**

```
Category: Billing  
Priority: High  
```

---

## 📈 Model Evaluation

The model performance is evaluated using:

* Accuracy
* Precision
* Recall
* F1-score

---

## 🌍 Real-World Applications

* Customer support automation
* E-commerce platforms
* Banking and finance services
* SaaS-based products

---

## ⚠️ Limitations

* Accuracy depends on dataset quality
* Rule-based priority may not always be perfect
* Limited understanding of complex sentences

---

## 🔮 Future Enhancements

* Integration with Deep Learning models (LSTM, BERT)
* Real-time dashboard for ticket monitoring
* Chatbot integration
* Multilingual support

---

## 🎯 Conclusion

This project demonstrates how Natural Language Processing and Machine Learning can automate ticket classification and prioritization, enabling faster response times and improved customer support efficiency.

---

## 👨‍💻 Author

**Your Name**

---

## ⭐ If you like this project

Give it a ⭐ on GitHub!
