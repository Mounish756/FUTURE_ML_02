import pandas as pd
import numpy as np
import random

# Synthetic Data Generation
np.random.seed(42)
random.seed(42)

categories = ['Billing', 'Technical Support', 'Refund', 'General Inquiry']
priorities = {'Billing': ['Medium', 'High'], 
              'Technical Support': ['High', 'Medium', 'Low'],
              'Refund': ['Medium', 'High'],
              'General Inquiry': ['Low', 'Medium']}

templates = {
    'Billing': [
        "I was overcharged by ${} on my last invoice. Please fix this.",
        "Why is my monthly bill higher than usual? I need a breakdown.",
        "My credit card was declined but I have sufficient funds. Help.",
        "How do I update my payment method for the upcoming renewal?",
        "I didn't receive an invoice for the month of {}.",
    ],
    'Technical Support': [
        "The application keeps crashing when I try to open the {} feature.",
        "I cannot log into my account. It says password incorrect but I just reset it.",
        "The system is extremely slow since the last update. Please resolve.",
        "I'm getting a 500 Internal Server Error when clicking on the dashboard.",
        "How do I reinstall the software? It says corrupted files.",
    ],
    'Refund': [
        "I want to cancel my subscription and get a refund. It's not working for me.",
        "I accidentally bought the {} plan instead of the basic one. Can I get a refund?",
        "Please refund my last payment. I already canceled my account days ago.",
        "I am requesting a refund as per your 30-day money back guarantee.",
        "The product is defective. Return and refund please."
    ],
    'General Inquiry': [
        "What are your working hours?",
        "Do you offer discounts for non-profits?",
        "How do I change my profile picture?",
        "Is there a mobile app available for iOS?",
        "Where can I find the user manual for the new release?"
    ]
}

data = []
for _ in range(1000):
    cat = random.choice(categories)
    template = random.choice(templates[cat])
    
    # Fill in blanks in templates
    if "{}" in template:
        if cat == 'Billing':
            if "invoice" in template:
                template = template.format(random.choice(['January', 'February', 'March', 'April']))
            else:
                template = template.format(random.randint(10, 100))
        elif cat == 'Technical Support':
            template = template.format(random.choice(['reports', 'settings', 'profile', 'export']))
        elif cat == 'Refund':
            template = template.format(random.choice(['premium', 'enterprise', 'pro']))
            
    # Add some noise/variability
    words = template.split()
    if random.random() < 0.2:
        words.append("ASAP")
    if random.random() < 0.3:
        words.insert(0, random.choice(["Hello,", "Hi,", "Dear support,"]))
        
    text = " ".join(words)
    priority = random.choice(priorities[cat])
    
    # Heuristics to make Priority slightly deterministic
    if "ASAP" in text or "crashing" in text or "500" in text or "overcharged" in text:
        priority = "High"
    elif "hours" in text or "picture" in text or "mobile" in text:
        priority = "Low"
        
    data.append({
        'ticket_text': text,
        'category': cat,
        'priority': priority
    })

df = pd.DataFrame(data)
# Shuffle the dataset
df = df.sample(frac=1).reset_index(drop=True)
df.to_csv('customer_tickets.csv', index=False)
print("Generated customer_tickets.csv with", len(df), "rows.")
