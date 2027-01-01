import json
import random

from transformers import pipeline

n = 100

hypothesis_template = "The topic of this text is {}"
"""
0: politics and government
1: business and economy
2: science and technology
3: health and medicine
4: sports
5: entertainment and culture (film, music, games, celebrities)
6: crime and law
7: lifestyle (food, travel, home, relationships)
8: religion
9: education
10: unclear
"""
labels = [
    "politics and government",
    "business and economy",
    "science and technology",
    "health and medicine",
    "sports",
    "entertainment and culture (film, music, games, celebrities)",
    "crime and law",
    "lifestyle (food, travel, home, relationships)",
    "religion",
    "education",
]
zeroshot_classifier = pipeline(
    "zero-shot-classification", model="MoritzLaurer/deberta-v3-large-zeroshot-v2.0"
)

with open("eval/document_slices.json", "rb") as f:
    document_starts = json.load(f)["data"]
    random.shuffle(document_starts)

outputs = zeroshot_classifier(
    document_starts[:n],
    labels,
    hypothesis_template=hypothesis_template,
    multi_label=False,
    batch_size=32,
)

model_classifications = [
    output["labels"][0] if output["scores"][0] > 0.7 else "unclear"
    for output in outputs
]
print(model_classifications)
user_classifications = []
for i in range(n):
    print("\n" * 20)
    print(document_starts[i])
    user_classification = max(min(int(input(f"{i + 1}/{n}>")), 10), 0)
    if user_classification == 10:
        user_classifications.append("unclear")
    else:
        user_classifications.append(labels[user_classification])
counts = {i: {k: 0 for k in labels + ["unclear"]} for i in labels}
counts["unclear"] = {k: 0 for k in labels + ["unclear"]}
for model_classification, user_classification in zip(
    model_classifications, user_classifications
):
    counts[model_classification][user_classification] += 1
for model_label, d in counts.items():
    for user_label, count in d.items():
        print(f"Model: {model_label}, User: {user_label}: {count}")
