"""Generate deterministic, clearly synthetic ReviewIQ demo data."""
from pathlib import Path
import random
import pandas as pd
from datetime import date, timedelta

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
DATA.mkdir(exist_ok=True)

examples = {
    "Positive": [
        "Excellent quality and fantastic performance, I love this product.",
        "Amazing value for money and the product works perfectly.",
        "Fast delivery and helpful customer support, very happy.",
        "The material is durable and reliable, highly recommend it.",
        "Easy setup, simple instructions and a great experience.",
        "The price is worth it and the quality is excellent.",
        "Quick replacement and brilliant service from the support team.",
        "Perfect product, consistent performance and genuine value.",
    ],
    "Negative": [
        "Terrible quality, the product arrived broken and damaged.",
        "Very expensive for this poor performance, not worth the money.",
        "Delivery was late and the packaging was damaged.",
        "Customer support was unhelpful and my refund response was poor.",
        "Setup is difficult and the instructions are confusing.",
        "Disappointed with the material, it stopped working quickly.",
        "The product is overpriced and the service was frustrating.",
        "Bad experience, replacement was delayed and nobody helped.",
    ],
    "Neutral": [
        "The product is okay and works as described.",
        "Delivery took a few days and the packaging was standard.",
        "Average quality for the price, nothing unusual.",
        "The setup process was manageable with the instructions.",
        "Customer service answered my question.",
        "The product meets basic expectations.",
        "It is a standard item with ordinary performance.",
        "Price and quality are both in the expected range.",
    ],
}
rows = []
for sentiment, texts in examples.items():
    for i, text in enumerate(texts):
        rows.append({"review_text": text, "sentiment": sentiment})
pd.DataFrame(rows).to_csv(DATA / "training_examples.csv", index=False)

random.seed(42)
products = [
    ("Wireless Headphones", "Electronics"),
    ("Smart Watch", "Electronics"),
    ("Kitchen Blender", "Home & Kitchen"),
    ("Office Chair", "Furniture"),
    ("Running Shoes", "Fashion"),
    ("Water Bottle", "Lifestyle"),
]
regions = ["West", "North", "South", "East", "Central"]
channels = ["Website", "Mobile App", "Marketplace"]
reviews = []
start = date(2024, 1, 1)
for i in range(1, 3001):
    sentiment = random.choices(["Positive", "Negative", "Neutral"], weights=[0.55, 0.25, 0.20])[0]
    text = random.choice(examples[sentiment])
    # Add a second clause to create varied, realistic-looking demo records.
    suffixes = {
        "Positive": ["Would recommend to friends.", "I would purchase again.", "Overall a smooth experience."],
        "Negative": ["I expected much better.", "This needs improvement.", "I would not buy it again."],
        "Neutral": ["It is an average experience.", "There is room for improvement.", "It does the basic job."],
    }
    product, category = random.choice(products)
    rating = {"Positive": random.choice([4, 5]), "Neutral": 3, "Negative": random.choice([1, 2])}[sentiment]
    reviews.append({
        "review_id": f"RVW{i:05d}",
        "review_date": (start + timedelta(days=random.randint(0, 729))).isoformat(),
        "product": product,
        "category": category,
        "rating": rating,
        "review_text": text + " " + random.choice(suffixes[sentiment]),
        "verified_purchase": random.choice(["Yes", "No"]),
        "channel": random.choice(channels),
        "region": random.choice(regions),
    })
pd.DataFrame(reviews).sort_values("review_date").to_csv(DATA / "sample_reviews.csv", index=False)
print(f"Generated {len(reviews)} synthetic reviews and {len(rows)} training examples.")
