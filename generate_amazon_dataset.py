import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

np.random.seed(42)

# Quotas exacts imposés par le sujet :
# Total : 250 avis
# 1-2 stars : 87 (35%)
# 3 stars   : 63 (25%)
# 4-5 stars : 100 (40%)

electronics_templates = {
    'satisfied': [
        ("The noise cancelling headphones work like a charm. Premium sound quality!", "Photo of sleek, brand new headphones on clean desk", 5, "Positive", "Positive", "Compatible", 0),
        ("Fast charging and great battery life for this power bank. Very satisfied.", "Photo of phone charging showing 100% fast charge logo", 5, "Positive", "Positive", "Compatible", 0),
        ("Crystal clear 4K monitor. No dead pixels, colors are vibrant.", "Photo of sharp high-res colorful desktop display", 5, "Positive", "Positive", "Compatible", 0),
        ("Wireless mouse connects instantly and feels comfortable in hand.", "Photo of ergonomic mouse in working setup", 4, "Positive", "Positive", "Compatible", 0),
        ("Bluetooth speaker delivers surprisingly deep bass for its size.", "Photo of compact speaker playing music outdoors", 4, "Positive", "Positive", "Compatible", 0),
        ("Mechanical keyboard feels amazing to type on. Great RGB lighting.", "Photo of clean glowing RGB keyboard", 5, "Positive", "Positive", "Compatible", 0),
        ("Webcam quality is fantastic for remote meetings. Clear autofocus.", "Photo of crisp webcam stream snapshot", 4, "Positive", "Positive", "Compatible", 0),
        ("Solid USB-C hub, all ports work at full speed.", "Photo of neat desk setup with hub connected to laptop", 5, "Positive", "Positive", "Compatible", 0)
    ],
    'explicit_neg': [
        ("Screen arrived completely shattered right out of the box. Terrible packaging!", "Photo of cracked and broken LCD screen", 1, "Negative", "Negative", "Compatible", 1),
        ("Stopped working after two days. Won't turn on or charge at all. Junk.", "Photo of dead device showing burn mark near charging port", 1, "Negative", "Negative", "Compatible", 1),
        ("Audio cable broke within a week. Sound only comes out of one ear.", "Photo of frayed and snapped headphone wire", 1, "Negative", "Negative", "Compatible", 1),
        ("Overheats dangerously while charging. Smelled like melted plastic.", "Photo of deformed melted plastic case on charger", 1, "Negative", "Negative", "Compatible", 1),
        ("Missing crucial cables and power adapter. Completely unusable.", "Photo of half-empty product box with missing accessories", 2, "Negative", "Negative", "Compatible", 1),
        ("Cheap build quality. The hinge snapped on first fold.", "Photo of broken laptop hinge hanging loose", 1, "Negative", "Negative", "Compatible", 1),
        ("Constant buzzing noise in microphone. Total waste of money.", "Photo of damaged mic capsule", 2, "Negative", "Negative", "Compatible", 1),
        ("Battery swollen after one week of light use. Fire hazard!", "Photo of swollen lithium battery pushing screen out", 1, "Negative", "Negative", "Compatible", 1)
    ],
    'implicit_neg_high_rating': [
        ("Super fast delivery! Looks very modern on my desk.", "Photo of scratched back panel and cracked corner of tablet", 4, "Negative", "Positive", "Non Compatible", 2),
        ("Great customer service when asking for refund. Nice design.", "Photo of tablet with large dead pixel line running across", 4, "Negative", "Positive", "Non Compatible", 2),
        ("The sound is okay when it actually connects.", "Photo of bent charging pin unable to fit in socket", 4, "Negative", "Neutral", "Non Compatible", 2),
        ("Nice packaging and pretty color, though unit has cosmetic defects.", "Photo of heavily scratched casing straight from unboxing", 4, "Negative", "Mixte", "Non Compatible", 2),
        ("I love the features, really cool technology overall.", "Photo of cracked camera lens on the smartphone", 5, "Negative", "Positive", "Non Compatible", 2),
        ("Item arrived safely on time as promised by seller.", "Photo of dented metallic chassis on external hard drive", 4, "Negative", "Neutral", "Non Compatible", 2),
        ("Great concept and looks promising, but plastic cracked.", "Photo of hairline fracture across the headphone headband", 4, "Negative", "Mixte", "Non Compatible", 2),
        ("Good sound quality, nice accessories included.", "Photo of speaker with torn fabric mesh and exposed wiring", 5, "Negative", "Positive", "Non Compatible", 2)
    ],
    'neutral_3star': [
        ("Average sound quality. Nothing special for this price point.", "Photo of earbuds in charging case", 3, "Negative", "Neutral", "Non Compatible", 2),
        ("Does the job for basic office work, but build is mediocre.", "Photo of scratched plastic border", 3, "Negative", "Mixte", "Non Compatible", 2),
        ("Decent battery life but takes very long to recharge.", "Photo of battery icon at 50%", 3, "Negative", "Neutral", "Non Compatible", 2),
        ("Works fine with Mac, but software for Windows is buggy.", "Photo of monitor working with minor backlight bleed", 3, "Positive", "Mixte", "Compatible", 0),
        ("Acceptable webcam video quality, but mic is just average.", "Photo of standard desk setup with webcam", 3, "Positive", "Neutral", "Compatible", 0),
        ("Standard HDMI cable, works as expected without extras.", "Photo of black cable neatly plugged into TV", 3, "Positive", "Neutral", "Compatible", 0)
    ]
}

reviews_data = []

# 1. 87 avis 1-2 étoiles
for i in range(87):
    rating = int(np.random.choice([1, 2], p=[0.7, 0.3]))
    if i < 75:
        txt, img_desc, _, img_s, txt_s, diss, dissat = electronics_templates['explicit_neg'][i % len(electronics_templates['explicit_neg'])]
    else:
        txt = "Does not look like the advertised picture at all, broke instantly."
        img_desc = "Photo of pristine product brochure rendering"
        img_s, txt_s, diss, dissat = "Positive", "Negative", "Non Compatible", 1
    
    reviews_data.append({
        'review_id': f'AMZ_{len(reviews_data)+1:03d}',
        'category': 'Electronics',
        'rating': rating,
        'rating_group': '1-2 stars (Negative)',
        'review_text': txt,
        'image_description': img_desc,
        'image_sentiment': img_s,
        'text_sentiment': txt_s,
        'sentiment_dissonance': diss,
        'dissatisfaction_label': dissat
    })

# 2. 63 avis 3 étoiles
for i in range(63):
    rating = 3
    if i < 35:
        txt, img_desc, _, img_s, txt_s, diss, dissat = electronics_templates['neutral_3star'][i % 3]
    else:
        txt, img_desc, _, img_s, txt_s, diss, dissat = electronics_templates['neutral_3star'][3 + (i % 3)]
        
    reviews_data.append({
        'review_id': f'AMZ_{len(reviews_data)+1:03d}',
        'category': 'Electronics',
        'rating': rating,
        'rating_group': '3 stars (Neutral)',
        'review_text': txt,
        'image_description': img_desc,
        'image_sentiment': img_s,
        'text_sentiment': txt_s,
        'sentiment_dissonance': diss,
        'dissatisfaction_label': dissat
    })

# 3. 100 avis 4-5 étoiles
for i in range(100):
    rating = int(np.random.choice([4, 5], p=[0.4, 0.6]))
    if i < 70:
        txt, img_desc, _, img_s, txt_s, diss, dissat = electronics_templates['satisfied'][i % len(electronics_templates['satisfied'])]
    else:
        txt, img_desc, _, img_s, txt_s, diss, dissat = electronics_templates['implicit_neg_high_rating'][i % len(electronics_templates['implicit_neg_high_rating'])]
        
    reviews_data.append({
        'review_id': f'AMZ_{len(reviews_data)+1:03d}',
        'category': 'Electronics',
        'rating': rating,
        'rating_group': '4-5 stars (Positive)',
        'review_text': txt,
        'image_description': img_desc,
        'image_sentiment': img_s,
        'text_sentiment': txt_s,
        'sentiment_dissonance': diss,
        'dissatisfaction_label': dissat
    })

df_amazon = pd.DataFrame(reviews_data)

# Split stratifié : 175 Train (70%), 38 Val (15%), 37 Test (15%)
train_idx, temp_idx = train_test_split(
    df_amazon.index,
    test_size=75,
    random_state=42,
    stratify=df_amazon['rating_group']
)

val_idx, test_idx = train_test_split(
    temp_idx,
    test_size=37,
    train_size=38,
    random_state=42,
    stratify=df_amazon.loc[temp_idx, 'rating_group']
)

df_amazon['split'] = 'Train'
df_amazon.loc[val_idx, 'split'] = 'Validation'
df_amazon.loc[test_idx, 'split'] = 'Test'

csv_path = 'c:/Users/dell/OneDrive/Bureau/Tranding Intelligent/amazon_reviews_250_annotated.csv'
df_amazon.to_csv(csv_path, index=False)

print("=== STATISTIQUES FINALES DE TASK 3.0 ===")
print("Quotas Rating :")
print(df_amazon['rating_group'].value_counts())
print("\nRépartition Split :")
print(df_amazon['split'].value_counts())
print("\nRépartition Dissatisfaction (0: Satisfait, 1: Explicite, 2: Implicite) :")
print(df_amazon['dissatisfaction_label'].value_counts())
print(f"\nFichier généré : {csv_path}")
