import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
import nltk
import string
import numpy as np
from gensim.models import KeyedVectors
import matplotlib.pyplot as plt


# -----------------------------
# 🔥 FIX NLTK RESOURCE ERROR
# -----------------------------
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

stop_words = set(stopwords.words('english'))

# -----------------------------
# 1. TEXT PREPROCESSING
# -----------------------------
def preprocess_text(text):
    tokens = word_tokenize(text.lower())
    tokens = [t for t in tokens if t not in string.punctuation]
    tokens = [t for t in tokens if t not in stop_words]
    return tokens

# -----------------------------
# 2. TEXT EMBEDDING CREATION
# -----------------------------
embedding_model = KeyedVectors.load_word2vec_format(
    r"C:\Users\andre\.cache\kagglehub\datasets\leadbest\googlenewsvectorsnegative300\versions\2\GoogleNews-vectors-negative300.bin",
    binary=True
)

def text_to_embedding(tokens):
    embeddings = []
    for t in tokens:
        if t in embedding_model:
            embeddings.append(embedding_model[t])
    if len(embeddings) == 0:
        return np.zeros(300)
    return np.mean(embeddings, axis=0)

# -----------------------------
# 3. GAN ARCHITECTURE
# -----------------------------
class Generator(nn.Module):
    def __init__(self, embedding_dim=300, noise_dim=100, img_dim=64*64*3):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(embedding_dim + noise_dim, 1024),
            nn.ReLU(),
            nn.Linear(1024, img_dim),
            nn.Tanh()
        )

    def forward(self, noise, embedding):
        x = torch.cat((noise, embedding), dim=1)
        return self.fc(x).view(-1, 3, 64, 64)

class Discriminator(nn.Module):
    def __init__(self, embedding_dim=300, img_dim=64*64*3):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(img_dim + embedding_dim, 1024),
            nn.LeakyReLU(0.2),
            nn.Linear(1024, 1),
            nn.Sigmoid()
        )

    def forward(self, img, embedding):
        x = torch.cat((img.view(img.size(0), -1), embedding), dim=1)
        return self.fc(x)

# -----------------------------
# 4. TRAINING LOOP (SIMPLIFIED)
# -----------------------------
generator = Generator()
discriminator = Discriminator()

criterion = nn.BCELoss()
optimizer_g = optim.Adam(generator.parameters(), lr=0.0002)
optimizer_d = optim.Adam(discriminator.parameters(), lr=0.0002)

for epoch in range(10):
    text = "A red apple on a wooden table"
    tokens = preprocess_text(text)
    embedding = torch.tensor(
        text_to_embedding(tokens),
        dtype=torch.float
    ).unsqueeze(0)

    noise = torch.randn(1, 100)
    fake_img = generator(noise, embedding)

    # Train discriminator
    real_label = torch.ones(1, 1)
    fake_label = torch.zeros(1, 1)

    output_real = discriminator(fake_img.detach(), embedding)
    loss_d = criterion(output_real, fake_label)

    optimizer_d.zero_grad()
    loss_d.backward()
    optimizer_d.step()

    # Train generator
    output_fake = discriminator(fake_img, embedding)
    loss_g = criterion(output_fake, real_label)

    optimizer_g.zero_grad()
    loss_g.backward()
    optimizer_g.step()

    print(f"Epoch {epoch}, Loss D: {loss_d.item()}, Loss G: {loss_g.item()}")


# -----------------------------
# 5. IMAGE CREATION
# -----------------------------
fake_img = generator(noise, embedding)

img = fake_img.detach().squeeze().permute(1, 2, 0).numpy()
img = (img + 1) / 2  # scale from [-1,1] to [0,1]

plt.imshow(img)
plt.axis("off")
plt.show()

