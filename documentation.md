
# Text-to-Image Generation using GAN – Project Documentation

## 1. Basic Technical Skills (Expected)

You should have (or be willing to learn during training):

**Python (basics)** – understanding variables, functions, loops, and object-oriented programming.

**PyTorch basics** – tensors, neural networks, training loops, and backpropagation.

**Natural Language Processing (NLP) basics** – tokenization, stopword removal, and word embeddings.

**Deep Learning fundamentals** – neural networks, activation functions, loss functions.

**Generative Models basics** – understanding how **Generative Adversarial Networks (GANs)** work.

**Data visualization basics** – displaying generated images using matplotlib.

---

# 2. Tools & Technologies Used

**Python**

Main programming language used for implementing the project.

**PyTorch**

Deep learning framework used to build and train the **Generator and Discriminator networks**.

**NLTK (Natural Language Toolkit)**

Used for **text preprocessing**, including:

* Tokenization
* Stopword removal

**Gensim**

Used to load **pretrained Word2Vec embeddings** for converting text into numerical vectors.

**NumPy**

Used for numerical operations and handling embedding vectors.

**Matplotlib**

Used for displaying generated images.

**Pretrained Word2Vec Model**

Google News 300-dimensional word embeddings used for converting text descriptions into numerical vectors.

---

# 3. Project Requirements

Each project generally includes the following components:

---

## a. Problem Statement

The goal of this project is to **generate an image from a text description** using a **Generative Adversarial Network (GAN)**.

Example input:

"A red apple on a wooden table"

The system converts this text into a **numeric embedding vector** and uses it as a condition for the image generation process.

The Generator network produces an image based on the **text embedding and random noise**, while the Discriminator evaluates whether the generated image matches the given description.

---

## b. Dataset Handling

This simplified project does not use a large image dataset.

Instead, it focuses on demonstrating:

* **Text preprocessing**
* **Text embedding generation**
* **GAN training workflow**

Text is processed using:

1. Tokenization
2. Stopword removal
3. Word embedding generation

The Word2Vec model converts words into **300-dimensional vectors**, and the final sentence embedding is created by **averaging word vectors**.

---

## c. Analysis & Modeling

The core model in this project is a **Conditional Generative Adversarial Network (cGAN)**.

### Generator Network

The Generator takes two inputs:

* Random noise vector (size = 100)
* Text embedding vector (size = 300)

These inputs are combined and passed through fully connected layers to generate a **64 × 64 RGB image**.

Activation functions used:

* ReLU
* Tanh

---

### Discriminator Network

The Discriminator evaluates:

* Generated image
* Corresponding text embedding

It outputs a probability indicating whether the image is **real or fake**.

Activation functions used:

* LeakyReLU
* Sigmoid

---

### Training Process

Training follows the standard **GAN training procedure**:

1. Generate a fake image using the Generator.
2. Train the Discriminator to classify it as fake.
3. Train the Generator to fool the Discriminator.
4. Repeat for multiple epochs.

Loss Function Used:

Binary Cross Entropy Loss (BCELoss)

Optimizer Used:

Adam Optimizer

---

## d. Results & Insights

After training, the Generator produces an image based on the input text description.

The generated image is then:

* Converted from pixel range **[-1,1] to [0,1]**
* Displayed using **Matplotlib**

Although the project demonstrates the **text-to-image generation pipeline**, the generated images are not highly realistic due to:

* Small training setup
* Lack of a real dataset
* Simple neural network architecture

However, the project successfully demonstrates:

* Text embedding integration
* GAN training workflow
* Conditional image generation

---

## e. Documentation & Explanation

The project includes:

**Well-commented Python code**

Explaining:

* Text preprocessing
* Embedding generation
* Generator architecture
* Discriminator architecture
* GAN training loop

**Clear explanation of the pipeline**

1. Text → preprocessing
2. Tokens → embeddings
3. Embeddings + noise → Generator
4. Generator → fake image
5. Discriminator → evaluates authenticity

**Final output**

Generated image based on text description.

---

# 4. Evaluation Criteria

Projects are evaluated based on the following factors:

### Correctness of Implementation

* Proper preprocessing of text
* Correct use of word embeddings
* Correct GAN architecture implementation

### Code Quality

* Clean and readable code
* Proper use of functions and classes
* Clear comments and explanations

### Completion of Required Components

* Generator implementation
* Discriminator implementation
* Training loop
* Image generation and visualization

### Innovation and Understanding

Understanding of:

* GAN architecture
* Conditional generation
* Text embedding techniques

### Documentation Quality

* Clear explanation of project objectives
* Structured description of model components
* Summary of results and learnings


