# LSTM & GRU Based Next Word Prediction

A Deep Learning project that predicts the next word in a sequence using two Recurrent Neural Network architectures: **LSTM (Long Short-Term Memory)** and **GRU (Gated Recurrent Unit)**.

This project explores how recurrent neural networks learn patterns from text and generate words based on a user-provided input sequence. It also compares LSTM and GRU models through an interactive Streamlit web application.

## Project Overview

The models are trained on Shakespeare's *Hamlet* text from the NLTK Gutenberg corpus.

The project follows an end-to-end Natural Language Processing (NLP) workflow:

- Text data collection and exploration
- Text preprocessing and tokenization
- N-gram sequence generation
- Sequence padding
- Word embedding
- LSTM and GRU model development
- Model training and evaluation
- Next-word prediction using sampling techniques
- Interactive Streamlit application

## Features

- Next-word prediction using LSTM and GRU.
- Switch between both trained models.
- Generate multiple words from a seed sentence.
- Adjustable temperature to control prediction randomness.
- Top-K sampling to explore alternative word predictions.
- Training performance visualization.
- LSTM vs GRU model comparison.
- Interactive web application built with Streamlit.

## Dataset

**Source:** NLTK Gutenberg Corpus  
**Text:** Shakespeare's *Hamlet*

The dataset contains approximately:

- 162,881 characters
- 29,605 words

The text is converted to lowercase and tokenized before generating training sequences.

## Data Preprocessing

The following preprocessing steps were performed:

1. Collected the Hamlet text from the NLTK Gutenberg corpus.
2. Converted the text to lowercase.
3. Tokenized the text using the Keras Tokenizer.
4. Generated n-gram sequences to create input-output training samples.
5. Applied padding to make sequences equal in length.
6. Separated input features and target words.
7. Split the dataset into training and validation sets.

### Dataset Details

| Description | Value |
|---|---:|
| Unique words | 4,817 |
| Vocabulary size including padding | 4,818 |
| Generated sequences | 25,732 |
| Maximum sequence length | 14 |
| Input sequence length | 13 |
| Training/validation split | 80% / 20% |

## Model Architectures

Two recurrent neural network models were developed and compared.

### 1. LSTM Model

The LSTM architecture consists of:

- Embedding Layer (100 dimensions)
- LSTM Layer (150 units, return sequences enabled)
- Dropout Layer (0.2)
- LSTM Layer (100 units)
- Dense Output Layer (4,818 units, Softmax activation)

**Total Parameters:** 1,219,418

### 2. GRU Model

The GRU architecture consists of:

- Embedding Layer (100 dimensions)
- GRU Layer (150 units, return sequences enabled)
- Dropout Layer (0.2)
- GRU Layer (100 units)
- Dense Output Layer (4,818 units, Softmax activation)

**Total Parameters:** 1,157,418

### Training Configuration

| Parameter | Configuration |
|---|---|
| Optimizer | Adam |
| Loss Function | Categorical Crossentropy |
| Evaluation Metric | Accuracy |
| Batch Size | 64 |
| Maximum Epochs | 50 |
| Early Stopping | Patience = 5 |
| Early Stopping Monitor | Validation Accuracy |

## Model Performance Comparison

The best validation accuracy observed during training:

| Model | Best Validation Accuracy | Parameters |
|---|---:|---:|
| LSTM | 6.57% | 1,219,418 |
| GRU | 6.55% | 1,157,418 |

Both models achieved nearly identical validation accuracy.

The GRU model has fewer parameters than the LSTM model, but it did not demonstrate a meaningful improvement in validation accuracy.

### Training Observations

Both models showed signs of overfitting:

- Training accuracy continued to improve.
- Validation loss increased during later training epochs.
- Validation accuracy remained relatively low.
- Early stopping helped prevent unnecessary additional training.

These results highlight the challenges of next-word prediction with a relatively small text corpus and a large vocabulary.

**Note:** The validation results are based on a random split of overlapping n-gram sequences. Because neighboring sequences can share much of their text, this evaluation does not represent performance on a completely unseen text source.

## Text Generation

The project uses temperature and Top-K sampling to generate text.

**Temperature:** Controls the randomness of word selection.

- Lower temperature generally produces more predictable outputs.
- Higher temperature generally produces more varied outputs.

**Top-K Sampling:** Limits the selection to the K most likely next words.

The Streamlit application allows users to:

1. Select LSTM or GRU.
2. Enter a starting sentence.
3. Choose the number of words to generate.
4. Adjust temperature and Top-K values.
5. Generate the predicted text.

Generated sentences are experimental and may not always be grammatically correct or contextually meaningful.

## Application Screenshots

### Application Interface

![Application Interface](screenshots/app-interface.png)

### LSTM Text Generation

![LSTM Text Generation](screenshots/lstm-text-generation.png)

### GRU Text Generation

![GRU Text Generation](screenshots/gru-text-generation.png)

## Project Structure

```text
LSTM-GRU-Next-Word-Prediction/
│
├── screenshots/
│   ├── app-interface.png
│   ├── lstm-text-generation.png
│   └── gru-text-generation.png
│
├── app.py
├── data_collection.py
├── explore_data.py
├── tokenization.py
├── create_sequences.py
│
├── train_lstm.py
├── train_gru.py
├── predict.py
├── predict_gru.py
│
├── plot_history.py
├── compare_models.py
│
├── hamlet.txt
├── next_word_lstm.keras
├── next_word_gru.keras
├── tokenizer.pkl
├── tokenizer_gru.pkl
├── training_history.pkl
├── training_history_gru.pkl
│
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/skhumera0202/LSTM-GRU-Next-Word-Prediction.git
```

### 2. Navigate to the project directory

```bash
cd LSTM-GRU-Next-Word-Prediction
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the virtual environment

**Windows:**

```powershell
venv\Scripts\activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

## Run the Application

Start the Streamlit application:

```bash
streamlit run app.py
```

The application will open in your browser.

The trained model files and tokenizer files are included in the repository, so you can use the existing models without training them again.

## Technologies Used

- Python
- TensorFlow
- Keras
- NumPy
- NLTK
- Matplotlib
- Scikit-learn
- Streamlit

## Key Learnings

Through this project, I explored:

- Text preprocessing and tokenization.
- N-gram sequence generation.
- Word embeddings.
- Recurrent Neural Networks.
- LSTM and GRU architectures.
- Model training and validation.
- Early stopping and overfitting.
- Temperature and Top-K sampling.
- Comparing deep learning architectures.
- Building an interactive NLP application using Streamlit.

## Future Improvements

- Train on a larger and more diverse text dataset.
- Experiment with different embedding dimensions and model architectures.
- Improve generalization through better evaluation strategies.
- Experiment with advanced text-generation techniques.
- Explore Transformer-based language models.

## Author

**Humera Shaikh**

GitHub: [skhumera0202](https://github.com/skhumera0202)

**Project Repository:** [LSTM-GRU-Next-Word-Prediction](https://github.com/skhumera0202/LSTM-GRU-Next-Word-Prediction)