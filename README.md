# TEXTFORGE
### LSTM-Based Creative Text Generation System

<p align="center">
  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/TensorFlow-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white" />
  <img src="https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" />
  <img src="https://img.shields.io/badge/Deep%20Learning-LSTM-7048E8?style=for-the-badge" />
</p>

<p align="center">
  A neural network that learns the structure of language and generates new text sequences through deep learning.
</p>

---

## 01. Overview

**TextForge** is an LSTM-based text generation system designed to generate creative text by learning linguistic patterns from a given text corpus.

Using Long Short-Term Memory (LSTM) networks, the model learns sequential relationships between words or characters and uses these patterns to generate new text.

The project combines deep learning with an interactive Streamlit interface, allowing users to experiment with text generation by adjusting creativity levels and output length.

## 02. Key Features

| Feature | Description |
|---|---|
| LSTM Architecture | Learns sequential patterns and contextual relationships |
| Text Preprocessing | Tokenization and sequence preparation |
| Text Generation | Produces new sequences based on learned patterns |
| Temperature Sampling | Controls randomness and creativity |
| Custom Length | Allows users to configure generation length |
| Streamlit Interface | Interactive interface for experimenting with generated text |

## 03. System Architecture

The system follows a pipeline from raw text input to generated output.

```mermaid
flowchart TD
    A["Text Corpus"] --> B["Text Preprocessing"]
    B --> C["Tokenization"]
    C --> D["Sequence Generation"]
    D --> E["LSTM Model"]
    E --> F["Model Training"]
    F --> G["Trained Model"]
    G --> H["Seed Text Input"]
    H --> I["Temperature Sampling"]
    I --> J["Text Generation"]
    J --> K["Generated Output"]

    classDef input fill:#172554,stroke:#3B82F6,color:#DBEAFE
    classDef process fill:#312E81,stroke:#818CF8,color:#E0E7FF
    classDef model fill:#4C1D95,stroke:#A78BFA,color:#F3E8FF
    classDef output fill:#064E3B,stroke:#34D399,color:#D1FAE5

    class A,H input
    class B,C,D,I,J process
    class E,F,G model
    class K output
```

## 04. How It Works

### Step 1 – Data Preparation
- Load a text corpus containing poems, stories, code, or other textual data.
- Clean and preprocess the text.
- Convert text into numerical tokens.

### Step 2 – Sequence Creation
- Divide the tokenized text into input sequences.
- Prepare corresponding target tokens.
- Create training samples for the LSTM network.

### Step 3 – Model Training

The LSTM network learns sequential patterns from the prepared dataset.

**Model pipeline:**

```mermaid
flowchart LR
    A["Input Sequence"] --> B["Embedding Layer"]
    B --> C["LSTM Layer"]
    C --> D["Dense Layer"]
    D --> E["Softmax"]
    E --> F["Next Token Prediction"]

    classDef layer fill:#1E1B4B,stroke:#818CF8,color:#E0E7FF
    classDef result fill:#064E3B,stroke:#34D399,color:#D1FAE5

    class A,B,C,D,E layer
    class F result
```

### Step 4 – Text Generation

The trained model predicts the next token based on the input sequence. The predicted token is added to the sequence, and the process continues until the requested generation length is reached.

## 05. Understanding Temperature

Temperature controls the randomness of the model's predictions.

| Temperature | Behaviour |
|---|---|
| Low (0.2–0.5) | More predictable and conservative output |
| Medium (0.6–0.9) | Balanced text generation |
| High (1.0–1.5) | More diverse and experimental output |

A lower temperature makes the model favor more probable predictions, while a higher temperature encourages less predictable sequences.

## 06. Interactive Streamlit Application

The application provides an interface where users can:

- Enter seed text to initiate generation.
- Adjust the temperature parameter.
- Set the maximum generation length.
- Generate and explore new text sequences.
- Experiment with different generation settings.

**Launch the application:**

```bash
streamlit run app.py
```

## 07. Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| TensorFlow / Keras | Deep learning model development |
| NumPy | Numerical computations |
| Streamlit | Interactive web application |
| NLP | Text processing and sequence generation |
| LSTM | Sequential learning and text generation |

## 08. Project Structure

```text
TextForge/
│
├── app.py
├── train.py
├── requirements.txt
├── README.md
│
├── data/
│   └── corpus.txt
│
├── models/
│   └── trained_model.keras
│
└── ...
```

*The structure above is a suggested layout; adapt it to the actual files in your repository.*

## 09. Installation and Setup

**1. Clone the repository**

```bash
git clone https://github.com/YOUR_USERNAME/TextForge.git
```

**2. Navigate into the project**

```bash
cd TextForge
```

**3. Install dependencies**

```bash
pip install -r requirements.txt
```

**4. Train the model**

```bash
python train.py
```

**5. Launch the application**

```bash
streamlit run app.py
```

## 10. Applications

- Automated creative writing
- Poetry and story generation
- Language modeling
- Next-token prediction
- Natural Language Processing research
- Sequential text pattern learning

## 11. Future Enhancements

- Support for multiple text corpora.
- Character-level and word-level generation.
- Model performance visualization.
- Downloadable generated text.
- Comparison of different sampling strategies.
- Experimentation with GRU and Transformer architectures.

## 12. Learning Outcomes

Through this project, I explored:

- Recurrent Neural Networks and LSTM architecture.
- Text preprocessing and tokenization.
- Sequential data modeling.
- Probability distributions and temperature sampling.
- Deep learning model integration with Streamlit.
- Interactive deployment of machine learning applications.

---

## Author

**Sanjana K**  
B.Tech – Artificial Intelligence and Machine Learning

[GitHub](https://github.com/Sanjanaa007) 

---

<p align="center">
  <b>TEXTFORGE</b><br/>
  <sub>Learning patterns. Generating possibilities.</sub>
</p>
