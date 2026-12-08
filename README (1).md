# LSTM Text Generator

Char-level 2-layer LSTM + Streamlit UI (temperature, max length, top-k).

```bash
pip install -r requirements.txt
# put your poems/lyrics/code in data/corpus.txt (or skip: demo Shakespeare auto-downloads)
python train.py data/corpus.txt 20
streamlit run app.py
```

| Knob | Effect |
|---|---|
| Temperature | <0.5 safe/repetitive, ~0.8 balanced, >1.2 chaotic |
| Max length | number of chars generated |
| Top-k | sample only from k likeliest chars |

Tips: 1MB+ corpus works best; use a GPU (Colab) for training.
