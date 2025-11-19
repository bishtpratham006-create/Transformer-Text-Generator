## 🤖 Text Generation with a Minimal Transformer Decoder

This repository contains a minimal implementation of a **Transformer Decoder** model in PyTorch, adapted for word-level text generation. The model is trained on a condensed version of the "Alice in Wonderland" narrative to predict the next word in a sequence.

The core implementation uses the `nn.TransformerDecoder` layer from PyTorch to build a language model from scratch, focusing purely on the decoder architecture suitable for generative tasks.

### 📁 Repository Files

  * `Transformer_Text_Generation.ipynb`: The main Jupyter Notebook containing the full implementation, dataset preparation, model definition, training loop, and inference logic.
  * `alice_1.txt`: The text file containing the training data (a short excerpt/summary of "Alice in Wonderland").

### 📖 Model Architecture and Components

The text generation model, named `TextGen`, is built upon the following components:

1.  **Word Embeddings (`nn.Embedding`):** Maps each word (token ID) in the vocabulary to a dense vector representation of dimension `embed_dim`.
2.  **Positional Encoding (`PositionalEncoding`):** Since the Transformer architecture lacks recurrence, this module adds a sinusoidal positional signal to the word embeddings, giving the model information about the token's order in the sequence. The formula used is:
    $$
    $$$$PE(\\text{pos}, 2i) = \\sin(\\text{pos} / 10000^{2i/d\_{\\text{model}}}) \\
    PE(\\text{pos}, 2i+1) = \\cos(\\text{pos} / 10000^{2i/d\_{\\text{model}}})
    $$
    $$$$where:
      * $\text{pos}$ is the position.
      * $i$ is the dimension index.
      * $d_{\text{model}}$ is `embed_dim`.
3.  **Transformer Decoder (`nn.TransformerDecoder`):** The core sequence modeling component, composed of multiple `nn.TransformerDecoderLayer` instances.
      * **Causal Masking:** A crucial element for text generation is the **square subsequent mask** (`generate_square_subsequent_mask`). This mask prevents the model from attending to future tokens in the input sequence, ensuring that the prediction for any position depends only on known preceding positions.
      * **Decoder Layer:** Each layer typically includes a Multi-Head Attention mechanism (self-attention), a feed-forward network, and layer normalization. In this implementation, the decoder is configured to use the input sequence as both the target (`tgt`) and the memory (`memory`) input, consistent with a decoder-only language model setup.
4.  **Linear Output Layer (`nn.Linear`):** Maps the decoder's output (dimension `embed_dim`) back to the size of the vocabulary (`vocab_size`) to produce logit scores for the next word prediction.

### ⚙️ Configuration and Training Details

| Parameter | Value | Description |
| :--- | :--- | :--- |
| **Input Text** | `alice_1.txt` | A short narrative about Alice's journey. |
| **Tokenization**| Word-level | Splits text by whitespace. |
| **Vocabulary Size**| 419 (Auto-detected) | The number of unique words in the training text. |
| **`SEQUENCE_LENGTH`**| 64 | The length of the input sequences used for training. |
| **`BATCH_SIZE`** | 32 | Number of sequences processed per training step. |
| **`embed_dim`** | 100 | The dimensionality of the word embeddings. |
| **`num_layers`** | 2 | Number of stacked decoder layers. |
| **`num_heads`** | 2 | Number of attention heads in the MultiheadAttention. |
| **Optimizer** | `optim.Adam` | Optimization algorithm used. |
| **Loss Function**| `nn.CrossEntropyLoss` | Standard loss for multi-class classification (word prediction). |
| **`learning_rate`**| 0.001 | Rate at which model parameters are updated. |
| **`epochs`** | 100 | Number of full passes through the training data. |
| **Total Parameters**| $\approx 1.56$ million | The total number of trainable parameters in the model. |

### 🚀 Inference

The model uses a **Greedy Sampling** approach for text generation in the `sample_next` function. This strategy simply selects the word with the highest probability (argmax) at each step to generate the next token.

The inference output demonstrates the model's ability to generate coherent text based on the short story it was trained on:

```
PROMPT: Alice was a
Alice was a curious and imaginative young girl who lived in a quiet village. She had a wild mop of blonde curls that seemed to match her adventurous spirit. One sunny afternoon, while chasing a playful white rabbit through the meadow, Alice stumbled upon a hidden rabbit hole. Without a second thought, she decided to follow the rabbit, tumbling headfirst into an enchanting world called Wonderland. As Alice fell through the rabbit hole, the world around her began to twist and distort. She felt as if she were floating in a kaleidoscope of colors and shapes. When she finally landed, she found herself
```

The generated text continues the original story exactly, which is expected given the small, specialized, and highly repetitive nature of the training dataset.

### 📋 Prerequisites

To run this notebook, you will need:

  * Python (tested with 3.x)
  * PyTorch
  * Jupyter Notebook or JupyterLab
