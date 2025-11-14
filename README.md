# 📘 News Headline Classification App

A beautiful, interactive **Streamlit web application** that classifies news headlines into **four categories** using a trained Deep Learning LSTM model:

- 🌍 **World**  
- 🏅 **Sports**  
- 💼 **Business**  
- 🔬 **Sci/Tech**

---

## 🌟 Features

### ✅ **Deep Learning Model**
- LSTM neural network trained on AG News  
- Clean text preprocessing (tokenization + padding)  
- Handles both custom and sample inputs  

### 🎨 **Modern UI**
- Pastel watercolor gradient background  
- Glass-card components (blurred panels)  
- Clean, minimal typography  
- Fully responsive design  
- Elegant button interactions  

### ⚡ **Real-time Classification**
- Instant predictions  
- Displays:
  - Predicted category  
  - Confidence score  
  - Progress bar visualization  

### 🖱️ **Sample Headlines**
- Click preset buttons to auto-fill headlines  
- Helps in quick testing and demos  

---

## 🛠️ Tech Stack

| Layer | Technology |
|-------|------------|
| **Frontend** | Streamlit |
| **Backend** | Python |
| **Model Framework** | TensorFlow / Keras |
| **Text Preprocessing** | Tokenizer + Padding |
| **Model Type** | LSTM |
| **Dataset** | AG News |

---

## 📂 Project Structure

```
📦 News-Headline-Classifier
│
├── app.py                               # Streamlit UI
├── best_model.h5                        # Trained LSTM model
├── news_classification_tokenizer.pkl    # Saved tokenizer
├── outputs/                             # Optional folder (screenshots, logs)
├── requirements.txt                     # Dependencies
└── README.md                            # Project documentation
```

---

## 🚀 How to Run Locally

### 1️⃣ Clone the Repository
```bash
git clone https://github.com/your-username/News-Headline-Classifier.git
cd News-Headline-Classifier
```

### 2️⃣ Create a Virtual Environment (Optional)
```bash
python -m venv venv
source venv/bin/activate        # macOS / Linux
venv\Scripts\activate           # Windows
```

### 3️⃣ Install Dependencies
```bash
pip install -r requirements.txt
```

### 4️⃣ Run the Streamlit Application
```bash
streamlit run app.py
```

---

## 📦 Requirements

```
streamlit
tensorflow
numpy
pickle-mixin
```
---
## 🤝 Contributing

Pull requests are welcome!  
Improve UI, accuracy, or add more news categories.

