# 💘 Graph-Based Recommender for Online Dating

This project simulates a recommendation system for an online dating platform using **link prediction** and **node embeddings** (Node2Vec). By modeling users and interactions as a graph, it predicts potential connections that could result in successful matches.

---

## 🚀 Project Highlights

- Uses Facebook Pages data to simulate a user-user relationship graph
- Applies **Node2Vec** for unsupervised embedding generation
- Predicts future links (matches) using ML classifiers (e.g. logistic regression)
- Visualizes network and embedding spaces

---

## 🧠 Techniques Used

- Graph theory and network representation
- Node2Vec embeddings
- Link prediction with machine learning
- sklearn models and evaluation (accuracy, AUC)
- NetworkX for graph operations

---

## 📁 Project Structure

- `app.py` – main implementation logic
- `edges.csv` – edges representing user relationships
- `nodes.csv` – node attributes or labels
- `Graph_Dating_Recommender_Notebook.ipynb` – full analysis and plots
- `requirements.txt` – list of Python dependencies
- `references.txt` – articles and tutorials referenced

---

## ▶️ How to Run

```bash
pip install -r requirements.txt
python app.py
```

Or explore interactively using the notebook:
```bash
jupyter notebook Graph_Dating_Recommender_Notebook.ipynb
```

---

## 👤 Author

**Saman Dadkhah**  
Master's Student in Artificial Intelligence – University of Verona  
🔗 [LinkedIn](https://www.linkedin.com/in/saman-dadkhah/)
