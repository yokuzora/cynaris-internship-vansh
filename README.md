
# Cynaris AI/ML Internship

## Week 1 — NumPy Fundamentals

### Objective
Explore NumPy arrays, broadcasting, vectorisation,
matrix multiplication and statistical analysis.

### Tech Stack
- Python
- NumPy
- Pandas
- Pytest

### Dataset
UCI Wine Quality — Red Wine Dataset

Source:
https://archive.ics.uci.edu/dataset/186/wine+quality

Records: 1,599
Features: 11
Target: Quality

### Project Structure

```text
.
├── app/
├── data/
├── docs/
├── notebooks/
├── results/
├── src/
│   ├── __init__.py
│   ├── inspect_dataset.py
│   └── numpy_fundamentals.py
├── tests/
│   └── test_numpy_fundamentals.py
├── .gitignore
├── requirements.txt
└── README.md
```

### Execution

Activate the virtual environment:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
pip install -r requirements.txt
```

Run the implementation:

```powershell
python src/numpy_fundamentals.py
```

Run tests:

```powershell
python -m pytest tests/ -v
```

### Concepts Covered
1. Array dimensions and shapes
2. Broadcasting
3. Vectorised operations
4. Matrix multiplication
5. Mean and standard deviation
6. Pearson correlation

### Current Status
Week 1, Day 1 — NumPy Fundamentals.
