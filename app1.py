from flask import Flask, render_template, request
import pandas as pd
import numpy as np
import pickle
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit import DataStructs

app = Flask(__name__)

# -------------------------------
# Load dataset for dropdown
# -------------------------------
df = pd.read_csv(r"C:\Users\ASUS\hiv_dataset\HIV.csv")
smiles_list = df["smiles"].tolist()

# -------------------------------
# Load trained model
# -------------------------------
model = pickle.load(open(r"C:\Users\ASUS\hiv_dataset\model.pkl", "rb"))

# -------------------------------
# RDKit Featurizer (1024-bit Morgan FP)
# -------------------------------
def featurize(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        print("Invalid SMILES detected — returning zero vector.")
        return np.zeros((1, 1024))

    fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=1024)

    arr = np.zeros((1024,), dtype=int)
    DataStructs.ConvertToNumpyArray(fp, arr)

    return arr.reshape(1, -1)  # (1,1024)

# -------------------------------
# ROUTES
# -------------------------------
@app.route("/", methods=["GET", "POST"])
def index():
    selected_smiles = None
    prediction = None
    actual_value = None

    if request.method == "POST":
        selected_smiles = request.form.get("selected_smiles")

        # Get actual activity from CSV
        row = df[df["smiles"] == selected_smiles]
        actual_value = int(row["HIV_active"].values[0]) if len(row) > 0 else "Unknown"

        # Convert SMILES to fingerprint
        X = featurize(selected_smiles)

        # Predict activity using RF model
        prediction = int(model.predict(X)[0])

    return render_template(
        "index.html",
        smiles_list=smiles_list,
        prediction=prediction,
        selected_smiles=selected_smiles,
        actual=actual_value
    )

# -------------------------------
# RUN APP
# -------------------------------
if __name__ == "__main__":
    app.run(debug=True)
