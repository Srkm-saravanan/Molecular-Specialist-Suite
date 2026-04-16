import joblib
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

# 1. Load the AI Brain
print("🧠 Loading Apollo Specialists...")
model_path = '../models/apollo_master_models.pkl'
specialists = joblib.load(model_path)

# 2. Expert Security Rules (Theeyasakthi Detector)
danger_patterns = {
    "Cyanide Group": Chem.MolFromSmarts("C#N"),
    "Isocyanate Group": Chem.MolFromSmarts("N=C=O")
}

def get_morgan_fp(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None: return None
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=2048)
    return np.array(fp).reshape(1, -1)

def scan_molecule(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None: return {"error": "Invalid SMILES"}

    # Rule-based check
    for name, pattern in danger_patterns.items():
        if mol.HasSubstructMatch(pattern):
            return {"status": "🚨 REJECTED", "reason": f"Contains {name}"}

    # AI-based check
    fp = get_morgan_fp(smiles)
    results = {
        "FDA_Status": "Approved" if specialists['fda_approval'].predict(fp)[0] == 1 else "Rejected",
        "DNA_Risk": f"{specialists['dna_toxicity'].predict_proba(fp)[0][1]*100:.1f}%",
        "Brain_Access": "Yes" if specialists['brain_penetration'].predict(fp)[0] == 1 else "No",
        "Solubility": round(specialists['solubility'].predict(fp)[0], 2)
    }
    return results

# Test it!
if __name__ == "__main__":
    test_smiles = "CN1C=NC2=C1C(=O)N(C(=O)N2C)C" # Caffeine
    print(f"Result for Caffeine: {scan_molecule(test_smiles)}")