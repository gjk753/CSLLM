import os
import csv
import pandas as pd
from rdkit import Chem
from rdkit.Chem import MACCSkeys, DataStructs        
from tqdm import tqdm
from joblib import Parallel, delayed

def generate_prompt(smiles: str, dataset_name: str, similar_smiles: list) -> str:
    info = dataset_info.get(dataset_name.lower())
    similar_molecules_str = ", ".join(similar_smiles) if similar_smiles else "None"
    return (f"{info['context']} [molecular representation] {smiles} "
            f"[similar molecules] {similar_molecules_str} {info['task_description']}")

def process_csv_files(input_folder: str, output_folder: str):
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    for file_name in tqdm(os.listdir(input_folder), desc="Processing files"):
        if not file_name.endswith(".csv"):
            continue

        dataset_name = file_name.split(".")[0].lower()


        file_path = os.path.join(input_folder, file_name)
        df = pd.read_csv(file_path)

        precomputed = []
        for _, row in tqdm(df.iterrows(), desc=f"Precomputing MACCS for {file_name}"):
            mol = Chem.MolFromSmiles(row["smiles"])
            if mol:
                fp = MACCSkeys.GenMACCSKeys(mol)         
                precomputed.append((row["smiles"], row["labels"], fp))
            else:
                precomputed.append(None)

        output_path = os.path.join(output_folder, file_name)
        with open(output_path, "w", newline="") as f_out:
            writer = csv.writer(f_out)

            writer.writerow(["smiles", "labels", "similar_smiles", "prompt"])

            def process_row(idx, row):
                target_data = precomputed[idx]
                if not target_data:
                    return None

                target_smiles, target_label, target_fp = target_data
                similarities = []

                for other_smiles, other_label, other_fp in precomputed:
                    if not other_fp or other_smiles == target_smiles:
                        continue
                    similarity = DataStructs.FingerprintSimilarity(target_fp, other_fp)
                    if similarity >= 0.7:
                        similarities.append((other_smiles, similarity))

                similarities.sort(key=lambda x: x[1], reverse=True)
                similar_smiles = [x[0] for x in similarities[:5]]

                prompt = generate_prompt(target_smiles, dataset_name, similar_smiles)
                return (target_smiles, target_label, similar_smiles, prompt)

            results = Parallel(n_jobs=-1)(
                delayed(process_row)(idx, row)
                for idx, row in tqdm(df.iterrows(), total=len(df), desc=f"Processing {file_name}")
            )

            for result in results:
                if result:
                    smi, lbl, sim_smi, prmt = result
                    writer.writerow([smi, lbl, ",".join(sim_smi), prmt])

        tqdm.write(f"complete: {file_name} -> {output_path}")
