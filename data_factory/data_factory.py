from re import X
import pandas as pd
import os 
from glob import glob
from typing import Counter, List
# from sympy import Subs
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import GroupShuffleSplit, GroupKFold, train_test_split
import numpy as np
from data_factory.ROP_dataset import ROPDataset


class DataFactory:
    def __init__(self, img_path):
        self.img_path = img_path

    def load_data(self, verbose=True) -> pd.DataFrame:
        # Busca recursiva por imagens .pgm em benign e cancer
        image_files = sorted(glob(os.path.join(self.img_path, "**", "*.pgm"), recursive=True))
        if not image_files:
            raise FileNotFoundError(f"Nenhum arquivo .pgm encontrado em {self.img_path}")
        if verbose:
            print(f"Número total de arquivos .pgm encontrados: {len(image_files)}")

        patient_ids, valid_files, binary_labels, diagnosis_codes = [], [], [], []

        for file_path in image_files:
            # extrai o diagnóstico com base no nome da pasta (benign/cancer)
            diagnosis = self.get_diagnosis_from_path(file_path)
            if diagnosis not in ["benign", "cancer"]:
                continue

            # extrai o ID do paciente
            patient_id = self.get_patient_id_from_filename(file_path)
            if patient_id is None:
                continue

            # label binário: 0 = benign, 1 = cancer
            binary_label = 1 if diagnosis == "cancer" else 0

            patient_ids.append(patient_id)
            valid_files.append(file_path)
            binary_labels.append(binary_label)
            diagnosis_codes.append(diagnosis)

        df = pd.DataFrame({
            "patient_id": patient_ids,
            "filepath": valid_files,
            "binary_label": binary_labels,
            "diagnosis_code": diagnosis_codes
        })

        if verbose:
            print(f"Número de arquivos válidos após filtragem: {len(df)}")

        return df

    def get_diagnosis_from_path(self, file_path: str) -> str | None:
        """
        Identifica se o caminho contém 'benign' ou 'cancer' em algum nível.
        """
        lower_path = file_path.lower()
        if "benign" in lower_path:
            return "benign"
        elif "cancer" in lower_path:
            return "cancer"
        return None

    def get_patient_id_from_filename(self, file_path: str) -> str | None:
        """
        Extrai o ID do paciente com base no padrão 'C_XXXX' no nome do arquivo.
        Exemplo: 'C_0250_1.RIGHT_MLO.LJPEG.1.image.pgm' → 'C_0250'
        """
        filename = os.path.basename(file_path)
        parts = filename.split("_")
        if len(parts) > 1 and parts[0].startswith("C"):
            return parts[0]  # e.g. 'C_0250'
        return None

    def get_diagnosis_from_path(self, file_path: str) -> str | None:
            """
            Identifica se o caminho contém 'benign' ou 'cancer' em algum nível.
            """
            lower_path = file_path.lower()
            if "benign" in lower_path:
                return "benign"
            elif "cancer" in lower_path:
                return "cancer"
            return None

    def get_patient_id_from_filename(self, file_path: str) -> str | None:
        """
        Extrai o ID do paciente com base no padrão 'C_XXXX' no nome do arquivo.
        Exemplo: 'C_0250_1.RIGHT_MLO.LJPEG.1.image.pgm' → 'C_0250'
        """
        filename = os.path.basename(file_path)
        parts = filename.split("_")
        if len(parts) > 1 and parts[0].startswith("C"):
            return parts[1]  # e.g. 'C_0250'
        return None
    
    def prepare_data_for_cross_validation_3(self,
        rop_dataset: ROPDataset, 
        test_size=0.2, 
        random_state=42, 
        num_splits=5, 
        max_images_per_patient=100, 
        verbose=True
    ):
        df = rop_dataset.dataframe.copy()

        # --- 1 Identificar pacientes puramente normais e puramente ROP
        patient_stats = df.groupby('patient_id')['binary_label'].agg(['min', 'max'])
        patient_stats['patient_type'] = np.where(
            (patient_stats['min'] == 0) & (patient_stats['max'] == 0), 'normal_only',
            np.where((patient_stats['min'] == 1) & (patient_stats['max'] == 1), 'rop_only', 'mixed')
        )

        # --- 2 Remover pacientes mistos
        pure_patients = patient_stats[patient_stats['patient_type'] != 'mixed'].reset_index()
        df = df[df['patient_id'].isin(pure_patients['patient_id'])]

        # --- 3 Balancear número de imagens por paciente
        balanced_df = []
        for pid, group in df.groupby('patient_id'):
            if len(group) > max_images_per_patient:
                balanced_df.append(group.sample(max_images_per_patient, random_state=random_state))
            else:
                balanced_df.append(group)
        df = pd.concat(balanced_df).reset_index(drop=True)

        # --- 4 Preparar labels em nível de paciente (para estratificação)
        patient_class = df.groupby('patient_id')['binary_label'].mean().reset_index()
        patient_class['label_class'] = (patient_class['binary_label'] > 0.5).astype(int)

        # --- 5 Split estratificado por paciente puro (0 ou 1)
        train_patients, test_patients = train_test_split(
            patient_class['patient_id'],
            test_size=test_size,
            stratify=patient_class['label_class'],
            random_state=random_state
        )

        # --- 6 Filtrar amostras originais
        train_df = df[df['patient_id'].isin(train_patients)]
        test_df = df[df['patient_id'].isin(test_patients)]

        if verbose:
            print("=== Estatísticas após filtragem ===")
            print(f"Número total de pacientes: {df['patient_id'].nunique()}")
            print(f"Número total de imagens: {len(df)}")
            print("Pacientes por tipo:")
            print(pure_patients['patient_type'].value_counts())
            print("\n=== Split treino/teste ===")
            print(f"Pacientes treino: {len(train_patients)} | Pacientes teste: {len(test_patients)}")
            print(f"Imagens treino: {len(train_df)} | Imagens teste: {len(test_df)}")
            print("Distribuição de classes (treino):", Counter(train_df['binary_label']))
            print("Distribuição de classes (teste):", Counter(test_df['binary_label']))

        # --- 7 Índices para Subset e GroupKFold
        train_indx = np.array(df.index[df['patient_id'].isin(train_patients)].tolist())
        test_indx = np.array(df.index[df['patient_id'].isin(test_patients)].tolist())

        train_dataset = Subset(rop_dataset, train_indx)
        test_dataset = Subset(rop_dataset, test_indx)

        # --- 8 GroupKFold usando pacientes como grupos
        gkf = GroupKFold(n_splits=num_splits)
        X_train = train_df['filepath'].values
        y_train = train_df['binary_label'].values
        patient_ids_train = train_df['patient_id'].values

        return X_train, y_train, train_indx, patient_ids_train, gkf, test_dataset