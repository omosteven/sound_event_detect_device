from sortout_audios import Sortout_Audios
from preprocess_audio import Preprocess_Audio
from train_inference_pipeline import Train_Inference_Pipeline
from sklearn.preprocessing import LabelEncoder
from dataset_balance import Dataset_Balancer

import numpy as np

class SoundClassifier:
    def __init__(self):
        self.folder_name = ''
        Sortout = Sortout_Audios("raw_datasets/urban_sound8k", "./raw_datasets/fsd50k")
        # urban_sound8k_by_fold, urban_sound8k_no_order = Sortout.from_urban_sound8k()
        # self.urban_sound8k = urban_sound8k_no_order
        self.audio_features = []
        # self.out_path = "audio_features_dataset_urban.npz"
        # self.fsd50k_train_val, self.fsd50k_test = Sortout.from_fsd50k()
        # print(self.fsd50k_train_val)
        # urban: siren -> 929, gun_shot -> 374

    def extract_features_from_audios(self):
        breaker = 0
        # print('No of sorted audios:', len(self.urban_sound8k))
        # print('No of sorted audios:', len(self.fsd50k_train_val))

        for audio_sample in self.urban_sound8k:
            breaker += 1
            preprocess = Preprocess_Audio(audio_sample[3])
            features = preprocess.feature_extraction()
            self.audio_features.append((audio_sample[0], audio_sample[2], features, audio_sample[1]))
        print('feat:', self.audio_features)
        return

    def save_feature_dataset(self):
        file_names = []
        audio_folds = []
        features_list = []
        labels = []

        print('length of audio feat:', len(self.audio_features))

        for fname, fold, feats, label in self.audio_features:
            # feats must already be (300, 8)
            if feats.shape != (300, 8):
                print("Skipping (bad shape):", fname, feats.shape)
                continue

            # 🔥 Add channel dimension for CNN
            clip_feature = feats[..., np.newaxis]  # (300, 8, 1)

            file_names.append(fname)
            audio_folds.append(fold)
            features_list.append(clip_feature.astype(np.float32))
            labels.append(label)

        X = np.array(features_list, dtype=np.float32)
        y = np.array(labels)

        np.savez_compressed(
            self.out_path,
            file_names=np.array(file_names),
            audio_folds=np.array(audio_folds),
            features=X,  # (N, 300, 8, 1)
            labels=y
        )

        print("Saved dataset to:", self.out_path)
        print("Features shape:", X.shape)  # must be (N, 300, 8, 1)
        print("Labels shape:", y.shape)

    def merge_fsd_urban_datasets(self):
        data1 = np.load("audio_features_dataset_fsd_merged.npz", allow_pickle=True)
        data2 = np.load("audio_features_dataset_urban.npz", allow_pickle=True)

        X1 = data1["features"]
        y1 = data1["labels"]

        X2 = data2["features"]
        y2 = data2["labels"]

        print("Dataset 1 shape:", X1.shape, y1.shape)
        print("Dataset 2 shape:", X2.shape, y2.shape)

        # -----------------------------
        # 1️⃣ Sanity checks
        # -----------------------------
        if X1.shape[1] != X2.shape[1]:
            raise ValueError(
                f"Feature dimension mismatch: {X1.shape[1]} vs {X2.shape[1]}"
            )

        # -----------------------------
        # 2️⃣ Merge features and labels
        # -----------------------------
        X_merged = np.concatenate([X1, X2], axis=0)
        y_merged = np.concatenate([y1, y2], axis=0)

        print("Merged shape:", X_merged.shape, y_merged.shape)

        # -----------------------------
        # 3️⃣ Optional: merge extra fields if they exist
        # -----------------------------
        merged_dict = {
            "features": X_merged,
            "labels": y_merged
        }

        # Merge optional fields if present
        for key in ["file_names", "audio_folds", "paths"]:
            if key in data1 and key in data2:
                merged_dict[key] = np.concatenate(
                    [data1[key], data2[key]], axis=0
                )

        # -----------------------------
        # 4️⃣ Save merged dataset
        # -----------------------------
        np.savez_compressed('audio_features_dataset_fsd_urban_merged.npz', **merged_dict)

        print("Saved merged dataset to:")

        # -----------------------------
        # 5️⃣ Print class distribution
        # -----------------------------
        from collections import Counter
        print("Class distribution after merge:")
        print(Counter(y_merged))



    def load_split_and_train_datasets_plus_silence(self):
        # gaussian silence
        def generate_silence_features(feature_shape, num_silence, silence_level):
            silence_clips = []
            for _ in range(num_silence):
                clip = np.random.normal(0, silence_level, size=feature_shape)
                silence_clips.append(clip.astype(np.float32))
            return np.array(silence_clips)

        data = np.load("audio_features_dataset_fsd_urban_merged.npz", allow_pickle=True)
        X = list(data["features"])  # list of arrays (300, 8) or (max_frames, n_mfcc)
        y = list(data["labels"])

        # -------------------------------
        # 2️⃣ Generate synthetic silence
        # -------------------------------
        feature_shape = X[0].shape  # e.g., (300, 8)
        silence_features = generate_silence_features(feature_shape, 800, 0.01)
        silence_labels = ["silence"] * len(silence_features)

        # Append to dataset
        X.extend(silence_features)
        y.extend(silence_labels)

        X = np.array(X, dtype=np.float32)
        y = np.array(y)

        # -------------------------------
        # 3️⃣ Encode labels
        # -------------------------------
        le = LabelEncoder()
        y_enc = le.fit_transform(y)
        label_names = le.classes_
        np.save("label_names_fsd_urban_merged_with_silence.npy", label_names)

        # Print class distribution
        unique, counts = np.unique(y_enc, return_counts=True)
        print("Class distribution after adding silence:", dict(zip(unique, counts)))
        for u, c in zip(unique, counts):
            print(f"{label_names[u]:10s} : {c}")

        # -------------------------------
        # 4️⃣ Train pipeline
        # -------------------------------
        train_pipeline = Train_Inference_Pipeline(X, y_enc, label_names)
        train_pipeline.train_tinyml()
        train_pipeline.convert_to_int8_tflite_and_save()
        train_pipeline.preprare_int8_inference()
        train_pipeline.run_inference_int8()

        print("Labels:", label_names)

    def load_split_and_train_datasets(self):
        data = np.load("audio_features_dataset_fsd_urban_merged.npz", allow_pickle=True)
        X = data["features"].astype(np.float32)  # (N, 8)
        y = data["labels"]  # (N,)

        le = LabelEncoder()

        y_enc = le.fit_transform(y)

        label_names = le.classes_
        np.save("label_names_fsd_urban_merged.npy", label_names)

        unique, counts = np.unique(y_enc, return_counts=True)
        print("Class distribution:", dict(zip(unique, counts)))
        for u, c in zip(unique, counts):
            print(f"{label_names[u]:10s} : {c}")

        train_pipeline = Train_Inference_Pipeline(X, y_enc, label_names)
        train_pipeline.train_tinyml()
        train_pipeline.convert_to_int8_tflite_and_save()
        train_pipeline.preprare_int8_inference()
        train_pipeline.run_inference_int8()

        print("Labels:", label_names)


sound = SoundClassifier()
# sound.extract_features_from_audios()
# sound.save_feature_dataset()
# sound.merge_fsd_urban_datasets()
# sound.load_split_and_train_datasets()
sound.load_split_and_train_datasets_plus_silence()