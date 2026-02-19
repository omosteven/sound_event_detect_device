from sortout_audios import Sortout_Audios
from preprocess_audio import Preprocess_Audio
from train_inference_pipeline import Train_Inference_Pipeline
from sklearn.preprocessing import LabelEncoder
from dataset_balance import Dataset_Balancer
import numpy as np

class SoundClassifier:
    def __init__(self):
        self.folder_name = ''
        Sortout = Sortout_Audios("raw_datasets/urban_sound8k", "./raw_datasets/fsd50k", "./raw_datasets/recording")

        # self.recorded_samples = Sortout.from_raw_recording()
        # print('sam:', self.recorded_samples)
        # urban_sound8k_by_fold, urban_sound8k_no_order = Sortout.from_urban_sound8k()
        # self.fsd50k_train_val, self.fsd50k_test = Sortout.from_fsd50k()
        # self.audio_samples = urban_sound8k_no_order
        self.audio_features = []
        self.out_path = "logmel_features_dataset_urban.npz"
        # print(self.fsd50k_train_val)
        # urban: siren -> 929, gun_shot -> 374

    def extract_features_from_audios(self):

        print("Total audio files:", len(self.audio_samples))

        for sample in self.audio_samples:

            file_name = sample[0]
            fold = sample[2]
            file_path = sample[3]
            label = sample[1]

            preprocess = Preprocess_Audio(file_path)

            features = preprocess.feature_extraction(mode="logmel")

            print(features)

            self.audio_features.append(
                (file_name, fold, features, label)
            )

        print("Extracted features:", len(self.audio_features))

    def save_feature_dataset(self):

        file_names = []
        folds = []
        features_list = []
        labels = []

        for fname, fold, feats, label in self.audio_features:
            file_names.append(fname)
            folds.append(fold)
            features_list.append(feats)
            labels.append(label)

        # dtype=np.float32
        X = np.array(features_list)
        y = np.array(labels)

        np.savez_compressed(
            self.out_path,
            file_names=np.array(file_names),
            audio_folds=np.array(folds),
            features=X,
            labels=y
        )

        print("Saved dataset:", self.out_path)
        print("Features shape:", X.shape)
        print("Labels shape:", y.shape)

    def merge_datasets(self):
        # the  order
        # merge fsd train + fsd test -> fsd
        # merge fsd  + urban -> fsd_urban
        # merge fsd_urban + record -> all
        data1 = np.load("./teacher_yamnet/raw_features_dataset_fsd_urban.npz", allow_pickle=True)
        data2 = np.load("./teacher_yamnet/raw_features_dataset_recording.npz", allow_pickle=True)

        X1 = data1["features"]
        y1 = data1["labels"]

        X2 = data2["features"]
        y2 = data2["labels"]

        print("Dataset 1 shape:", X1.shape, y1.shape)
        print("Dataset 2 shape:", X2.shape, y2.shape)
        # (4598, 300, 64, 1)(4598, )
        if X1.shape[1] != X2.shape[1]:
            raise ValueError(
                f"Feature dimension mismatch: {X1.shape[1]} vs {X2.shape[1]}"
            )

        X_merged = np.concatenate([X1, X2], axis=0)
        y_merged = np.concatenate([y1, y2], axis=0)

        print("Merged shape:", X_merged.shape, y_merged.shape)

        merged_dict = {
            "features": X_merged,
            "labels": y_merged
        }

        for key in ["file_names", "audio_folds", "paths"]:
            if key in data1 and key in data2:
                merged_dict[key] = np.concatenate(
                    [data1[key], data2[key]], axis=0
                )

        # Counter({'normal_or_noise': 1475, 'gun_shot_or_danger': 1245, 'siren': 967, 'scream_or_shout': 472, 'alarm_bell': 420, 'silence': 222, 'crying': 125})
        np.savez_compressed('./teacher_yamnet/raw_features_dataset_all.npz', **merged_dict)

        print("Saved merged dataset to:")

        from collections import Counter
        print("Class distribution after merge:")
        print(Counter(y_merged))


    def load_split_and_train_datasets(self):
        teacher_data = np.load("./teacher_yamnet/raw_features_dataset_all.npz", allow_pickle=True)
        student_data = np.load("./student_yamnet/logmel_features_dataset_all.npz", allow_pickle=True)
        X1 = teacher_data["features"].astype(np.float32)
        X2 = student_data["features"].astype(np.float32)
        y = teacher_data["labels"]  # (N,)

        le = LabelEncoder()

        y_enc = le.fit_transform(y)

        label_names = le.classes_
        print('labels:', label_names)
        np.save("label_names_raw_features.npy", label_names)

        unique, counts = np.unique(y_enc, return_counts=True)
        print("Class distribution:", dict(zip(unique, counts)))
        for u, c in zip(unique, counts):
            print(f"{label_names[u]:10s} : {c}")

        train_pipeline = Train_Inference_Pipeline(X1, X2, y_enc, label_names)
        # train_pipeline.train_model()
        train_pipeline.train_stage1()
        train_pipeline.train_stage2()
        train_pipeline.evaluate_embedding_similarity()
        train_pipeline.convert_to_int8_tflite_and_save()
        train_pipeline.prepare_int8_inference()
        train_pipeline.run_inference_int8()

        print("Labels:", label_names)


    def load_and_balance_samples_in_datasets(self):
        # dataset_path =  "audio_features_dataset_record_fsd_urban_merged.npz"
        dataset_path = "raw_features_dataset_all.npz"
        dataset_balancer = Dataset_Balancer(dataset_path)
        dataset_balancer.load_dataset()
        # dataset_balancer.undersample("undersampled_audio_features_dataset_record_fsd_urban_merged.npz", "")
        dataset_balancer.oversample("oversampled_raw_features_dataset_all.npz")


sound = SoundClassifier()
# sound.extract_features_from_audios()
# sound.save_feature_dataset()
# sound.merge_datasets()
# sound.load_and_balance_samples_in_datasets()
sound.load_split_and_train_datasets()
