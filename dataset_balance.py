import numpy as np
from collections import defaultdict

class Dataset_Balancer:
    def __init__(self, npz_path):
        self.npz_path = npz_path
        self.load_dataset()

    def load_dataset(self):
        data = np.load(self.npz_path, allow_pickle=True)
        self.X = list(data["features"])      # list of arrays (frames, n_mfcc)
        self.y = list(data["labels"])        # list of labels
        self.file_names = list(data["file_names"])
        self.audio_folds = list(data["audio_folds"])
        print(f"Loaded dataset: {len(self.X)} samples")

    # Perform undersampling
    def undersample(self, balanced_out_path=None, discarded_out_path=None):
        # Organize indices per class
        class_dict = defaultdict(list)
        for i, label in enumerate(self.y):
            class_dict[label].append(i)

        min_count = min(len(indices) for indices in class_dict.values())
        print("Undersampling: minimum class size =", min_count)

        balanced_indices = []
        discarded_indices = []

        for label, indices in class_dict.items():
            if len(indices) > min_count:
                keep = np.random.choice(indices, min_count, replace=False)
                discard = list(set(indices) - set(keep))
                balanced_indices.extend(keep)
                discarded_indices.extend(discard)
            else:
                balanced_indices.extend(indices)

        # Balanced dataset
        X_bal = [self.X[i] for i in balanced_indices]
        y_bal = [self.y[i] for i in balanced_indices]
        file_names_bal = [self.file_names[i] for i in balanced_indices]
        audio_folds_bal = [self.audio_folds[i] for i in balanced_indices]
        print(f"Undersampled dataset: {len(X_bal)} samples")
        # Discarded dataset
        X_disc = [self.X[i] for i in discarded_indices]
        y_disc = [self.y[i] for i in discarded_indices]
        file_names_disc = [self.file_names[i] for i in discarded_indices]
        audio_folds_disc = [self.audio_folds[i] for i in discarded_indices]
        print(f"Discarded dataset: {len(X_disc)} samples")
        # Save if paths provided
        if balanced_out_path:
            np.savez_compressed(
                balanced_out_path,
                file_names=np.array(file_names_bal, dtype=object),
                audio_folds=np.array(audio_folds_bal, dtype=object),
                features=np.array(X_bal, dtype=np.float32),
                labels=np.array(y_bal, dtype=object)
            )
            print("Balanced dataset saved to:", balanced_out_path)

        if discarded_out_path:
            np.savez_compressed(
                discarded_out_path,
                file_names=np.array(file_names_disc, dtype=object),
                audio_folds=np.array(audio_folds_disc, dtype=object),
                features=np.array(X_disc, dtype=np.float32),
                labels=np.array(y_disc, dtype=object)
            )
            print("Discarded dataset saved to:", discarded_out_path)

        return np.array(X_bal, dtype=np.float32), np.array(y_bal, dtype=object), \
               np.array(X_disc, dtype=np.float32), np.array(y_disc, dtype=object)

    # Oversampling
    def oversample(self, balanced_out_path=None,):
        # Organize indices per class
        class_dict = defaultdict(list)
        for i, label in enumerate(self.y):
            class_dict[label].append(i)

        max_count = max(len(indices) for indices in class_dict.values())
        print("Oversampling: target class size =", max_count)

        X_new = list(self.X)
        y_new = list(self.y)
        file_names_new = list(self.file_names)
        audio_folds_new = list(self.audio_folds)

        for label, indices in class_dict.items():
            count = len(indices)
            if count < max_count:
                # Number of samples to generate
                num_needed = max_count - count

                # Choose randomly from existing samples with replacement
                selected_indices = np.random.choice(indices, num_needed, replace=True)
                for idx in selected_indices:
                    X_new.append(np.copy(self.X[idx]))
                    y_new.append(label)
                    file_names_new.append(self.file_names[idx])
                    audio_folds_new.append(self.audio_folds[idx])


        # Save if path provided
        if balanced_out_path:
            np.savez_compressed(
                balanced_out_path,
                file_names=np.array(file_names_new, dtype=object),
                audio_folds=np.array(audio_folds_new, dtype=object),
                features=np.array(X_new, dtype=np.float32),
                labels=np.array(y_new, dtype=object)
            )
            print("Oversampled balanced dataset saved to:", balanced_out_path)


        print(f"Oversampling complete. New dataset size: {len(X_new)} samples")
        return np.array(X_new, dtype=np.float32), np.array(y_new, dtype=object)



# 'alarm_bell' 'crying' 'gun_shot_or_danger' 'normal_or_noise'
#  'scream_or_shout' 'silence' 'siren'