import os
import re
import pandas as pd
from collections import Counter

root_data = "raw_datasets"

# sort out important audios by classes
class_names = ['siren', 'gun_shot', 'screaming', 'normal', 'distress']

class Sortout_Audios:
    def __init__(self, urban_sound8k_folder, fsd50k_folder, recorded_samples_folder):
        self.urban_sound8k = [os.path.join(urban_sound8k_folder, folder) for folder in os.listdir(urban_sound8k_folder) if
         os.path.isdir(os.path.join(urban_sound8k_folder, folder))]

        self.fsd50k = [os.path.join(fsd50k_folder, folder) for folder in os.listdir(fsd50k_folder) if
         os.path.isdir(os.path.join(fsd50k_folder, folder))]

        self.recorded_samples = [os.path.join(recorded_samples_folder, folder) for folder in os.listdir(recorded_samples_folder) if
                       os.path.isdir(os.path.join(recorded_samples_folder, folder))]

    def from_raw_recording(self):
        total_samples = 0
        audios = []

        for folder in self.recorded_samples:
            audio_folders = []
            for file in os.listdir(folder):
                if len(file) < 11:
                    continue
                path = os.path.join(folder, file)
                total_samples += 1
                match = re.match(r"^([^_]+)_", file)
                if not match:
                    continue

                file_label = match.group(1)
                audio_folders.append((file, file_label, file_label, path))
            audios.extend(audio_folders)
        return audios

    def from_urban_sound8k(self):
        needed_audios_order_by_fold = {}
        needed_audios_no_order = []
        classes_file_name_map = {
            # '0' : 'air_conditioner',
            # '1' : 'car_horn',
            # '2' : 'children_playing',
            # '3' : 'dog_bark',
            # '4' : 'drilling',
            # '5' : 'engine_idling',
            '6' : 'gun_shot',
            # '7' : 'jackhammer',
            '8' : 'siren',
            # '9' : 'street_music'
        }

        classes_to_restructure_datasets_mapping = {
            'siren':'siren',
            'gun_shot':'gun_shot_or_danger'
        }
        total_samples = 0
        total_needed_samples = 0

        def add_audio(file):
            file_class = re.search(r"-(\d+)-", file)
            file_class_id = file_class.group(1)
            needed_sample = 0
            file_class_name = classes_file_name_map.get(file_class_id)
            if file_class_name != None:
                needed_sample += 1
                audio_folders.append((file, classes_to_restructure_datasets_mapping.get(file_class_name), folder_name, path))
            return needed_sample

        for folder in self.urban_sound8k:
            audio_folders = []
            folder_name = folder[27:]
            for file in os.listdir(folder):
                path = os.path.join(folder, file)
                total_samples += 1
                if len(file) > 5:
                    increment_needed_sample = add_audio(file)
                    total_needed_samples += increment_needed_sample
                else:
                    for inner_file in file:
                        if len(file) > 5:
                            increment_needed_sample = add_audio(inner_file)
                            total_needed_samples += increment_needed_sample
            needed_audios_no_order.extend(audio_folders)
            needed_audios_order_by_fold.update({
                folder_name : audio_folders
            })

        print("Final dataset size:", len(needed_audios_no_order))
        # Optional: quick sanity check

        print("Class dataset distribution:",
              Counter([x[1] for x in needed_audios_no_order]))

        return needed_audios_order_by_fold, needed_audios_no_order
        # print(needed_audios)
        # print(total_samples, total_needed_samples)

    def from_fsd50k(self):
        # classes_to_track_mapping = {
        #     'Human_Voice' : ['Speech', 'Shout', 'Screaming', 'Laughter'],
        #     'Bell':['Church_bell', 'Jingle_bell', 'Cowbell'],
        #     'Alarm': ['Siren', 'Alarm_clock', 'Fire_alarm' ]
        # }
        # if shout and Crying_and_sobbing/Applause, it should fall under yell but we no need yell
        #  Siren + Walk_and_footsteps = useless/should be discarded
        # siren+alarm = good
        discard  = [403439]
        classes_to_restructure_datasets_mapping = {
            'Siren': 'siren',

            'Doorbell': 'alarm_bell',
            'Car_alarm': 'alarm_bell',

            'Screaming': 'scream_or_shout',
            'Crying_and_sobbing': 'scream_or_shout',
            'Groan' : 'scream_or_shout',
            'Shout': 'scream_or_shout',
            # 'Laughter': 'laughter',
            'Speech': 'normal_or_noise',
            'Church_bell': 'alarm_bell',
            'Jingle_bell': 'alarm_bell',
            'Cowbell': 'alarm_bell',
            'Chime': 'alarm_bell',
            'Bicycle_bell': 'alarm_bell',
            'Gunshot_and_gunfire': 'gun_shot_or_danger',
            # 'Fireworks': 'gun_shot_or_danger',
            # 'Explosion': 'danger_bang',
            # 'Thunderstorm': 'danger_bang',
            'Background_noise': 'normal_or_noise',
            'White_noise': 'normal_or_noise'
        }

        train_val_dataset_labels = pd.read_csv("./raw_datasets/fsd50k/FSD50K.ground_truth/dev.csv")
        test_dataset_labels = pd.read_csv("./raw_datasets/fsd50k/FSD50K.ground_truth/eval.csv")

        train_val_file_id_to_label_map = {}
        test_file_id_to_label_map = {}
        for _, row in train_val_dataset_labels.iterrows():
            fname = str(row["fname"])
            labels = row["labels"]
            split = row["split"]
            train_val_file_id_to_label_map[fname] = (labels, split)

        for _, row in test_dataset_labels.iterrows():
            fname = str(row["fname"])
            labels = row["labels"]
            test_file_id_to_label_map[fname] = (labels)

        final_dataset = []
        final_test_dataset = []

        def add_to_train():
            for file in os.listdir(folder):

                match = re.match(r"^(\d+)\.wav$", file)
                if not match:
                    continue

                file_id = match.group(1)

                # Check if this file exists in CSV
                if file_id not in train_val_file_id_to_label_map:
                    continue

                labels_str, split = train_val_file_id_to_label_map[str(file_id)]

                # Split aggregated labels
                raw_labels = [l.strip() for l in labels_str.split(",")][::-1]

                # filter out samples with too many labels a they result to noise
                if len(raw_labels) > 3:
                    continue
                # Find first label that we care about
                final_label = None

                for raw_label in raw_labels:
                    if raw_label in classes_to_restructure_datasets_mapping:
                        final_label = classes_to_restructure_datasets_mapping[raw_label]
                        break  # take the first matching class

                # If none of the labels are relevant, skip
                if final_label is None:
                    continue

                full_path = os.path.join(folder, file)
                folder_name = os.path.basename(folder)

                final_dataset.append(
                    (file, final_label, folder_name, full_path, split)
                )

        def add_to_test():
            for file in os.listdir(folder):
                match = re.match(r"^(\d+)\.wav$", file)
                if not match:
                    continue

                file_id = match.group(1)

                # Check if this file exists in CSV
                if file_id not in test_file_id_to_label_map:
                    continue

                labels_str = test_file_id_to_label_map[str(file_id)]

                # Split aggregated labels
                raw_labels = [l.strip() for l in labels_str.split(",")][::-1]

                if len(raw_labels) > 3:
                    continue
                # Find first label that we care about
                final_label = None

                for raw_label in raw_labels:
                    if raw_label in classes_to_restructure_datasets_mapping:
                        final_label = classes_to_restructure_datasets_mapping[raw_label]
                        break  # take the first matching class

                # If none of the labels are relevant, skip
                if final_label is None:
                    continue

                full_path = os.path.join(folder, file)
                folder_name = os.path.basename(folder)

                final_test_dataset.append(
                    (file, final_label, folder_name, full_path, 'test')
                )

        for folder in self.fsd50k:
            print("Scanning folder:", folder)
            if "FSD50K.dev_audio"  in folder:
                add_to_train()
            elif "" in folder:
                add_to_test()
            else:
                continue


        print('len of dev.csv:', len(train_val_file_id_to_label_map))
        print("Final dataset size:", len(final_dataset))
        print('len of eval.csv:', len(test_file_id_to_label_map))
        print("Final test dataset size:", len(final_test_dataset))
        # Optional: quick sanity check

        print("Class  train/val distribution:",
              Counter([x[1] for x in final_dataset]))

        print("Class  val distribution:",
              Counter([x[1] for x in final_test_dataset]))

        # print("Final datasets here", final_dataset)
        return final_dataset, final_test_dataset

# /urban_sound8k
