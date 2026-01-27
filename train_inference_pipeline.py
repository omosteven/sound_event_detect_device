import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report

class Train_Inference_Pipeline:
    def __init__(self, features, labels, label_names):
        self.X = features
        self.y = labels
        self.label_names = label_names
        self.y_shuffled = np.random.permutation(labels)
        self.num_classes = len(np.unique(labels))
        # self.num_classes = 3
        print("total no of classses:", self.num_classes)
        self.X_train, self.X_val, self.y_train, self.y_val = train_test_split(features, labels, test_size=0.25, random_state=42, stratify=labels)
        # use this split below for shuffle  based validation test . If 1.0, then there is data leakage in the  dataset
        # self.X_train, self.X_val, self.y_train, self.y_val = train_test_split(features, self.y_shuffled, test_size=0.2, random_state=42, stratify=self.y_shuffled)
        self.model = None

        self.input_scale = None
        self.input_zero_point = None
        self.output_scale = None
        self.output_zero_point = None
        self.interpreter = None
        self.input_details = None
        self.output_details = None


    def train_tinyml(self):
        print("Tiny CNN training started")
        print('tf:',tf.__version__)
        # print('keras:',tf.keras.__version__)
        self.model = keras.Sequential([
            layers.Input(shape=(300,8,1)),

            layers.Conv2D(8, (3,3), padding='same', activation='relu'),
            layers.MaxPooling2D((2,2)),

            layers.Conv2D(16, (3,3), padding='same', activation='relu'),
            layers.MaxPooling2D((2,2)),

            layers.Conv2D(32, (3,3), padding='same', activation='relu'),

            layers.GlobalAveragePooling2D(),

            layers.Dense(32, activation='relu'),
            layers.Dense(self.num_classes, activation='softmax')
        ])

        self.model.compile(
            optimizer = keras.optimizers.Adam(learning_rate=0.001),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"]
        )
        self.model.summary()

        history = self.model.fit(
            self.X_train, self.y_train,
            validation_data = (self.X_val, self.y_val),
            epochs=400,
            batch_size=32, verbose=0,
        )

        val_loss, val_acc = self.model.evaluate(self.X_val, self.y_val, verbose=0)
        y_pred = np.argmax(self.model.predict(self.X_val), axis=1)
        print('Classification report', classification_report(self.y_val, y_pred, target_names=self.label_names))
        print("validation accuracy:", val_acc)
        print("Training completed")
        # self.model.export("float_model_cnn")

    def representative_data_gen(self):
        for i in range(min(200, self.X_train.shape[0])):
            # Needs shape (1,300,8,1)
            yield [self.X_train[i:i+1].astype(np.float32)]

    def convert_to_int8_tflite_and_save(self):

        converter = tf.lite.TFLiteConverter.from_keras_model(self.model)
        # converter = tf.lite.TFLiteConverter.from_saved_model("float_model")
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.representative_dataset = self.representative_data_gen

        converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        converter.inference_input_type = tf.int8
        converter.inference_output_type = tf.int8

        converter._experimental_disable_per_channel = True
        converter.experimental_enable_resource_variables = False

        tflite_model = converter.convert()

        #Save the model for PICO
        with open("sound_model_32_int8_fsd_urban_silence_merged_cnn.tflite", "wb") as f:
            f.write(tflite_model)
        print("Saved int8 model, size:", len(tflite_model), "bytes")

    def preprare_int8_inference(self):
        self.interpreter = tf.lite.Interpreter(model_path="sound_model_32_int8_fsd_urban_silence_merged_cnn.tflite")
        self.interpreter.allocate_tensors()

        self.input_details = self.interpreter.get_input_details()
        self.output_details = self.interpreter.get_output_details()

        self.input_scale, self.input_zero_point = self.input_details[0]["quantization"]
        self.output_scale, self.output_zero_point = self.output_details[0]["quantization"]
        print("Input quantization:", self.input_scale, self.input_zero_point)
        print("Output quantization:", self.output_scale, self.output_zero_point)


    def predict_each_int8(self, x_float):
        x_q = np.round(x_float / self.input_scale + self.input_zero_point).astype(np.int8)
        x_q = x_q.reshape(1, 300, 8, 1)

        self.interpreter.set_tensor(self.input_details[0]["index"], x_q)
        self.interpreter.invoke()

        y_q = self.interpreter.get_tensor(self.output_details[0]["index"])
        # Dequantize output to float32
        y_float = self.output_scale * (y_q.astype(np.float32) - self.output_zero_point)

        probs = tf.nn.softmax(y_float).numpy()[0]
        pred = np.argmax(probs)
        return pred, probs

    def run_inference_int8(self):
        correct = 0
        for i in range(len(self.y_val)):
            y_pred, y_probs = self.predict_each_int8(self.X_val[i])
            pred_label = y_pred
            if pred_label == self.y_val[i]:
                correct += 1
            print("True Value:", self.y_val[i], "Pred:", pred_label, 'Probs:', y_probs)
        print("total correct predictions:", correct, "total predictions:", len(self.y_val))

