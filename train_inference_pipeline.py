import numpy as np
import tensorflow as tf
from tensorflow import keras
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from sklearn.metrics.pairwise import cosine_similarity
from tensorflow.python.framework.convert_to_constants import convert_variables_to_constants_v2


class Train_Inference_Pipeline:
    """
    Pipeline to train a student audio model using teacher embeddings (distillation)
    from YAMNet features and student log-mel features.
    """

    def __init__(
        self,
        teacher_features: np.ndarray,    # (N, 1024)
        student_features: np.ndarray,    # (N, 300, 64, 1)
        labels: np.ndarray,              # (N,)
        label_names: list[str],
    ):
        self.teacher = teacher_features.astype(np.float32)
        self.student = student_features.astype(np.float32)

        self.y = labels.astype(np.int32)
        self.label_names = label_names
        self.num_classes = len(np.unique(self.y))
        print(f"Total classes: {self.num_classes}")

        # Train/validation split
        (self.X_train, self.X_val,
         self.teacher_train, self.teacher_val,
         self.y_train, self.y_val) = train_test_split(
            self.student,
            self.teacher,
            self.y,
            test_size=0.2,
            random_state=42,
            stratify=self.y
        )

        self.model: keras.Model | None = None
        self.interpreter: tf.lite.Interpreter | None = None

    # We Build up the Micro-YAMNet + Classifier
    def build_model(self):
        inputs = keras.layers.Input(shape=(300, 64, 1), name="student_input")

        # Layers 16 -> 32 -> 64 -> 128
        x = keras.layers.Conv2D(
            16, 3, strides=(2, 2), padding="same",
            use_bias=False, kernel_initializer="he_normal"
        )(inputs)
        x = keras.layers.BatchNormalization()(x)
        x = keras.layers.ReLU()(x)

        x = keras.layers.DepthwiseConv2D(
            3, padding="same", use_bias=False, depthwise_initializer="he_normal"
        )(x)
        x = keras.layers.BatchNormalization()(x)
        x = keras.layers.ReLU()(x)

        x = keras.layers.Conv2D(
            32, 1, use_bias=False, kernel_initializer="he_normal"
        )(x)
        x = keras.layers.BatchNormalization()(x)
        x = keras.layers.ReLU()(x)

        x = keras.layers.DepthwiseConv2D(
            3, strides=(2, 2), padding="same", use_bias=False, depthwise_initializer="he_normal"
        )(x)
        x = keras.layers.BatchNormalization()(x)
        x = keras.layers.ReLU()(x)

        x = keras.layers.Conv2D(
            64, 1, use_bias=False, kernel_initializer="he_normal"
        )(x)
        x = keras.layers.BatchNormalization()(x)
        x = keras.layers.ReLU()(x)

        x = keras.layers.DepthwiseConv2D(
            3, strides=(2, 2), padding="same", use_bias=False, depthwise_initializer="he_normal"
        )(x)
        x = keras.layers.BatchNormalization()(x)
        x = keras.layers.ReLU()(x)

        x = keras.layers.Conv2D(
            128, 1, use_bias=False, kernel_initializer="he_normal"
        )(x)
        x = keras.layers.BatchNormalization()(x)
        x = keras.layers.ReLU()(x)

        # Dropout some of the neurons
        x = keras.layers.Dropout(0.3)(x)

        x = keras.layers.GlobalAveragePooling2D()(x)

        # Student embedding (imitate teacher)
        embedding = keras.layers.Dense(1024, name="embedding")(x)
        embedding = keras.layers.Lambda(
            lambda t: tf.math.l2_normalize(t, axis=1),
            name="norm_embedding"
        )(embedding)

        # Classification head. Use softmax since it is multiclass
        classifier = keras.layers.Dense(
            self.num_classes, activation="softmax", name="classifier"
        )(embedding)

        self.model = keras.Model(inputs, [embedding, classifier])
        print("Model built successfully.")

    def train_stage1(self, epochs=30, batch_size=32):
        """
        Stage 1: We Train ONLY classification.
        No embedding loss.
        """

        if self.model is None:
            self.build_model()

        print("\n STAGE 1: Classification Only")

        self.model.compile(
            optimizer=keras.optimizers.Adam(3e-4),
            loss={
                "norm_embedding": lambda y_true, y_pred: 0.0,
                "classifier": "sparse_categorical_crossentropy"
            },
            loss_weights={
                "norm_embedding": 0.0,
                "classifier": 1.0
            },
            metrics={"classifier": "accuracy"}
        )

        history = self.model.fit(
            self.X_train,
            {"norm_embedding": self.teacher_train,
             "classifier": self.y_train},
            validation_data=(
                self.X_val,
                {"norm_embedding": self.teacher_val,
                 "classifier": self.y_val}
            ),
            epochs=epochs,
            batch_size=batch_size,
            verbose=1
        )

        return history

    def train_stage2(self, epochs=20, batch_size=32, alpha=0.05):
        """
        Stage 2: Fine-tune with LIGHT embedding distillation.
        """

        print("\nSTAGE 2: Light Distillation Fine-Tuning")

        def cosine_distill(y_true, y_pred):
            y_true = tf.math.l2_normalize(y_true, axis=1)
            y_pred = tf.math.l2_normalize(y_pred, axis=1)
            return 1 - tf.reduce_mean(tf.reduce_sum(y_true * y_pred, axis=1))

        self.model.compile(
            optimizer=keras.optimizers.Adam(1e-4),  # lower LR!
            loss={
                "norm_embedding": cosine_distill,
                "classifier": "sparse_categorical_crossentropy"
            },
            loss_weights={
                "norm_embedding": alpha,
                "classifier": 1 - alpha
            },
            metrics={"classifier": "accuracy"}
        )

        history = self.model.fit(
            self.X_train,
            {"norm_embedding": self.teacher_train,
             "classifier": self.y_train},
            validation_data=(
                self.X_val,
                {"norm_embedding": self.teacher_val,
                 "classifier": self.y_val}
            ),
            epochs=epochs,
            batch_size=batch_size,
            verbose=1
        )

        return history

    # Ww Compile with Distillation + Classification Loss
    def compile_model(self, alpha: float = 0.1):
        """
        alpha: weight for embedding distillation loss (cosine similarity)
        1-alpha: weight for classification loss
        """

        def cosine_distill(y_true, y_pred):
            y_true = tf.math.l2_normalize(y_true, axis=1)
            y_pred = tf.math.l2_normalize(y_pred, axis=1)
            return 1 - tf.reduce_mean(tf.reduce_sum(y_true * y_pred, axis=1))

        self.model.compile(
            optimizer=keras.optimizers.Adam(3e-4),
            loss={
                "norm_embedding": cosine_distill,
                "classifier": "sparse_categorical_crossentropy"
            },
            loss_weights={"norm_embedding": alpha, "classifier": 1 - alpha},
            metrics={"classifier": "accuracy"}
        )
        print("Model compiled with distillation + classification losses.")

    # Alternative Method: Train Model (only if not using Stage1 & Stage2 approach
    def train_model(self, alpha: float = 0.1, epochs: int = 30, batch_size: int = 32):
        if self.model is None:
            self.build_model()
        self.compile_model(alpha=alpha)

        self.model.summary()

        early_stop = keras.callbacks.EarlyStopping(
            monitor="val_classifier_accuracy",
            patience=10,
            restore_best_weights=True,
            mode="max"
        )

        history = self.model.fit(
            self.X_train,
            {"norm_embedding": self.teacher_train, "classifier": self.y_train},
            validation_data=(self.X_val, {"norm_embedding": self.teacher_val, "classifier": self.y_val}),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=[early_stop],
            verbose=1
        )

        print("\nValidation Classification Report:")
        _, class_pred = self.model.predict(self.X_val)
        y_pred = np.argmax(class_pred, axis=1)
        print(classification_report(self.y_val, y_pred, target_names=self.label_names))

        self.evaluate_embedding_similarity()

    # Do Cosine Similarity Check
    def evaluate_embedding_similarity(self):
        emb_pred, _ = self.model.predict(self.X_val)
        sim = cosine_similarity(emb_pred, self.teacher_val)
        mean_sim = np.mean(np.diag(sim))
        print("Mean cosine similarity between student and teacher embeddings:", mean_sim)

    # Export INT8 Model for Pico
    def convert_to_int8_tflite_and_save(self, filename="./yamnet_trained_models/micro_yamnet_int8.tflite", filename2="./yamnet_trained_models/micro_yamnet_float32.tflite"):
        clean_model = keras.Model(
            self.model.input,
            self.model.get_layer("classifier").output
        )

        model = clean_model

        @tf.function(input_signature=[tf.TensorSpec([None, 300, 64, 1], tf.float32)])
        def serving_fn(X):
            return model(X)

        concrete_func = serving_fn.get_concrete_function()
        frozen_func = convert_variables_to_constants_v2(concrete_func)
        frozen_graph_def = frozen_func.graph.as_graph_def()

        converter = tf.lite.TFLiteConverter.from_concrete_functions([frozen_func])
        converter.optimizations = [tf.lite.Optimize.DEFAULT]

        def rep_data_gen():
            for i in range(min(200, len(self.X_train))):
                yield [self.X_train[i:i + 1]]

        converter.representative_dataset = rep_data_gen
        converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]

        converter_float = converter
        converter_float.inference_input_type = tf.float32
        converter_float.inference_output_type = tf.float32
        converter_float_model = converter_float.convert()
        with open(filename2, "wb") as f:
            f.write(converter_float_model)

        converter.inference_input_type = tf.int8
        converter.inference_output_type = tf.int8

        tflite_model = converter.convert()
        with open(filename, "wb") as f:
            f.write(tflite_model)

        print(f"INT8 TFLite model saved: {filename}, size: {len(tflite_model)/1024:.2f} KB")

    # We Prepare INT8 Inference
    def prepare_int8_inference(self, model_path="micro_yamnet_int8.tflite"):
        self.interpreter = tf.lite.Interpreter(model_path=model_path)
        self.interpreter.allocate_tensors()

        self.input_details = self.interpreter.get_input_details()
        self.output_details = self.interpreter.get_output_details()

        self.input_scale, self.input_zero_point = self.input_details[0]["quantization"]
        self.output_scale, self.output_zero_point = self.output_details[0]["quantization"]

        print("INT8 interpreter ready.")
        print("Input shape:", self.input_details[0]["shape"])
        print("Input quantization:", self.input_scale, self.input_zero_point)

    def predict_single_int8(self, x: np.ndarray):
        x = np.expand_dims(x, 0)
        x_q = np.clip(np.round(x / self.input_scale + self.input_zero_point), -128, 127).astype(np.int8)
        self.interpreter.set_tensor(self.input_details[0]["index"], x_q)
        self.interpreter.invoke()
        y_q = self.interpreter.get_tensor(self.output_details[0]["index"])
        y = self.output_scale * (y_q.astype(np.float32) - self.output_zero_point)
        return np.argmax(y), tf.nn.softmax(y).numpy()[0]

    def run_inference_int8(self):
        if self.interpreter is None:
            raise RuntimeError("Call prepare_int8_inference() first.")

        correct = 0
        total = len(self.y_val)
        print("\nRunning INT8 validation inference...")

        for i in range(total):
            pred, probs = self.predict_single_int8(self.X_val[i])
            true_label = self.y_val[i]
            if pred == true_label:
                correct += 1
            print(f"True: {self.label_names[true_label]:15s} | Pred: {self.label_names[pred]:15s} | Confidence: {np.max(probs):.4f}")

        accuracy = correct / total
        print("\nINT8 Validation Accuracy:", accuracy)
        print(f"Correct: {correct}/{total}")
