import numpy as np
import sounddevice as sd
import tensorflow as tf
import librosa


class MicrophoneClassifier:

    def __init__(
        self,
        model_path="./yamnet_trained_models/micro_yamnet_int8_2stage.tflite",
        labels_path="label_names_raw_features.npy",
        sample_rate=16000,
        record_seconds=3.0,
    ):

        self.SR = sample_rate
        self.RECORD_SECONDS = record_seconds
        self.RMS_THRESHOLD = 0.01

        # Load labels
        self.label_names = np.load(labels_path, allow_pickle=True)

        # Load TFLite model
        self.interpreter = tf.lite.Interpreter(model_path=model_path)
        self.interpreter.allocate_tensors()

        self.input_details = self.interpreter.get_input_details()
        self.output_details = self.interpreter.get_output_details()

        print("Input shape:", self.input_details[0]["shape"])
        print("Input dtype:", self.input_details[0]["dtype"])

        self.input_scale, self.input_zero = self.input_details[0]["quantization"]
        self.output_scale, self.output_zero = self.output_details[0]["quantization"]

    # Record Audio
    def record_audio(self):
        print(f"\nRecording for {self.RECORD_SECONDS} seconds...")
        audio = sd.rec(
            int(self.RECORD_SECONDS * self.SR),
            samplerate=self.SR,
            channels=1,
            dtype="float32",
        )
        sd.wait()
        return audio.flatten()

    # Perform Silence Detection based on RMS Energy Technique
    def is_silence(self, audio):
        rms = np.sqrt(np.mean(audio ** 2))
        print("RMS Energy:", rms)
        return rms < self.RMS_THRESHOLD

    # Extrcat  Logmel the same way it is done during preprocessing
    def extract_logmel(self, audio):

        TARGET_SR = 16000
        MAX_DURATION = 3.0
        MAX_SAMPLES = int(TARGET_SR * MAX_DURATION)

        FRAME_SIZE = int(25 * TARGET_SR / 1000)
        HOP_SIZE = int(10 * TARGET_SR / 1000)
        N_FFT = FRAME_SIZE
        MAX_FRAMES = 300

        # Remove DC offset
        audio = audio - np.mean(audio)

        # Pad / truncate waveform
        if len(audio) < MAX_SAMPLES:
            pad = np.zeros(MAX_SAMPLES - len(audio), dtype=np.float32)
            audio = np.concatenate([audio, pad])
        else:
            audio = audio[:MAX_SAMPLES]

        # STFT
        stft = librosa.stft(
            y=audio,
            n_fft=N_FFT,
            hop_length=HOP_SIZE,
            win_length=N_FFT,
            window="hann",
            center=False,
        )

        magnitude = np.abs(stft) ** 2

        mel_spec = librosa.feature.melspectrogram(
            S=magnitude,
            sr=TARGET_SR,
            n_mels=64,
            fmax=TARGET_SR // 2,
        )

        log_mel = np.log(mel_spec + 1e-6)
        log_mel = log_mel.T  # (T, 64)

        # Pad / truncate frames
        if log_mel.shape[0] < MAX_FRAMES:
            pad = np.zeros((MAX_FRAMES - log_mel.shape[0], 64), dtype=np.float32)
            log_mel = np.vstack([log_mel, pad])
        else:
            log_mel = log_mel[:MAX_FRAMES]

        return log_mel.astype(np.float32)

    # RUn the inference here
    def predict(self, audio):
        # Silence gate
        if self.is_silence(audio):
            print("\nPredicted label: silence (energy gate)")
            # return None, None

        # Extract features
        features = self.extract_logmel(audio)

        # Add channel + batch dimension
        features = np.expand_dims(features, axis=-1)   # (300, 64, 1)
        features = np.expand_dims(features, axis=0)    # (1, 300, 64, 1)
        x_q = np.clip(
            np.round(features / self.input_scale + self.input_zero),
            -128,
            127,
        ).astype(np.int8)

        # Inference
        self.interpreter.set_tensor(self.input_details[0]["index"], x_q)
        self.interpreter.invoke()

        y_q = self.interpreter.get_tensor(self.output_details[0]["index"])

        # Dequantize
        y = self.output_scale * (y_q.astype(np.float32) - self.output_zero)

        probs = tf.nn.softmax(y).numpy()[0]
        pred = np.argmax(probs)

        return pred, probs

    def run(self):
        audio = self.record_audio()
        pred, probs = self.predict(audio)

        if pred is None:
            return

        print(f"\nPredicted label: {self.label_names[pred]}")
        print("\nClass probabilities:")
        for i, name in enumerate(self.label_names):
            print(f"{name:20s}: {probs[i]:.4f}")

if __name__ ==  "__main__":
    mic = MicrophoneClassifier()
    mic.run()