import numpy as np
import sounddevice as sd
import librosa
import tensorflow as tf

# -------------------------------
# Configuration
# -------------------------------
SAMPLE_RATE = 8000
RECORD_SECONDS = 10.0
N_MFCC = 8
FRAME_SIZE_MS = 25
HOP_SIZE_MS = 10
N_FRAMES = 300

# Derived
FRAME_SIZE = int(FRAME_SIZE_MS * SAMPLE_RATE / 1000)   # 200 samples
HOP_SIZE   = int(HOP_SIZE_MS * SAMPLE_RATE / 1000)     # 80 samples
N_FFT = FRAME_SIZE

# -------------------------------
# Load label names
# -------------------------------
label_names = np.load("label_names_fsd_urban_merged_with_silence.npy")
print("Labels:", label_names)

# -------------------------------
# Load int8 TFLite model
# -------------------------------
interpreter = tf.lite.Interpreter(model_path="sound_model_32_int8_fsd_urban_silence_merged_cnn.tflite")
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

input_scale, input_zero_point = input_details[0]["quantization"]
output_scale, output_zero_point = output_details[0]["quantization"]

print("Input quant:", input_scale, input_zero_point)
print("Output quant:", output_scale, output_zero_point)
print("Model input shape:", input_details[0]["shape"])  # should be (1, 300, 8, 1)

# -------------------------------
# Record audio from mic
# -------------------------------
def record_audio(seconds=10.0, sr=8000):
    print(f"Recording for {seconds} seconds...")
    audio = sd.rec(int(seconds * sr), samplerate=sr, channels=1, dtype="float32")
    sd.wait()
    audio = audio.flatten()
    print("Recording done.")
    return audio

# -------------------------------
# Extract MFCC frames EXACTLY like training
# -------------------------------
def extract_mfcc_frames(audio):
    # 1️⃣ Ensure mono
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)

    # 2️⃣ Cap / pad to max duration
    max_samples = int(RECORD_SECONDS * SAMPLE_RATE)
    if len(audio) > max_samples:
        audio = audio[:max_samples]
    else:
        pad = max_samples - len(audio)
        audio = np.pad(audio, (0, pad))

    # 3️⃣ Compute MFCC (frame-by-frame, no aggregation)
    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=SAMPLE_RATE,
        n_mfcc=N_MFCC,
        n_fft=FRAME_SIZE,
        hop_length=HOP_SIZE,
        win_length=FRAME_SIZE,
        n_mels=20,
        fmax=SAMPLE_RATE // 2,
        window="hann",
        center=False
    )  # shape: (8, T)

    mfcc = mfcc.T  # (T, 8)

    # 4️⃣ Fix to exactly 300 frames (pad or crop)
    if mfcc.shape[0] < 300:
        mfcc = np.pad(mfcc, ((0, 300 - mfcc.shape[0]), (0, 0)))
    else:
        mfcc = mfcc[:300, :]

    # 5️⃣ Add channel dimension for CNN
    mfcc = mfcc[..., np.newaxis]   # (300, 8, 1)

    return mfcc.astype(np.float32)

# -------------------------------
# Run prediction on raw audio
# -------------------------------
def predict_from_audio(audio):
    # 1️⃣ Extract MFCC frames (300, 8, 1)
    x = extract_mfcc_frames(audio)

    # 2️⃣ Quantize to int8
    x_q = np.round(x / input_scale + input_zero_point).astype(np.int8)
    x_q = x_q.reshape(1, 300, 8, 1)

    # 3️⃣ Run inference
    interpreter.set_tensor(input_details[0]["index"], x_q)
    interpreter.invoke()

    y_q = interpreter.get_tensor(output_details[0]["index"])

    # 4️⃣ Dequantize output
    y_float = output_scale * (y_q.astype(np.float32) - output_zero_point)

    # 5️⃣ Softmax in float (not on Pico)
    probs = tf.nn.softmax(y_float).numpy()[0]

    pred_id = int(np.argmax(probs))
    pred_label = label_names[pred_id]
    confidence = float(probs[pred_id])

    return pred_label, confidence, probs

# -------------------------------
# Main
# -------------------------------
if __name__ == "__main__":
    audio = record_audio(RECORD_SECONDS, SAMPLE_RATE)

    label, conf, probs = predict_from_audio(audio)

    print("\n--- Prediction Result ---")
    for i, name in enumerate(label_names):
        print(f"{name:15s}: {probs[i]:.3f}")

    print(f"\nPredicted sound: {label}  (confidence: {conf:.3f})")
