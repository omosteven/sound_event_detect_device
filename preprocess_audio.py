import numpy as np
import soundfile as sf
import librosa

class Preprocess_Audio:
    def __init__(self,
                 filepath,
                 sample_rate=8000,
                 max_duration=3.0,   # 3 seconds for CNN input
                 n_mfcc=8,
                 frame_size_ms=25,
                 hop_size_ms=10,
                 n_mels=20,
                 max_frames=300):     # 300 frames for 3s
        self.filepath = filepath
        self.sample_rate = sample_rate
        self.max_duration = max_duration
        self.n_mfcc = n_mfcc
        self.frame_size_ms = frame_size_ms
        self.hop_size_ms = hop_size_ms
        self.n_mels = n_mels
        self.max_frames = max_frames

        # Derived parameters
        self.frame_size = int(self.frame_size_ms * self.sample_rate / 1000)  # 25ms -> 200 samples
        self.hop_size   = int(self.hop_size_ms * self.sample_rate / 1000)    # 10ms -> 80 samples
        self.n_fft = self.frame_size  # FFT size

    # -------------------------------
    # 1️⃣ Load, resample, normalize
    # -------------------------------
    def load_audio(self):
        audio, sr = sf.read(self.filepath)

        # Convert to mono
        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)

        # Resample if needed
        if sr != self.sample_rate:
            audio = librosa.resample(audio, orig_sr=sr, target_sr=self.sample_rate)
            sr = self.sample_rate

        # Cap to max_duration
        max_samples = int(self.max_duration * sr)
        if len(audio) > max_samples:
            audio = audio[:max_samples]

        # Normalize
        audio = audio - np.mean(audio)
        audio = audio / (np.max(np.abs(audio)) + 1e-9)

        return audio, sr

    # -------------------------------
    # 2️⃣ Extract MFCC frames (time × n_mfcc)
    # -------------------------------
    def audio_to_mfcc_frames(self, audio, sr):
        mfcc = librosa.feature.mfcc(
            y=audio,
            sr=sr,
            n_mfcc=self.n_mfcc,
            n_fft=self.n_fft,
            hop_length=self.hop_size,
            win_length=self.n_fft,
            n_mels=self.n_mels,
            fmax=sr // 2,
            window="hann",
            center=False
        )  # shape (n_mfcc, T)

        mfcc = mfcc.T  # (T, n_mfcc)

        # -------------------------------
        # 3️⃣ Pad / truncate to fixed length
        # -------------------------------
        if mfcc.shape[0] < self.max_frames:
            pad = np.zeros((self.max_frames - mfcc.shape[0], self.n_mfcc))
            mfcc = np.vstack([mfcc, pad])
        else:
            mfcc = mfcc[:self.max_frames]

        return mfcc.astype(np.float32)  # (max_frames, n_mfcc)

    # -------------------------------
    # 4️⃣ Final feature extraction API
    # -------------------------------
    def feature_extraction(self):
        audio, sr = self.load_audio()
        mfcc_frames = self.audio_to_mfcc_frames(audio, sr)
        return mfcc_frames  # (300, 8)
