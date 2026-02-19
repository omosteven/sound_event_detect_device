import numpy as np
import soundfile as sf
import librosa

import tensorflow as tf
import tensorflow_hub  as hub

class Preprocess_Audio:
    def __init__(self,
                 filepath,
                 sample_rate=8000,
                 max_duration=3.0,   # 3 seconds
                 n_mfcc=8,
                 frame_size_ms=25,
                 hop_size_ms=10,
                 n_mels=20,
                 max_frames=300):

        self.filepath = filepath
        self.sample_rate = sample_rate
        self.max_duration = max_duration
        self.n_mfcc = n_mfcc
        self.frame_size_ms = frame_size_ms
        self.hop_size_ms = hop_size_ms
        self.n_mels = n_mels
        self.max_frames = max_frames

        # Derived parameters
        self.frame_size = int(self.frame_size_ms * self.sample_rate / 1000)
        self.hop_size  = int(self.hop_size_ms * self.sample_rate / 1000)
        self.n_fft = self.frame_size

        self.max_samples = int(self.sample_rate * self.max_duration)

        self.yamnet = hub.load("https://tfhub.dev/google/yamnet/1")

    # Load sample
    def load_audio(self):
        audio, sr = sf.read(self.filepath)

        # Convert to mono
        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)

        # Convert int16 → float32 preserving loudness
        if audio.dtype == np.int16:
            audio = audio.astype(np.float32) / 32768.0
        else:
            audio = audio.astype(np.float32)

        # Remove DC offset only
        audio = audio - np.mean(audio)

        # Resample if needed
        if sr != self.sample_rate:
            audio = librosa.resample(audio, orig_sr=sr, target_sr=self.sample_rate)
            sr = self.sample_rate

        return audio, sr

    # extract raw waveform
    def audio_to_raw_frames(self, audio):

        if len(audio) < self.max_samples:
            pad = np.zeros(self.max_samples - len(audio), dtype=np.float32)
            audio = np.concatenate([audio, pad])
        else:
            audio = audio[:self.max_samples]

        # Add channel dimension for CNN
        audio = np.expand_dims(audio, axis=-1)

        return audio.astype(np.float32)  # (max_samples, 1)

    # Extract  MFCC from audio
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
        )

        mfcc = mfcc.T  # (T, n_mfcc)

        if mfcc.shape[0] < self.max_frames:
            pad = np.zeros((self.max_frames - mfcc.shape[0], self.n_mfcc), dtype=np.float32)
            mfcc = np.vstack([mfcc, pad])
        else:
            mfcc = mfcc[:self.max_frames]

        return mfcc.astype(np.float32)


    def load_and_resample_yamnet(self):
        TARGET_SR = 16000
        EMBED_SIZE = 1024
        waveform, sr = librosa.load(self.filepath, sr=TARGET_SR, mono=True)
        return waveform.astype(np.float32)

    def extract_embedding_yamnet(self, waveform):
        waveform_tensor = tf.convert_to_tensor(waveform)
        scores, embeddings, spectrogram = self.yamnet(waveform_tensor)

        embedding_vector = tf.reduce_mean(embeddings, axis=0)
        return embedding_vector.numpy()

    def build_embedding_yamnet(self):
        waveform = self.load_and_resample_yamnet()
        emb = self.extract_embedding_yamnet(waveform)
        return np.array(emb)


    # Convert audio to Yamnet-style Log-Mel Spectrogram
    def audio_to_logmel_spectrogram(self, audio, sr):
        # Ensure correct length (3 sec fixed)
        if len(audio) < self.max_samples:
            pad = np.zeros(self.max_samples - len(audio), dtype=np.float32)
            audio = np.concatenate([audio, pad])
        else:
            audio = audio[:self.max_samples]

        # STFT
        stft = librosa.stft(
            y=audio,
            n_fft=self.n_fft,
            hop_length=self.hop_size,
            win_length=self.n_fft,
            window="hann",
            center=False
        )

        magnitude = np.abs(stft) ** 2  # power spectrogram

        # Apply  Mel filterbank (YAMNet uses 64 mel bins)
        mel_spec = librosa.feature.melspectrogram(
            S=magnitude,
            sr=sr,
            n_mels=64,
            fmax=sr // 2
        )

        # Log scaling
        log_mel = np.log(mel_spec + 1e-6)

        # Transpose to (T, n_mels)
        log_mel = log_mel.T

        # Pad or truncate to fixed frame length
        if log_mel.shape[0] < self.max_frames:
            pad = np.zeros((self.max_frames - log_mel.shape[0], 64), dtype=np.float32)
            log_mel = np.vstack([log_mel, pad])
        else:
            log_mel = log_mel[:self.max_frames]

        return log_mel.astype(np.float32)

    def build_logmel_feature(self):
        audio, sr = self.load_audio()

        # Force 16kHz like YAMNet
        if sr != 16000:
            audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)
            sr = 16000

        # Update internal params to match 16kHz
        self.sample_rate = 16000
        self.max_samples = int(16000 * self.max_duration)
        self.frame_size = int(self.frame_size_ms * 16000 / 1000)
        self.hop_size = int(self.hop_size_ms * 16000 / 1000)
        self.n_fft = self.frame_size

        return self.audio_to_logmel_spectrogram(audio, sr)


    def feature_extraction(self, mode="raw"):

        audio, sr = self.load_audio()

        if mode == "mfcc":
            return self.audio_to_mfcc_frames(audio, sr)

        elif mode == "raw":
            return self.audio_to_raw_frames(audio)

        elif mode == "yamnet":
            return self.build_embedding_yamnet()

        elif mode == 'logmel':
            feature = self.build_logmel_feature()
            return np.expand_dims(feature, axis=-1)
        else:
            raise ValueError("mode must be 'mfcc' or 'raw'")
