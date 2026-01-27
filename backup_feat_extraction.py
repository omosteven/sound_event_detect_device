import numpy as np
import soundfile as sf
import librosa

class Preprocess_Audio:
    def __init__(self,
                 filepath,
                 sample_rate=8000,
                 max_duration=6.0,
                 frame_size_ms=25,
                 hop_size_ms=10,
                 n_mfcc=8,
                 n_fft=512,
                 n_mels=20):
        self.filepath = filepath
        self.sample_rate = sample_rate
        self.max_duration = max_duration
        self.frame_size_ms = frame_size_ms
        self.hop_size_ms = hop_size_ms
        self.n_mfcc = n_mfcc
        self.n_fft = n_fft
        self.n_mels = n_mels

    def load_audio_frames(self):
        # Load audio
        audio, sr = sf.read(self.filepath)

        # Convert to mono if needed
        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)

        # Resample if needed (simple, lightweight)
        if sr != self.sample_rate:
            # Simple linear resampling (no heavy deps)
            duration = len(audio) / sr
            target_len = int(duration * self.sample_rate)
            audio = np.interp(
                np.linspace(0, len(audio), target_len, endpoint=False),
                np.arange(len(audio)),
                audio
            )
            sr = self.sample_rate

        # Cap to max_duration seconds
        max_samples = int(self.max_duration * sr)
        if len(audio) > max_samples:
            audio = audio[:max_samples]

        # Frame parameters
        frame_size = int(self.frame_size_ms * sr / 1000)
        hop_size = int(self.hop_size_ms * sr / 1000)

        # Number of frames
        num_frames = 1 + (len(audio) - frame_size) // hop_size
        if num_frames <= 0:
            return np.empty((0, frame_size)), sr

        # Create frames (strided, no copies)
        frames = np.lib.stride_tricks.as_strided(
            audio,
            shape=(num_frames, frame_size),
            strides=(audio.strides[0] * hop_size, audio.strides[0])
        ).copy()  # copy to make it safe

        return frames, sr

    def frames_to_mfcc(self, frames, sr):
        mfcc_list = []
        frame_len = frames.shape[1]
        print('No of frames:', len(frames))
        for frame in frames:
            mfcc = librosa.feature.mfcc(
                y = frame,
                sr = sr,
                n_mfcc = self.n_mfcc,
                n_fft = frame_len,
                hop_length = frame_len,  # one MFCC per frame
                win_length = frame_len,
                n_mels = self.n_mels,
                fmax = sr//2,
                window = 'hann',
                center=False
            )
            mfcc_list.append(mfcc[:, 0])
        return np.array(mfcc_list)

    def aggregate_mfcc(self, mfcc_frames):
        mean_feat = np.mean(mfcc_frames, axis=0)  # (8,)
        std_feat = np.std(mfcc_frames, axis=0)  # (8,)
        max_feat = np.max(mfcc_frames, axis=0)  # (8,)
        min_feat = np.min(mfcc_frames, axis=0)  # (8,)

        return np.concatenate([
            mean_feat,
            std_feat,
            max_feat,
            min_feat
        ])  # (32,)

    def feature_extraction(self):
        frames, sr = self.load_audio_frames()
        mfcc_frames = self.frames_to_mfcc(frames, sr)
        return self.aggregate_mfcc(mfcc_frames)
