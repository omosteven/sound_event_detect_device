import { useEffect, useRef, useState } from "react";
import * as tf from "@tensorflow/tfjs-core";

const SAMPLE_RATE = 16000;
const N_MELS = 64;
const DURATION = 3; // seconds
const TARGET_FRAMES = 300;
// const HOP_LENGTH = 160;
// const FRAME_LENGTH = 400;

const isSilence = (audio: Float32Array, threshold = 0.01) => {
  let sum = 0;
  for (let i = 0; i < audio.length; i++) {
    sum += audio[i] * audio[i];
  }
  const rms = Math.sqrt(sum / audio.length);
  return rms < threshold;
};

const getFormattedDateTime = () => {
  const now = new Date();

  const day = now.getDate();
  const month = now.toLocaleString("en-GB", { month: "short" });
  const year = now.getFullYear();

  let hours = now.getHours();
  const minutes = now.getMinutes().toString().padStart(2, "0");

  const ampm = hours >= 12 ? "pm" : "am";
  hours = hours % 12;
  hours = hours === 0 ? 12 : hours;

  return `${day} ${month} ${year}, ${hours}:${minutes}${ampm}`;
};

const extractLogMel = (audio: Float32Array): Float32Array => {
  const FRAME_LENGTH = 400;
  const HOP_LENGTH = 160;

  const numFrames = Math.floor((audio.length - FRAME_LENGTH) / HOP_LENGTH);

  const output = new Float32Array(TARGET_FRAMES * N_MELS);

  let frameIndex = 0;

  for (let i = 0; i < numFrames && frameIndex < TARGET_FRAMES; i++) {
    const start = i * HOP_LENGTH;

    const frame = audio.slice(start, start + FRAME_LENGTH);

    // Hamming window
    for (let j = 0; j < FRAME_LENGTH; j++) {
      frame[j] *=
        0.54 - 0.46 * Math.cos((2 * Math.PI * j) / (FRAME_LENGTH - 1));
    }

    const fftTensor = tf.tidy(() => {
      const t = tf.tensor1d(frame);
      return tf.spectral.rfft(t);
    });

    const mag = tf.abs(fftTensor).dataSync();
    fftTensor.dispose();

    // Proper mel mapping approximation
    for (let m = 0; m < N_MELS; m++) {
      const melStart = Math.floor((m / N_MELS) * mag.length);
      const melEnd = Math.floor(((m + 1) / N_MELS) * mag.length);

      let energy = 0;
      for (let k = melStart; k < melEnd; k++) {
        energy += mag[k] * mag[k];
      }

      output[frameIndex * N_MELS + m] = Math.log(energy + 1e-6);
    }

    frameIndex++;
  }

  return output;
};

const scrollIntoView = () => {
  document.getElementById("view")?.scrollIntoView();
};

const Home = () => {
  const [isRecording, setIsRecording] = useState(false);
  const [isReadingAudio, setIsReadingAudio] = useState(false);
  const [started, setStarted] = useState(false);

  // const [prediction, setPrediction] = useState<string>("None");
  const [labels, setLabels] = useState<string[]>([]);

  const [allPredictions, setAllPredictions] = useState<
    {
      label: string;
      time: any;
      pred: any;
    }[]
  >([]);

  const updatePredictions = (newPred: any) => {
    setAllPredictions((prevPreds) => [...prevPreds, newPred]);
  };

  const audioContextRef = useRef<AudioContext | null>(null);
  const processorRef = useRef<ScriptProcessorNode | null>(null);
  const bufferRef = useRef<Float32Array>(new Float32Array(0));
  const intervalRef = useRef<number | null>(null);
  const modelRef = useRef<any>(null);
  const isInferringRef = useRef(false);

  useEffect(() => {
    fetch("/labels.json")
      .then((res) => res.json())
      .then((data) => setLabels(data))
      .catch((err) => console.error("Failed to load labels:", err));
  }, []);

  // -----------------------------
  // Load TFLite model
  // -----------------------------
  useEffect(() => {
    const loadTFLite = async () => {
      return new Promise<void>((resolve, reject) => {
        const script = document.createElement("script");
        script.src =
          "https://cdn.jsdelivr.net/npm/@tensorflow/tfjs-tflite@0.0.1-alpha.10/dist/tf-tflite.min.js";
        script.async = true;
        script.onload = () => resolve();
        script.onerror = () =>
          reject(new Error("Failed to load tflite script"));
        document.body.appendChild(script);
      });
    };

    const loadModel = async () => {
      try {
        await loadTFLite();
        const tflite = (window as any).tflite;
        if (!tflite) throw new Error("tflite not found on window");

        tflite.setWasmPath(
          "https://cdn.jsdelivr.net/npm/@tensorflow/tfjs-tflite@0.0.1-alpha.10/wasm/",
        );
        const model = await tflite.loadTFLiteModel(
          "/micro_yamnet_float32_2stage.tflite",
        );
        modelRef.current = model;
        console.log("Model loaded:", model);
      } catch (err) {
        console.error(err);
      }
    };

    loadModel();
  }, []);

  const scheduleInference = async () => {
    await runInference();
    if (isRecording) {
      setTimeout(scheduleInference, 3000);
    }
  };

  // -----------------------------
  // Start Recording
  // -----------------------------
  const startRecording = async () => {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    const audioContext = new AudioContext({ sampleRate: SAMPLE_RATE });
    const source = audioContext.createMediaStreamSource(stream);
    const processor = audioContext.createScriptProcessor(4096, 1, 1);

    source.connect(processor);
    processor.connect(audioContext.destination);

    processor.onaudioprocess = (event) => {
      const input = event.inputBuffer.getChannelData(0);
      const combined = new Float32Array(
        bufferRef.current.length + input.length,
      );
      combined.set(bufferRef.current);
      combined.set(input, bufferRef.current.length);

      // Keep only last 3 seconds
      if (combined.length > SAMPLE_RATE * DURATION * 2) {
        bufferRef.current = combined.slice(
          combined.length - SAMPLE_RATE * DURATION * 2,
        );
      } else {
        bufferRef.current = combined;
      }
    };

    audioContextRef.current = audioContext;
    processorRef.current = processor;

    setIsRecording(true);
    setIsReadingAudio(true);
    setStarted(true);

    intervalRef.current = window.setInterval(runInference, 3000);
    // scheduleInference();
  };

  // -----------------------------
  // Stop Recording
  // -----------------------------
  const stopRecording = () => {
    processorRef.current?.disconnect();
    audioContextRef.current?.close();
    bufferRef.current = new Float32Array(0);

    if (intervalRef.current) {
      clearInterval(intervalRef.current);
    }
    console.log("recorded", bufferRef.current);
    setIsRecording(false);
    setIsReadingAudio(false);
  };

  // -----------------------------
  // Inference
  // -----------------------------
  const runInference = async () => {
    if (!modelRef.current) return;
    if (isInferringRef.current) return; // prevent overlap

    isInferringRef.current = true;

    try {
      const requiredSamples = SAMPLE_RATE * DURATION;
      if (bufferRef.current.length < requiredSamples) return;

      // IMPORTANT: use latest audio, not oldest
      const audioChunk = bufferRef.current.slice(
        bufferRef.current.length - requiredSamples,
      );

      // keep rolling buffer small
      bufferRef.current = bufferRef.current.slice(
        bufferRef.current.length - requiredSamples,
      );

      if (isSilence(audioChunk)) {
        updatePredictions({
          label: "silence",
          pred: "detected",
          time: getFormattedDateTime(),
        });
        return;
      }

      const mel = extractLogMel(audioChunk);

      const inputTensor = tf.tensor4d(mel, [1, TARGET_FRAMES, N_MELS, 1]);

      const output = modelRef.current.predict(inputTensor) as tf.Tensor;
      const data = await output.data();

      const maxIdx = data.indexOf(Math.max(...data));
      const label = labels[maxIdx] || `Class ${maxIdx}`;

      updatePredictions({
        label,
        pred: data[maxIdx].toFixed(2),
        time: getFormattedDateTime(),
      });

      tf.dispose([inputTensor, output]);
    } finally {
      isInferringRef.current = false;
    }
  };

  const toggleRecording = () => {
    if (isRecording) {
      stopRecording();
    } else {
      startRecording();
    }
  };

  useEffect(() => {
    scrollIntoView();
  }, [allPredictions]);

  console.log({ allPredictions, isRecording });

  return (
    <div className="home">
      <section>
        <h1>Hi, Welcome!</h1>
        <h3>Here is a simple DEMO</h3>
        <h5>To detect danger sounds</h5>
        <div className="home__output">
          {allPredictions.map(({ label, time, pred }, id) => (
            <p key={id} className="home__output__preds">
              {`${label}: ${pred}`}, <span>{time}</span>
            </p>
          ))}
          <p className="home__output__ended">
            {!started
              ? "Click to start recording"
              : isReadingAudio
                ? "Recording...."
                : ""}
          </p>
          <br />
          <p className="home__output__ended">
            {!isRecording && started ? "Recording ended!" : ""}
          </p>
          <p id="view" className="home__output__view" />
        </div>
        <button onClick={toggleRecording}>
          {isRecording ? "Stop Recording" : "Start Recording"}
        </button>
        <p>
          Curious about this? <a>Learn More</a>
        </p>
      </section>
    </div>
  );
};

export default Home;
