import React, { useState } from "react";
import { Container, Button, Spinner } from "react-bootstrap";
import AudioUploader from "./components/AudioUploader";
import TranscriptionResult from "./components/TranscriptionResult";
import axios from "axios";

function App() {
  const [mixtureAudio, setMixtureAudio] = useState(null);
  const [targetAudio, setTargetAudio] = useState(null);
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);

  const handleSubmit = async () => {
    if (!mixtureAudio || !targetAudio) {
      alert("Please upload both audio files!");
      return;
    }

    setLoading(true);

    const formData = new FormData();
    formData.append("mixture_audio", mixtureAudio);
    formData.append("target_sample", targetAudio);

    try {
      const res = await axios.post("http://127.0.0.1:8000/process", formData, {
        headers: { "Content-Type": "multipart/form-data" },
      });
      setResult(res.data);
    } catch (err) {
      console.error(err);
      alert("Error processing audio!");
    } finally {
      setLoading(false);
    }
  };

  return (
    <Container className="text-center mt-5">
      <h2>🎧 Unified Neural Pipeline – Awe Hackathon</h2>
      <p>Target Speaker Identification & Multispeaker ASR</p>

      <AudioUploader
        label="Upload Multi-speaker Audio"
        setFile={setMixtureAudio}
      />
      <AudioUploader label="Upload Target Speaker Sample" setFile={setTargetAudio} />

      <Button variant="primary" onClick={handleSubmit} disabled={loading}>
        {loading ? <Spinner animation="border" size="sm" /> : "Start Processing"}
      </Button>

      {result && <TranscriptionResult result={result} />}
    </Container>
  );
}

export default App;
