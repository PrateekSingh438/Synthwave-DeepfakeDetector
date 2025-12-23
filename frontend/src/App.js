import React, { useState } from "react";
import { predictImage } from "./api";
import "./App.css";

function App() {
  const [file, setFile] = useState(null);
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);

  const handleSubmit = async () => {
    if (!file) {
      setError("Please select an image file.");
      return;
    }

    setError("");
    setResult(null);
    setLoading(true);
    try {
      const res = await predictImage(file);
      setResult(res);
    } catch (err) {
      const message =
        err?.response?.data?.error ||
        err?.message ||
        "Prediction failed. Please try again.";
      setError(message);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="container">
      <h1>Deepfake Image Detector</h1>

      <input
        type="file"
        accept="image/*"
        onChange={(e) => {
          setFile(e.target.files[0]);
          setError("");
          setResult(null);
        }}
      />

      <button onClick={handleSubmit} disabled={loading}>
        {loading ? "Analyzing..." : "Predict"}
      </button>

      {error && <p className="error">{error}</p>}
      {result && (
        <div className="result">
          <h2>Prediction: {result.prediction}</h2>
          <p>Confidence: {result.confidence}%</p>
        </div>
      )}
    </div>
  );
}

export default App;
