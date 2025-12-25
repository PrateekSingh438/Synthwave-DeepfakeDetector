import React, { useState, useRef } from "react";
import { predictImage } from "./api";
import "./App.css";
import { useDropzone } from "react-dropzone";

function App() {
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState(null);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const fileInputRef = useRef(null);
  const onDrop = (acceptedFiles) => {
    const selected = acceptedFiles[0];
    if (!selected) return;

    setFile(selected);
    setPreview(URL.createObjectURL(selected));
    setResult(null);
    setError("");
  };

  const { getRootProps, getInputProps, isDragActive, open } = useDropzone({
    accept: { "image/*": [] },
    onDrop,
    noClick: true,
    noKeyboard: true,
  });

  const handleFileChange = (e) => {
    const selected = e.target.files[0];
    if (!selected) return;

    if (!selected.type.startsWith("image/")) {
      setError("Please upload a valid image file.");
      return;
    }

    setFile(selected);
    setPreview(URL.createObjectURL(selected));
    setResult(null);
    setError("");
  };

  const handlePredict = async () => {
    if (!file) return;

    setLoading(true);
    setResult(null);
    setError("");

    try {
      const res = await predictImage(file);
      setResult(res);
    } catch (err) {
      setError("Prediction failed. Try again.");
    }

    setLoading(false);
  };
  const handleReset = () => {
    setFile(null);
    setPreview(null);
    setResult(null);
    setError("");

    setTimeout(() => {
      open();
    }, 100);
  };

  return (
    <div className="container">
      <h1>Deepfake Image Detector</h1>

      <div
        {...getRootProps()}
        className={`dropzone ${isDragActive ? "active" : ""}`}
        style={{ display: file || loading ? "none" : "block" }}
        onClick={open}
      >
        <input {...getInputProps()} />
        <p>
          {isDragActive
            ? "Drop the image here…"
            : "Drag & drop image here or click to upload"}
        </p>
      </div>

      {preview && (
        <div className="preview">
          <img src={preview} alt="Preview" />
        </div>
      )}

      <button onClick={handlePredict} disabled={!file || loading}>
        {loading ? "Analyzing..." : "Predict"}
      </button>

      {loading && <div className="spinner"></div>}

      {result && (
        <>
          <div className={`result ${result.prediction.toLowerCase()}`}>
            <h2>{result.prediction}</h2>
            <p>Confidence: {result.confidence}%</p>
          </div>

          <h3>Model Attention (Grad-CAM)</h3>
          <img
            src={`http://localhost:5000${result.heatmap_url}`}
            alt="Grad-CAM Heatmap"
            style={{
              width: "100%",
              marginTop: "10px",
              borderRadius: "8px",
              border: "1px solid #ccc",
            }}
          />
          <div className="legend">
            <div className="legend-bar"></div>
            <div className="legend-labels">
              <span>Low importance</span>
              <span>High importance</span>
            </div>
          </div>
          <div className="explain-box">
            <h4>How to read this heatmap</h4>
            <p>
              The colored overlay shows which parts of the image the model used
              to make its decision.
            </p>
            <ul>
              <li>
                <strong>Yellow / Red bright areas</strong> = regions that
                strongly influenced the prediction
              </li>
              <li>
                <strong>Green</strong> = moderate influence
              </li>
              <li>
                <strong>Dark / purple</strong> = regions mostly ignored by the
                model
              </li>
            </ul>
          </div>
        </>
      )}

      {error && <p className="error">{error}</p>}

      {file && !loading && (
        <button className="reset" onClick={handleReset}>
          Try another image
        </button>
      )}
    </div>
  );
}

export default App;
