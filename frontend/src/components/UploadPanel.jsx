import { useState, useRef } from "react";
import axios from "axios";

const API = "http://localhost:8000/api";

export default function UploadPanel({ onResult }) {
  const [model, setModel] = useState("erfnet");
  const [preview, setPreview] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const fileRef = useRef();

  function handleFile(e) {
    const file = e.target.files?.[0];
    if (!file) return;
    setPreview(URL.createObjectURL(file));
    setError(null);
    onResult(null);
  }

  async function handleSubmit() {
    const file = fileRef.current?.files?.[0];
    if (!file) return;

    setLoading(true);
    setError(null);
    const form = new FormData();
    form.append("file", file);

    try {
      const { data } = await axios.post(`${API}/predict/${model}`, form, {
        headers: { "Content-Type": "multipart/form-data" },
      });
      onResult(data);
    } catch (err) {
      setError(err?.response?.data?.detail ?? "Request failed — is the backend running?");
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="bg-gray-900 rounded-xl border border-gray-800 p-6 flex flex-col gap-4">
      <h2 className="text-base font-semibold text-white">Upload Image</h2>

      <div className="flex gap-3">
        {["erfnet", "polylane", "scnn"].map((m) => (
          <button
            key={m}
            onClick={() => setModel(m)}
            className={`flex-1 py-2 rounded-lg text-sm font-medium border transition-colors ${
              model === m
                ? "border-indigo-500 bg-indigo-900/40 text-indigo-300"
                : "border-gray-700 text-gray-400 hover:border-gray-600"
            }`}
          >
            {m === "erfnet" ? "ERFNet (Seg)" : m === "polylane" ? "PolyLaneNet (Curve)" : "SCNN (Ref)"}
          </button>
        ))}
      </div>

      <label className="flex flex-col items-center justify-center h-40 border-2 border-dashed border-gray-700 rounded-xl cursor-pointer hover:border-indigo-500 transition-colors relative overflow-hidden">
        {preview ? (
          <img src={preview} alt="preview" className="h-full w-full object-contain" />
        ) : (
          <div className="text-center text-gray-500 text-sm">
            <p className="text-2xl mb-1">+</p>
            <p>Click or drag an image here</p>
            <p className="text-xs mt-1">.jpg / .png</p>
          </div>
        )}
        <input
          ref={fileRef}
          type="file"
          accept="image/*"
          className="absolute inset-0 opacity-0 cursor-pointer"
          onChange={handleFile}
        />
      </label>

      {error && (
        <p className="text-red-400 text-sm bg-red-950/40 border border-red-800 rounded-lg p-3">
          {error}
        </p>
      )}

      <button
        onClick={handleSubmit}
        disabled={!preview || loading}
        className="bg-indigo-600 hover:bg-indigo-500 disabled:opacity-40 disabled:cursor-not-allowed text-white py-2 rounded-lg text-sm font-medium transition-colors"
      >
        {loading ? "Running inference..." : "Detect Lanes"}
      </button>
    </div>
  );
}
