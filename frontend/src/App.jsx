import { useState } from "react";
import UploadPanel from "./components/UploadPanel";
import ResultPanel from "./components/ResultPanel";
import MetricsPanel from "./components/MetricsPanel";
import Header from "./components/Header";

function App() {
  const [result, setResult] = useState(null);
  const [activeTab, setActiveTab] = useState("detect");

  return (
    <div className="min-h-screen bg-gray-950 text-gray-100">
      <Header />
      <div className="max-w-6xl mx-auto px-4 py-8">
        <nav className="flex gap-2 mb-8">
          {["detect", "metrics"].map((tab) => (
            <button
              key={tab}
              onClick={() => setActiveTab(tab)}
              className={`px-5 py-2 rounded-lg text-sm font-medium transition-colors ${
                activeTab === tab
                  ? "bg-indigo-600 text-white"
                  : "bg-gray-800 text-gray-400 hover:bg-gray-700"
              }`}
            >
              {tab === "detect" ? "Lane Detection" : "Model Metrics"}
            </button>
          ))}
        </nav>

        {activeTab === "detect" ? (
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            <UploadPanel onResult={setResult} />
            <ResultPanel result={result} />
          </div>
        ) : (
          <MetricsPanel />
        )}
      </div>
    </div>
  );
}

export default App;
