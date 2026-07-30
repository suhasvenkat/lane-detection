import { useEffect, useState } from "react";
import axios from "axios";
import {
  RadarChart, PolarGrid, PolarAngleAxis, Radar,
  ResponsiveContainer, Legend, BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip,
} from "recharts";

const API = "http://localhost:8000/api";

const CATEGORIES = [
  "normal", "crowded", "hlight", "shadow",
  "noline", "arrow", "curve", "cross", "night",
];

const MODELS = [
  { key: "erfnet",  label: "ERFNet",  color: "#6366f1", note: "Segmentation — trained 10 epochs" },
  { key: "polylane", label: "PolyLane", color: "#22d3ee", note: "Curve-based — trained 6 epochs" },
  { key: "scnn",   label: "SCNN",    color: "#f59e0b", note: "Segmentation — paper reference (Pan et al. AAAI 2018)" },
];

export default function MetricsPanel() {
  const [data, setData] = useState(null);
  const [view, setView] = useState("bar");

  useEffect(() => {
    axios.get(`${API}/metrics`)
      .then((r) => setData(r.data))
      .catch(() => {});
  }, []);

  if (!data) {
    return (
      <div className="bg-gray-900 rounded-xl border border-gray-800 p-8 flex items-center justify-center h-64">
        <p className="text-gray-500 text-sm">Loading metrics...</p>
      </div>
    );
  }

  const pct = (v) => (v != null ? (v * 100).toFixed(1) : null);

  const barData = CATEGORIES.map((cat) => {
    const row = { category: cat };
    MODELS.forEach(({ key, label }) => {
      const v = data[key]?.[cat];
      row[label] = v != null ? +(v * 100).toFixed(1) : undefined;
    });
    return row;
  });

  const radarData = CATEGORIES.map((cat) => {
    const row = { subject: cat };
    MODELS.forEach(({ key, label }) => {
      const v = data[key]?.[cat];
      row[label] = v != null ? +(v * 100).toFixed(1) : 0;
    });
    return row;
  });

  return (
    <div className="flex flex-col gap-6">
      <div className="bg-gray-900 rounded-xl border border-gray-800 p-6">
        <div className="flex justify-between items-center mb-6">
          <div>
            <h2 className="text-base font-semibold text-white">Per-Scenario F1 Score</h2>
            <p className="text-xs text-gray-400 mt-1">Geometry-aware metric @ 50px threshold · SCNN from paper</p>
          </div>
          <div className="flex gap-2">
            {["bar", "radar"].map((v) => (
              <button
                key={v}
                onClick={() => setView(v)}
                className={`px-3 py-1 rounded text-xs font-medium transition-colors ${
                  view === v ? "bg-indigo-600 text-white" : "bg-gray-800 text-gray-400 hover:bg-gray-700"
                }`}
              >
                {v.charAt(0).toUpperCase() + v.slice(1)}
              </button>
            ))}
          </div>
        </div>

        <div className="h-72">
          <ResponsiveContainer width="100%" height="100%">
            {view === "bar" ? (
              <BarChart data={barData} margin={{ bottom: 5 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#374151" />
                <XAxis dataKey="category" tick={{ fill: "#9ca3af", fontSize: 11 }} />
                <YAxis domain={[0, 100]} tick={{ fill: "#9ca3af", fontSize: 11 }} unit="%" />
                <Tooltip
                  contentStyle={{ background: "#111827", border: "1px solid #374151", borderRadius: 8 }}
                  labelStyle={{ color: "#f9fafb" }}
                  formatter={(v) => [`${v}%`]}
                />
                <Legend wrapperStyle={{ color: "#9ca3af", fontSize: 12 }} />
                {MODELS.map(({ label, color }) => (
                  <Bar key={label} dataKey={label} fill={color} radius={[3, 3, 0, 0]} />
                ))}
              </BarChart>
            ) : (
              <RadarChart data={radarData}>
                <PolarGrid stroke="#374151" />
                <PolarAngleAxis dataKey="subject" tick={{ fill: "#9ca3af", fontSize: 11 }} />
                {MODELS.map(({ label, color }) => (
                  <Radar key={label} name={label} dataKey={label} stroke={color} fill={color} fillOpacity={0.2} />
                ))}
                <Legend wrapperStyle={{ color: "#9ca3af", fontSize: 12 }} />
              </RadarChart>
            )}
          </ResponsiveContainer>
        </div>
      </div>

      <div className="grid grid-cols-3 gap-4">
        {MODELS.map(({ key, label, color, note }) => (
          <div key={key} className="bg-gray-900 rounded-xl border border-gray-800 p-4">
            <h3 className="text-sm font-semibold text-white mb-1">{label}</h3>
            <p className="text-xs text-gray-500 mb-3">{note}</p>
            <p className="text-3xl font-bold mb-1" style={{ color }}>
              {data[key]?.overall != null ? `${(data[key].overall * 100).toFixed(1)}%` : "N/A"}
            </p>
            <p className="text-xs text-gray-500">Overall F1</p>
            <div className="mt-3 space-y-1">
              {["normal", "curve", "night"].map((cat) => (
                <div key={cat} className="flex justify-between text-xs">
                  <span className="text-gray-500">{cat}</span>
                  <span className={
                    data[key]?.[cat] == null ? "text-gray-600" :
                    data[key][cat] < 0.4 ? "text-red-400" :
                    data[key][cat] < 0.65 ? "text-amber-400" : "text-green-400"
                  }>
                    {data[key]?.[cat] != null ? `${pct(data[key][cat])}%` : "N/A"}
                  </span>
                </div>
              ))}
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}
