export default function ResultPanel({ result }) {
  if (!result) {
    return (
      <div className="bg-gray-900 rounded-xl border border-gray-800 p-6 flex items-center justify-center h-64">
        <p className="text-gray-600 text-sm">Results will appear here after inference</p>
      </div>
    );
  }

  const { model, lanes, annotated_image } = result;

  return (
    <div className="bg-gray-900 rounded-xl border border-gray-800 p-6 flex flex-col gap-4">
      <div className="flex justify-between items-center">
        <h2 className="text-base font-semibold text-white">Detection Result</h2>
        <span className="text-xs bg-indigo-900/50 border border-indigo-700 text-indigo-300 px-2 py-1 rounded-full">
          {model}
        </span>
      </div>

      {annotated_image && (
        <img
          src={`data:image/png;base64,${annotated_image}`}
          alt="annotated"
          className="w-full rounded-lg"
        />
      )}

      <div className="grid grid-cols-2 gap-3">
        <div className="bg-gray-800 rounded-lg p-3">
          <p className="text-xs text-gray-400 mb-1">Lanes Detected</p>
          <p className="text-2xl font-bold text-white">{lanes?.length ?? 0}</p>
        </div>
        <div className="bg-gray-800 rounded-lg p-3">
          <p className="text-xs text-gray-400 mb-1">Model</p>
          <p className="text-sm font-medium text-indigo-300 mt-1">
            {model === "erfnet" ? "Segmentation" : "Polynomial"}
          </p>
        </div>
      </div>
    </div>
  );
}
