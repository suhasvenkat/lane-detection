export default function Header() {
  return (
    <header className="border-b border-gray-800 bg-gray-900 px-6 py-4">
      <div className="max-w-6xl mx-auto flex items-center gap-3">
        <div className="w-8 h-8 rounded-lg bg-indigo-600 flex items-center justify-center text-white font-bold text-sm">
          LD
        </div>
        <div>
          <h1 className="text-lg font-semibold text-white leading-tight">
            Lane Detection Dashboard
          </h1>
          <p className="text-xs text-gray-400">
            MSc Project — ERFNet vs PolyLaneNet under Weather & Occlusion
          </p>
        </div>
      </div>
    </header>
  );
}
