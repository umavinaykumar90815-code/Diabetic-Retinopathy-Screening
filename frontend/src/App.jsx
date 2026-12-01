import React, { useState } from 'react';
import { 
  Upload, AlertTriangle, Eye, RefreshCw, 
  ShieldCheck, Activity, Stethoscope, Sliders,
  BarChart3, Download, WifiOff, Cpu
} from 'lucide-react';

const API_BASE_URL = "http://localhost:8000/api/v1";

export default function App() {
  const [activeTab, setActiveTab] = useState('screening');
  const [selectedFile, setSelectedFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState(null);
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);
  const [overlayOpacity, setOverlayOpacity] = useState(0.5);

  const [simLoading, setSimLoading] = useState(false);
  const [simData, setSimData] = useState(null);

  const handleFileChange = (e) => {
    const file = e.target.files[0];
    if (file) {
      setSelectedFile(file);
      setPreviewUrl(URL.createObjectURL(file));
      setResult(null);
      setError(null);
    }
  };

  const handleScreening = async () => {
    if (!selectedFile) return;
    setLoading(true);
    setError(null);

    const formData = new FormData();
    formData.append("file", selectedFile);
    formData.append("patient_id", "PHC-" + Math.floor(1000 + Math.random() * 9000));

    try {
      const response = await fetch(`${API_BASE_URL}/screen`, {
        method: "POST",
        body: formData,
      });

      if (!response.ok) throw new Error(`HTTP error ${response.status}`);
      const data = await response.json();
      setResult(data);
    } catch (err) {
      setError(err.message || "Could not reach FastAPI backend at port 8000.");
    } finally {
      setLoading(false);
    }
  };

  const fetchSimulationMetrics = async () => {
    setSimLoading(true);
    try {
      const response = await fetch(`${API_BASE_URL}/simulation-metrics`);
      if (!response.ok) throw new Error("Failed to load simulation data");
      const data = await response.json();
      setSimData(data);
    } catch (err) {
      console.error(err);
    } finally {
      setSimLoading(false);
    }
  };

  const triggerDownloadPdf = async () => {
    if (!result) return;
    try {
      const response = await fetch(`${API_BASE_URL}/download-report`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(result)
      });
      if (!response.ok) throw new Error("Failed to generate ABDM PDF");
      const blob = await response.blob();
      const url = window.URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `ABDM_Referral_${result.patient_id || 'Summary'}.pdf`;
      document.body.appendChild(a);
      a.click();
      a.remove();
    } catch (err) {
      alert("Error generating clinical PDF: " + err.message);
    }
  };

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100 flex flex-col font-sans">
      <header className="border-b border-slate-800 bg-slate-900/60 backdrop-blur px-6 py-4 flex items-center justify-between">
        <div className="flex items-center gap-3">
          <div className="p-2 bg-emerald-500/10 rounded-lg text-emerald-400">
            <Eye className="w-6 h-6" />
          </div>
          <div>
            <h1 className="text-lg font-bold text-slate-100 leading-tight">
              Explainable AI Diabetic Retinopathy Screening
            </h1>
            <p className="text-xs text-slate-400">Rural Primary Health Centre (PHC) Decision Support</p>
          </div>
        </div>

        <div className="flex items-center gap-2 bg-slate-950 p-1 rounded-xl border border-slate-800 text-xs">
          <button
            onClick={() => setActiveTab('screening')}
            className={`px-3 py-1.5 rounded-lg font-medium transition ${
              activeTab === 'screening' 
                ? "bg-emerald-600 text-white shadow" 
                : "text-slate-400 hover:text-slate-200"
            }`}
          >
            Clinical Screening
          </button>
          <button
            onClick={() => {
              setActiveTab('simulation');
              if (!simData) fetchSimulationMetrics();
            }}
            className={`px-3 py-1.5 rounded-lg font-medium flex items-center gap-1.5 transition ${
              activeTab === 'simulation' 
                ? "bg-emerald-600 text-white shadow" 
                : "text-slate-400 hover:text-slate-200"
            }`}
          >
            <BarChart3 className="w-3.5 h-3.5" />
            PHC Workflow Twin (MathWorks)
          </button>
        </div>

        <div className="hidden sm:flex items-center gap-2">
          <span className="flex h-2 w-2 rounded-full bg-emerald-500 animate-pulse"></span>
          <span className="text-xs text-slate-400 font-mono">BACKEND ONLINE</span>
        </div>
      </header>

      <main className="flex-1 max-w-7xl w-full mx-auto p-6">
        {activeTab === 'screening' && (
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
            <div className="lg:col-span-5 flex flex-col gap-5">
              <div className="bg-slate-900/80 border border-slate-800 rounded-xl p-5 shadow-sm">
                <h2 className="text-sm font-semibold text-slate-300 uppercase tracking-wider mb-4 flex items-center gap-2">
                  <Upload className="w-4 h-4 text-emerald-400" />
                  Retinal Fundus Image Input
                </h2>

                <label className="border-2 border-dashed border-slate-700 hover:border-emerald-500/50 rounded-xl p-6 flex flex-col items-center justify-center cursor-pointer transition bg-slate-950/40 hover:bg-slate-900/40 relative overflow-hidden group">
                  <input 
                    type="file" 
                    accept="image/*" 
                    onChange={handleFileChange} 
                    className="hidden" 
                  />
                  {previewUrl ? (
                    <div className="relative w-full aspect-square max-h-64 flex items-center justify-center">
                      <img 
                        src={previewUrl} 
                        alt="Fundus preview" 
                        className="max-h-full max-w-full rounded-lg object-contain"
                      />
                      <div className="absolute inset-0 bg-black/40 opacity-0 group-hover:opacity-100 flex items-center justify-center transition rounded-lg text-xs font-medium text-white">
                        Click to choose a different photo
                      </div>
                    </div>
                  ) : (
                    <div className="text-center py-8">
                      <Upload className="w-10 h-10 text-slate-500 mx-auto mb-2" />
                      <p className="text-sm font-medium text-slate-300">Click or drop fundus image</p>
                      <p className="text-xs text-slate-500 mt-1">PNG, JPG, or JPEG file</p>
                    </div>
                  )}
                </label>

                <button
                  onClick={handleScreening}
                  disabled={!selectedFile || loading}
                  className={`w-full mt-4 py-3 px-4 rounded-xl font-semibold flex items-center justify-center gap-2 transition shadow-lg ${
                    !selectedFile || loading 
                      ? "bg-slate-800 text-slate-500 cursor-not-allowed" 
                      : "bg-emerald-600 hover:bg-emerald-500 text-white shadow-emerald-950"
                  }`}
                >
                  {loading ? (
                    <>
                      <RefreshCw className="w-4 h-4 animate-spin" />
                      Evaluating Quality & Running Inference...
                    </>
                  ) : (
                    <>
                      <Stethoscope className="w-4 h-4" />
                      Screen Patient Retina
                    </>
                  )}
                </button>

                {error && (
                  <div className="mt-4 p-3 bg-red-950/50 border border-red-800 text-red-300 rounded-lg text-xs flex items-center gap-2">
                    <AlertTriangle className="w-4 h-4 shrink-0" />
                    {error}
                  </div>
                )}
              </div>

              {result && !result.success && (
                <div className="bg-amber-950/40 border border-amber-600/40 rounded-xl p-5 text-amber-200">
                  <div className="flex items-center gap-2 font-semibold text-sm mb-2 text-amber-400">
                    <AlertTriangle className="w-5 h-5 text-amber-400" />
                    Capture Rejected by Pre-Flight Safety Gate
                  </div>
                  <p className="text-xs text-slate-300 mb-3">{result.message}</p>
                  
                  <div className="bg-slate-950/60 p-3 rounded-lg border border-amber-900/40 space-y-2 text-xs">
                    <div className="font-medium text-amber-300">Guidance for Health Worker:</div>
                    <p className="text-slate-300"><strong>English:</strong> {result.feedback?.en}</p>
                    <p className="text-slate-400"><strong>हिंदी:</strong> {result.feedback?.hi}</p>
                  </div>

                  {result.metrics && (
                    <div className="mt-3 grid grid-cols-3 gap-2 text-center text-xs">
                      <div className="bg-slate-900 p-2 rounded border border-slate-800">
                        <div className="text-slate-500 text-[10px]">Sharpness</div>
                        <div className="font-mono font-semibold text-slate-200">{result.metrics.sharpness}</div>
                      </div>
                      <div className="bg-slate-900 p-2 rounded border border-slate-800">
                        <div className="text-slate-500 text-[10px]">Illumination</div>
                        <div className="font-mono font-semibold text-slate-200">{result.metrics.mean_intensity}</div>
                      </div>
                      <div className="bg-slate-900 p-2 rounded border border-slate-800">
                        <div className="text-slate-500 text-[10px]">Contrast</div>
                        <div className="font-mono font-semibold text-slate-200">{result.metrics.contrast}</div>
                      </div>
                    </div>
                  )}
                </div>
              )}
            </div>

            <div className="lg:col-span-7 flex flex-col gap-5">
              {result && result.success ? (
                <>
                  <div className="bg-slate-900/80 border border-slate-800 rounded-xl p-5">
                    <div className="flex items-center justify-between border-b border-slate-800 pb-4 mb-4">
                      <div>
                        <div className="flex items-center gap-2">
                          <span className="text-xs text-slate-400 font-mono">DIAGNOSTIC VERDICT</span>
                          <span className="text-[10px] bg-slate-800 text-slate-300 px-2 py-0.5 rounded font-mono">
                            {result.patient_id}
                          </span>
                          {result.uncertainty_flag && (
                            <span className="text-[10px] bg-amber-950 text-amber-300 border border-amber-700/50 px-2 py-0.5 rounded font-mono">
                              LOW CONFIDENCE FLAG
                            </span>
                          )}
                        </div>
                        <h3 className="text-xl font-bold text-emerald-400 mt-1">
                          {result.details?.grade_name}
                        </h3>
                      </div>
                      
                      <div className="flex items-center gap-4">
                        <div className="text-right">
                          <span className="text-xs text-slate-400 font-mono">CONFIDENCE</span>
                          <div className="text-xl font-bold text-slate-100 mt-1 font-mono">
                            {(result.confidence * 100).toFixed(1)}%
                          </div>
                        </div>
                        <button
                          onClick={triggerDownloadPdf}
                          className="px-3 py-2 bg-emerald-600 hover:bg-emerald-500 text-white rounded-lg text-xs font-medium flex items-center gap-1.5 transition"
                          title="Download ABDM Clinical Referral PDF"
                        >
                          <Download className="w-4 h-4" />
                          ABDM PDF
                        </button>
                      </div>
                    </div>

                    <div className="grid grid-cols-1 md:grid-cols-2 gap-3 text-xs">
                      <div className="bg-slate-950/60 p-3 rounded-lg border border-slate-800">
                        <span className="text-slate-500 block mb-1">Referral Urgency:</span>
                        <span className="font-semibold text-amber-400">{result.details?.urgency}</span>
                      </div>
                      <div className="bg-slate-950/60 p-3 rounded-lg border border-slate-800">
                        <span className="text-slate-500 block mb-1">Recommended Action:</span>
                        <span className="font-semibold text-slate-200">{result.details?.action}</span>
                      </div>
                    </div>
                  </div>

                  <div className="bg-slate-900/80 border border-slate-800 rounded-xl p-5">
                    <div className="flex items-center justify-between mb-4">
                      <h3 className="text-sm font-semibold text-slate-300 flex items-center gap-2">
                        <Activity className="w-4 h-4 text-emerald-400" />
                        Grad-CAM++ Lesion Attribution Visualizer
                      </h3>
                      <div className="flex items-center gap-2 text-xs text-slate-400">
                        <Sliders className="w-3.5 h-3.5" />
                        Heatmap Opacity: {Math.round(overlayOpacity * 100)}%
                      </div>
                    </div>

                    <input 
                      type="range" 
                      min="0" 
                      max="1" 
                      step="0.05" 
                      value={overlayOpacity}
                      onChange={(e) => setOverlayOpacity(parseFloat(e.target.value))}
                      className="w-full h-1.5 bg-slate-800 rounded-lg appearance-none cursor-pointer accent-emerald-500 mb-4"
                    />

                    <div className="relative w-full aspect-square max-h-96 mx-auto bg-black rounded-xl overflow-hidden flex items-center justify-center border border-slate-800">
                      <img 
                        src={result.images?.enhanced_fundus} 
                        alt="Enhanced fundus"
                        className="absolute inset-0 w-full h-full object-contain"
                      />
                      <img 
                        src={result.images?.gradcam_heatmap} 
                        alt="Grad-CAM heatmap"
                        style={{ opacity: overlayOpacity }}
                        className="absolute inset-0 w-full h-full object-contain mix-blend-screen transition-opacity"
                      />
                    </div>
                  </div>

                  {result.biomarker_attribution && (
                    <div className="bg-slate-900/80 border border-slate-800 rounded-xl p-5">
                      <h3 className="text-sm font-semibold text-slate-300 mb-3 flex items-center gap-2">
                        <ShieldCheck className="w-4 h-4 text-emerald-400" />
                        Detected Retinal Biomarkers (Concept Bottleneck)
                      </h3>
                      <div className="grid grid-cols-1 sm:grid-cols-2 gap-2 text-xs">
                        {result.biomarker_attribution.map((bio, idx) => (
                          <div 
                            key={idx} 
                            className={`p-3 rounded-lg border flex items-center justify-between ${
                              bio.detected 
                                ? "bg-emerald-950/30 border-emerald-800/40 text-emerald-200" 
                                : "bg-slate-950/40 border-slate-800 text-slate-500"
                            }`}
                          >
                            <div>
                              <div className="font-semibold">{bio.biomarker}</div>
                              <div className="text-[10px] text-slate-400">Quadrant: {bio.quadrant}</div>
                            </div>
                            <span className="font-mono text-xs">
                              {bio.detected ? `${(bio.confidence * 100).toFixed(0)}%` : "Absent"}
                            </span>
                          </div>
                        ))}
                      </div>
                    </div>
                  )}
                </>
              ) : (
                <div className="bg-slate-900/40 border border-dashed border-slate-800 rounded-xl p-12 flex flex-col items-center justify-center text-center h-full min-h-[350px]">
                  <Eye className="w-12 h-12 text-slate-700 mb-3" />
                  <h3 className="text-slate-400 font-semibold text-sm">No Active Patient Case</h3>
                  <p className="text-xs text-slate-600 max-w-sm mt-1">
                    Upload a retinal fundus image from the left panel to run safety analysis, grading, and lesion attribution.
                  </p>
                </div>
              )}
            </div>
          </div>
        )}

        {activeTab === 'simulation' && (
          <div className="flex flex-col gap-6">
            <div className="flex items-center justify-between border-b border-slate-800 pb-4">
              <div>
                <h2 className="text-lg font-bold text-slate-100 flex items-center gap-2">
                  <BarChart3 className="w-5 h-5 text-emerald-400" />
                  Rural PHC Capacity & Discrete-Event Simulation
                </h2>
                <p className="text-xs text-slate-400">
                  MathWorks SimEvents operational benchmark comparing Edge AI with 2G/3G Cloud Telemedicine.
                </p>
              </div>
              <button
                onClick={fetchSimulationMetrics}
                disabled={simLoading}
                className="px-4 py-2 bg-slate-800 hover:bg-slate-700 text-slate-200 rounded-lg text-xs font-medium flex items-center gap-2 transition"
              >
                <RefreshCw className={`w-3.5 h-3.5 ${simLoading ? "animate-spin" : ""}`} />
                Re-Run Simulation (100 Patients)
              </button>
            </div>

            {simData ? (
              <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
                <div className="bg-slate-900/80 border border-slate-800 rounded-xl p-6">
                  <div className="flex items-center gap-2 text-rose-400 font-semibold mb-4">
                    <WifiOff className="w-5 h-5" />
                    Architecture 1: Pure Cloud Telemedicine (Baseline)
                  </div>
                  <div className="space-y-4 text-xs">
                    <div className="bg-slate-950/60 p-3 rounded-lg border border-slate-800">
                      <div className="text-slate-500 mb-1">Mean 2G/3G Uplink Time</div>
                      <div className="text-xl font-bold font-mono text-rose-400">
                        {simData.cloud_telemedicine_baseline.avg_network_upload_sec}s
                      </div>
                    </div>
                    <div className="bg-slate-950/60 p-3 rounded-lg border border-slate-800">
                      <div className="text-slate-500 mb-1">Mean Total Patient Turnaround</div>
                      <div className="text-xl font-bold font-mono text-slate-200">
                        {simData.cloud_telemedicine_baseline.avg_total_patient_turnaround_sec}s
                      </div>
                    </div>
                    <div className="bg-rose-950/30 p-3 rounded-lg border border-rose-900/40 text-rose-300">
                      <div className="font-medium">30-Second Budget Compliance:</div>
                      <div>{simData.cloud_telemedicine_baseline.budget_compliance_rate}</div>
                    </div>
                  </div>
                </div>

                <div className="bg-slate-900/80 border border-slate-800 rounded-xl p-6">
                  <div className="flex items-center gap-2 text-emerald-400 font-semibold mb-4">
                    <Cpu className="w-5 h-5" />
                    Architecture 2: Edge-Assisted XAI (Proposed System)
                  </div>
                  <div className="space-y-4 text-xs">
                    <div className="grid grid-cols-2 gap-3">
                      <div className="bg-slate-950/60 p-3 rounded-lg border border-slate-800">
                        <div className="text-slate-500 mb-1">Edge Inference Time</div>
                        <div className="text-lg font-bold font-mono text-emerald-400">
                          {simData.edge_xai_pipeline.avg_local_ai_inference_sec}s
                        </div>
                      </div>
                      <div className="bg-slate-950/60 p-3 rounded-lg border border-slate-800">
                        <div className="text-slate-500 mb-1">Doctor Review Time</div>
                        <div className="text-lg font-bold font-mono text-emerald-400">
                          {simData.edge_xai_pipeline.avg_doctor_review_sec}s
                        </div>
                      </div>
                    </div>
                    <div className="bg-slate-950/60 p-3 rounded-lg border border-slate-800">
                      <div className="text-slate-500 mb-1">Mean Total Patient Turnaround</div>
                      <div className="text-xl font-bold font-mono text-slate-100">
                        {simData.edge_xai_pipeline.avg_total_patient_turnaround_sec}s
                      </div>
                    </div>
                    <div className="bg-emerald-950/30 p-3 rounded-lg border border-emerald-900/40 text-emerald-300">
                      <div className="font-medium">30-Second Budget Compliance:</div>
                      <div className="text-lg font-bold font-mono">
                        {simData.edge_xai_pipeline.budget_compliance_rate} ({simData.edge_xai_pipeline.efficiency_gain_factor})
                      </div>
                    </div>
                  </div>
                </div>
              </div>
            ) : (
              <div className="p-12 text-center text-slate-500 text-sm">
                Click "Re-Run Simulation" to execute the 100-patient discrete-event queue model.
              </div>
            )}
          </div>
        )}
      </main>
    </div>
  );
}