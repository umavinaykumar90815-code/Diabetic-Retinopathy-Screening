import { useEffect, useMemo, useState } from 'react';
import {
  Activity, AlertTriangle, AudioLines, BarChart3, Check, Clipboard,
  Download, Eye, FileJson2, FileText, HeartPulse, ImagePlus, LoaderCircle,
  Mic, RefreshCw, ShieldCheck, SlidersHorizontal, WifiOff,
} from 'lucide-react';

const API_BASE_URL = import.meta.env.VITE_API_BASE_URL || 'http://localhost:8000';
const MASK_LABELS = {
  microaneurysms: 'Microaneurysms',
  hard_exudates: 'Hard exudates',
  hemorrhages: 'Hemorrhages',
  optic_disc: 'Optic disc',
};

async function responseError(response) {
  const body = await response.json().catch(() => ({}));
  const detail = body.detail;
  const message = typeof detail === 'string' ? detail : detail?.message;
  const error = new Error(message || `Request failed (${response.status})`);
  error.detail = detail;
  return error;
}

function downloadBlob(blob, filename) {
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = url;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  link.remove();
  URL.revokeObjectURL(url);
}

export default function App() {
  const [activeTab, setActiveTab] = useState('screening');
  const [file, setFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState('');
  const [patientId, setPatientId] = useState('PHC-DEMO-001');
  const [abhaId, setAbhaId] = useState('');
  const [language, setLanguage] = useState('hi-IN');
  const [busy, setBusy] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState('');
  const [dragging, setDragging] = useState(false);
  const [heatmapOpacity, setHeatmapOpacity] = useState(0.48);
  const [heatmapVisible, setHeatmapVisible] = useState(true);
  const [enabledMasks, setEnabledMasks] = useState({});
  const [showFhir, setShowFhir] = useState(false);
  const [copied, setCopied] = useState(false);
  const [speaking, setSpeaking] = useState(false);
  const [health, setHealth] = useState(null);
  const [simulation, setSimulation] = useState(null);
  const [simulationError, setSimulationError] = useState('');
  const [simulationBusy, setSimulationBusy] = useState(false);
  const [reportBusy, setReportBusy] = useState(false);

  useEffect(() => {
    let active = true;
    fetch(`${API_BASE_URL}/health`)
      .then((response) => response.ok ? response.json() : Promise.reject(new Error('API unavailable')))
      .then((data) => { if (active) setHealth(data); })
      .catch(() => { if (active) setHealth(null); });
    return () => { active = false; };
  }, []);

  useEffect(() => {
    if (!file) {
      setPreviewUrl('');
      return undefined;
    }
    const url = URL.createObjectURL(file);
    setPreviewUrl(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);

  const fhirText = useMemo(
    () => result?.fhir_bundle ? JSON.stringify(result.fhir_bundle, null, 2) : '',
    [result],
  );
  const masks = result?.images?.lesion_masks || {};

  function chooseFile(nextFile) {
    if (!nextFile) return;
    if (!nextFile.type.startsWith('image/')) {
      setError('Select a retinal image file (PNG, JPEG or WebP).');
      return;
    }
    setFile(nextFile);
    setResult(null);
    setError('');
    setShowFhir(false);
    setEnabledMasks({});
  }

  async function screenImage(event) {
    event.preventDefault();
    if (!file) return;
    setBusy(true);
    setError('');
    setResult(null);
    const formData = new FormData();
    formData.append('file', file);
    formData.append('patient_id', patientId || 'PHC-UNSPECIFIED');
    if (abhaId.trim()) formData.append('abha_id', abhaId.trim());
    try {
      const response = await fetch(`${API_BASE_URL}/api/v1/screen`, {
        method: 'POST',
        body: formData,
      });
      if (!response.ok) throw await responseError(response);
      const data = await response.json();
      setResult(data);
    } catch (requestError) {
      setError(requestError.message || 'Could not reach the screening service.');
      if (requestError.detail?.quality_metrics) {
        setResult({
          success: false,
          status: 'MODEL_UNAVAILABLE',
          message: requestError.message,
          metrics: requestError.detail.quality_metrics,
        });
      }
    } finally {
      setBusy(false);
    }
  }

  async function loadSimulation() {
    setSimulationBusy(true);
    setSimulationError('');
    try {
      const response = await fetch(`${API_BASE_URL}/api/v1/simulation-metrics`);
      if (!response.ok) throw await responseError(response);
      setSimulation(await response.json());
    } catch (requestError) {
      setSimulationError(requestError.message);
    } finally {
      setSimulationBusy(false);
    }
  }

  async function exportSimulation() {
    try {
      const response = await fetch(`${API_BASE_URL}/api/v1/simulation-script`);
      if (!response.ok) throw await responseError(response);
      downloadBlob(await response.blob(), 'phc_capacity_twin.m');
    } catch (requestError) {
      setSimulationError(requestError.message);
    }
  }

  async function downloadReport() {
    if (!result?.success) return;
    setReportBusy(true);
    setError('');
    try {
      const response = await fetch(`${API_BASE_URL}/api/v1/download-report`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          patient_id: result.patient_id,
          abha_id: result.abha_id || null,
          screening_date: result.screening_date,
          icdr_grade: result.icdr_grade,
          details: result.details,
          confidence: result.confidence,
          biomarker_attribution: result.biomarker_attribution,
          quality_metrics: result.quality_metrics,
        }),
      });
      if (!response.ok) throw await responseError(response);
      downloadBlob(await response.blob(), `Referral_${result.patient_id || 'PHC'}.pdf`);
    } catch (requestError) {
      setError(requestError.message);
    } finally {
      setReportBusy(false);
    }
  }

  async function copyFhir() {
    try {
      await navigator.clipboard.writeText(fhirText);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1600);
    } catch {
      setError('Clipboard access is unavailable in this browser context.');
    }
  }

  function speakGuidance(text) {
    if (!text) return;
    if (!('speechSynthesis' in window)) {
      setError('Text-to-speech is not supported by this browser.');
      return;
    }
    window.speechSynthesis.cancel();
    const utterance = new SpeechSynthesisUtterance(text);
    utterance.lang = language;
    utterance.onstart = () => setSpeaking(true);
    utterance.onend = () => setSpeaking(false);
    utterance.onerror = () => setSpeaking(false);
    window.speechSynthesis.speak(utterance);
  }

  function speakResult() {
    if (!result) return;
    const languageCode = language.slice(0, 2);
    const verdicts = {
      en: `Screening model output: ${result.details?.grade_name || 'image capture was rejected'}. ${result.details?.urgency || result.message || ''}. This is not a diagnosis. Please arrange clinician review.`,
      hi: `जांच मॉडल का परिणाम: ${result.details?.grade_name || result.message || 'तस्वीर स्वीकार नहीं हुई'}। यह निदान नहीं है। कृपया चिकित्सक से जांच कराएं।`,
      te: `స్క్రీనింగ్ నమూనా ఫలితం: ${result.details?.grade_name || result.message || 'చిత్రం అంగీకరించబడలేదు'}. ఇది నిర్ధారణ కాదు. దయచేసి వైద్యుని సమీక్ష పొందండి.`,
    };
    speakGuidance(verdicts[languageCode] || verdicts.en);
  }

  function toggleMask(name) {
    if (!masks[name]) return;
    setEnabledMasks((current) => ({ ...current, [name]: !current[name] }));
  }

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100">
      <header className="border-b border-slate-800 bg-slate-900/80">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-4 px-5 py-4">
          <div className="flex items-center gap-3">
            <div className="rounded-xl bg-emerald-500/10 p-2 text-emerald-400"><Eye size={23} /></div>
            <div>
              <h1 className="text-base font-bold sm:text-lg">DR Screening Support</h1>
              <p className="text-xs text-slate-400">Explainable AI · Rural PHC workflow prototype</p>
            </div>
          </div>
          <nav className="flex gap-2 rounded-xl border border-slate-800 bg-slate-950 p-1">
            <button onClick={() => setActiveTab('screening')} className={`rounded-lg px-3 py-2 text-xs ${activeTab === 'screening' ? 'bg-emerald-600 text-white' : 'text-slate-400 hover:text-white'}`}>
              <span className="flex items-center gap-2"><HeartPulse size={14} /> Screening</span>
            </button>
            <button onClick={() => { setActiveTab('simulation'); if (!simulation) loadSimulation(); }} className={`rounded-lg px-3 py-2 text-xs ${activeTab === 'simulation' ? 'bg-emerald-600 text-white' : 'text-slate-400 hover:text-white'}`}>
              <span className="flex items-center gap-2"><BarChart3 size={14} /> PHC workflow twin</span>
            </button>
          </nav>
          <div className="flex items-center gap-2 text-xs">
            <label className="flex items-center gap-2 text-slate-400">
              <span className="sr-only">Audio language</span>
              <select value={language} onChange={(event) => setLanguage(event.target.value)} className="rounded-lg border border-slate-700 bg-slate-950 px-2 py-1.5 text-xs text-slate-300">
                <option value="hi-IN">हिंदी</option>
                <option value="te-IN">తెలుగు</option>
                <option value="en-IN">English</option>
              </select>
            </label>
            <span className={`h-2 w-2 rounded-full ${health ? 'bg-emerald-400' : 'bg-rose-400'}`} />
            <span className="text-slate-400">{health ? (health.classifier.available ? 'API + model online' : 'API online · model weights missing') : 'API offline'}</span>
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-7xl px-5 py-7">
        <div className="mb-6 flex items-start gap-3 rounded-xl border border-amber-700/40 bg-amber-950/25 p-4 text-xs leading-5 text-amber-100">
          <AlertTriangle className="mt-0.5 shrink-0 text-amber-400" size={18} />
          <p><strong>Research/demo software only.</strong> It is not a medical device, has no clinical validation, and must not be used to diagnose or make treatment decisions. A qualified ophthalmologist must review images and all outputs. The repository does not include trained model weights.</p>
        </div>

        {activeTab === 'screening' ? (
          <div className="grid gap-6 lg:grid-cols-[minmax(320px,0.82fr)_minmax(0,1.18fr)]">
            <section className="space-y-5">
              <form onSubmit={screenImage} className="rounded-2xl border border-slate-800 bg-slate-900/70 p-5">
                <h2 className="mb-4 flex items-center gap-2 text-sm font-semibold text-slate-200"><ImagePlus className="text-emerald-400" size={17} /> Fundus image capture</h2>
                <label
                  onDragOver={(event) => { event.preventDefault(); setDragging(true); }}
                  onDragLeave={() => setDragging(false)}
                  onDrop={(event) => { event.preventDefault(); setDragging(false); chooseFile(event.dataTransfer.files?.[0]); }}
                  className={`flex min-h-64 cursor-pointer flex-col items-center justify-center overflow-hidden rounded-xl border-2 border-dashed p-4 text-center ${dragging ? 'border-emerald-400 bg-emerald-950/30' : 'border-slate-700 bg-slate-950/60 hover:border-slate-500'}`}
                >
                  <input className="sr-only" type="file" accept="image/png,image/jpeg,image/webp" onChange={(event) => chooseFile(event.target.files?.[0])} />
                  {previewUrl ? (
                    <img src={previewUrl} alt="Selected retinal image preview" className="max-h-60 rounded-lg object-contain" />
                  ) : (
                    <>
                      <ImagePlus className="mb-3 text-slate-500" size={31} />
                      <span className="text-sm font-medium">Drop an image here or browse</span>
                      <span className="mt-1 text-xs text-slate-500">PNG, JPEG or WebP · maximum 12 MiB</span>
                    </>
                  )}
                </label>
                <div className="mt-4 grid gap-3 sm:grid-cols-2">
                  <label className="text-xs text-slate-400">Local patient reference
                    <input value={patientId} onChange={(event) => setPatientId(event.target.value)} maxLength={80} className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100 outline-none focus:border-emerald-500" />
                  </label>
                  <label className="text-xs text-slate-400">ABHA ID (optional)
                    <input value={abhaId} onChange={(event) => setAbhaId(event.target.value)} maxLength={80} autoComplete="off" className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100 outline-none focus:border-emerald-500" />
                  </label>
                </div>
                <button disabled={!file || busy} className="mt-4 flex w-full items-center justify-center gap-2 rounded-xl bg-emerald-600 px-4 py-3 text-sm font-semibold text-white hover:bg-emerald-500 disabled:cursor-not-allowed disabled:bg-slate-800 disabled:text-slate-500">
                  {busy ? <><LoaderCircle className="animate-spin" size={17} /> Checking capture quality…</> : <><ShieldCheck size={17} /> Check quality and screen</>}
                </button>
                {error && <div role="alert" className="mt-3 flex items-start gap-2 rounded-lg border border-rose-800/60 bg-rose-950/35 p-3 text-xs text-rose-200"><AlertTriangle size={15} className="mt-0.5 shrink-0" />{error}</div>}
              </form>

              {result && !result.success && (
                <div className="rounded-2xl border border-amber-700/50 bg-amber-950/25 p-5">
                  <h3 className="flex items-center gap-2 text-sm font-semibold text-amber-300"><AlertTriangle size={17} />{result.status === 'REJECT' ? 'Capture rejected — please recapture' : 'Model not configured'}</h3>
                  <p className="mt-2 text-xs text-slate-300">{result.message}</p>
                  {result.feedback && <div className="mt-3 space-y-3 rounded-lg bg-slate-950/70 p-3 text-xs">
                    <p><strong className="text-slate-200">English:</strong> {result.feedback.en}</p>
                    <p><strong className="text-slate-200">हिंदी:</strong> {result.feedback.hi}</p>
                    <p><strong className="text-slate-200">తెలుగు:</strong> {result.feedback.te}</p>
                    <button onClick={() => speakGuidance(result.feedback[language.slice(0, 2)] || result.feedback.en)} className="flex items-center gap-2 rounded-lg border border-slate-700 px-3 py-2 text-slate-200 hover:bg-slate-800"><AudioLines size={14} />{speaking ? 'Speaking…' : 'Speak guidance'}</button>
                  </div>}
                  {result.metrics && <div className="mt-3 grid grid-cols-3 gap-2 text-center text-[11px]">
                    <Metric title="Laplacian variance" value={result.metrics.sharpness} />
                    <Metric title="Illumination" value={result.metrics.mean_intensity} />
                    <Metric title="RMS contrast" value={result.metrics.contrast} />
                  </div>}
                  {result.status === 'MODEL_UNAVAILABLE' && <p className="mt-3 text-xs text-amber-200">Capture passed the optical gate, but this repository has no trained classifier weights. No grade, biomarker, heatmap or clinical report was fabricated. Install a locally trained and validated checkpoint to enable inference.</p>}
                  <button onClick={speakResult} className="mt-3 flex items-center gap-2 rounded-lg border border-slate-700 px-3 py-2 text-xs text-slate-200 hover:bg-slate-800"><Mic size={14} /> Speak status</button>
                </div>
              )}
            </section>

            <section className="space-y-5">
              {result?.success ? (
                <>
                  <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-5">
                    <div className="flex flex-wrap items-start justify-between gap-4 border-b border-slate-800 pb-4">
                      <div>
                        <div className="text-[11px] uppercase tracking-wider text-slate-500">Model screening output · {result.patient_id}</div>
                        <h2 className="mt-1 text-xl font-bold text-emerald-300">{result.details.grade_name}</h2>
                        <p className="mt-1 text-xs text-slate-400">{result.details.urgency} · class score {(result.confidence * 100).toFixed(1)}%</p>
                      </div>
                      <div className="flex flex-wrap gap-2">
                        <button onClick={downloadReport} disabled={reportBusy} className="flex items-center gap-2 rounded-lg bg-emerald-600 px-3 py-2 text-xs font-medium hover:bg-emerald-500 disabled:opacity-50"><FileText size={14} />{reportBusy ? 'Preparing…' : 'Referral PDF'}</button>
                        <button onClick={() => setShowFhir((value) => !value)} className="flex items-center gap-2 rounded-lg border border-slate-700 px-3 py-2 text-xs hover:bg-slate-800"><FileJson2 size={14} />FHIR R4 JSON</button>
                        <button onClick={speakResult} aria-label="Speak screening output" className="rounded-lg border border-slate-700 p-2 hover:bg-slate-800"><Mic size={15} /></button>
                      </div>
                    </div>
                    <div className="mt-4 grid gap-3 sm:grid-cols-2">
                      <div className="rounded-lg bg-slate-950/70 p-3"><p className="text-[11px] text-slate-500">Suggested next step (clinician confirmation required)</p><p className="mt-1 text-xs text-slate-200">{result.details.action}</p></div>
                      <div className={`rounded-lg p-3 ${result.uncertainty_flag ? 'bg-amber-950/35 text-amber-200' : 'bg-slate-950/70 text-slate-300'}`}><p className="text-[11px] opacity-70">Predictive uncertainty</p><p className="mt-1 text-xs">{result.uncertainty_flag ? 'Review recommended; model score is uncertain.' : `Entropy: ${result.predictive_entropy?.toFixed(3) ?? 'not available'}`}</p></div>
                    </div>
                  </div>

                  {showFhir && <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-5">
                    <div className="mb-3 flex items-center justify-between gap-3">
                      <div><h3 className="text-sm font-semibold">FHIR R4 Bundle · DiagnosticReport</h3><p className="mt-1 text-[11px] text-amber-300">Draft bundle for integration testing; not ABDM-profile validated.</p></div>
                      <div className="flex gap-2">
                        <button onClick={copyFhir} className="flex items-center gap-1 rounded-lg border border-slate-700 px-2.5 py-2 text-xs hover:bg-slate-800">{copied ? <Check size={14} /> : <Clipboard size={14} />}{copied ? 'Copied' : 'Copy'}</button>
                        <button onClick={() => downloadBlob(new Blob([fhirText], { type: 'application/fhir+json' }), 'diagnostic-report-bundle.json')} className="flex items-center gap-1 rounded-lg border border-slate-700 px-2.5 py-2 text-xs hover:bg-slate-800"><Download size={14} />JSON</button>
                      </div>
                    </div>
                    <pre className="max-h-80 overflow-auto rounded-lg bg-slate-950 p-3 text-[11px] leading-5 text-emerald-100">{fhirText}</pre>
                  </div>}

                  <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-5">
                    <div className="flex flex-wrap items-start justify-between gap-3">
                      <div><h3 className="flex items-center gap-2 text-sm font-semibold"><Activity size={16} className="text-emerald-400" />Attribution overlays</h3><p className="mt-1 text-[11px] text-slate-500">Heatmap and masks are model outputs, not ground-truth lesion labels.</p></div>
                      <label className="flex items-center gap-2 text-xs text-slate-400"><SlidersHorizontal size={14} />Opacity {Math.round(heatmapOpacity * 100)}%
                        <input aria-label="Grad-CAM opacity" type="range" min="0" max="1" step="0.05" value={heatmapOpacity} onChange={(event) => setHeatmapOpacity(Number(event.target.value))} className="w-24 accent-emerald-500" />
                      </label>
                    </div>
                    <div className="my-4 flex flex-wrap gap-2">
                      <button onClick={() => setHeatmapVisible((visible) => !visible)} className={`rounded-full border px-3 py-1.5 text-xs ${heatmapVisible ? 'border-fuchsia-500/50 bg-fuchsia-950/40 text-fuchsia-200' : 'border-slate-700 text-slate-400'}`}>Grad-CAM++ {heatmapVisible ? 'on' : 'off'}</button>
                      {Object.entries(MASK_LABELS).map(([name, label]) => (
                        <button key={name} disabled={!masks[name]} onClick={() => toggleMask(name)} title={masks[name] ? `Toggle ${label} model mask` : 'Requires a trained lesion segmentation checkpoint'} className={`rounded-full border px-3 py-1.5 text-xs disabled:cursor-not-allowed disabled:border-slate-800 disabled:text-slate-600 ${enabledMasks[name] ? 'border-cyan-500/60 bg-cyan-950/40 text-cyan-100' : 'border-slate-700 text-slate-400'}`}>{label}{masks[name] ? '' : ' · weights needed'}</button>
                      ))}
                    </div>
                    <div className="relative mx-auto aspect-square max-h-[440px] overflow-hidden rounded-xl border border-slate-800 bg-black">
                      <img src={result.images.enhanced_fundus} alt="CLAHE-enhanced circular retinal image" className="absolute inset-0 h-full w-full object-contain" />
                      {heatmapVisible && <img src={result.images.gradcam_heatmap} alt="Grad-CAM++ attribution map" style={{ opacity: heatmapOpacity }} className="absolute inset-0 h-full w-full object-contain mix-blend-screen" />}
                      {Object.entries(MASK_LABELS).map(([name, label]) => masks[name] && enabledMasks[name] && (
                        <img key={name} src={masks[name]} alt={`${label} segmentation model overlay`} className="absolute inset-0 h-full w-full object-contain" />
                      ))}
                    </div>
                    {!result.explainability?.lesion_masks_available && <p className="mt-3 text-xs text-slate-500">{result.explainability?.segmentation_note}</p>}
                  </div>

                  <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-5">
                    <h3 className="mb-3 flex items-center gap-2 text-sm font-semibold"><ShieldCheck size={16} className="text-emerald-400" />Concept-head model outputs</h3>
                    <div className="grid gap-2 sm:grid-cols-2">
                      {result.biomarker_attribution.map((concept) => <div key={concept.biomarker} className="flex items-center justify-between rounded-lg border border-slate-800 bg-slate-950/60 p-3">
                        <div><p className="text-xs font-medium">{concept.biomarker}</p><p className="mt-1 text-[10px] text-slate-500">Quadrant: {concept.quadrant}</p></div>
                        <span className={`font-mono text-xs ${concept.detected ? 'text-emerald-300' : 'text-slate-500'}`}>{(concept.confidence * 100).toFixed(1)}%</span>
                      </div>)}
                    </div>
                  </div>
                </>
              ) : (
                <div className="flex min-h-[480px] flex-col items-center justify-center rounded-2xl border border-dashed border-slate-800 bg-slate-900/30 p-10 text-center">
                  <Eye className="mb-3 text-slate-700" size={38} />
                  <h2 className="text-sm font-semibold text-slate-400">No screening output</h2>
                  <p className="mt-2 max-w-md text-xs leading-5 text-slate-600">Run the capture quality check to see bilingual recapture guidance. A screening grade is only generated when a trained classifier checkpoint is configured.</p>
                </div>
              )}
            </section>
          </div>
        ) : (
          <section className="space-y-5">
            <div className="flex flex-wrap items-end justify-between gap-4">
              <div><h2 className="flex items-center gap-2 text-lg font-bold"><BarChart3 className="text-emerald-400" size={20} />PHC queue simulation twin</h2><p className="mt-1 text-xs text-slate-400">Deterministic seeded discrete-event model: cloud upload versus local edge inference and a first-come, first-served clinician queue.</p></div>
              <div className="flex gap-2">
                <button onClick={loadSimulation} disabled={simulationBusy} className="flex items-center gap-2 rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-xs hover:bg-slate-800 disabled:opacity-50"><RefreshCw className={simulationBusy ? 'animate-spin' : ''} size={14} />Run again</button>
                <button onClick={exportSimulation} className="flex items-center gap-2 rounded-lg bg-emerald-600 px-3 py-2 text-xs hover:bg-emerald-500"><Download size={14} />MATLAB .m script</button>
              </div>
            </div>
            {simulationError && <p role="alert" className="rounded-lg border border-rose-800/50 bg-rose-950/30 p-3 text-xs text-rose-200">{simulationError}</p>}
            {simulation ? <>
              <div className="grid gap-4 lg:grid-cols-2">
                <SimulationCard title="Cloud telemedicine · 256 kbps" icon={<WifiOff size={17} />} tone="rose" data={simulation.cloud_telemedicine_baseline} />
                <SimulationCard title="Local edge XAI" icon={<Activity size={17} />} tone="emerald" data={simulation.edge_xai_pipeline} />
              </div>
              <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-4">
                <h3 className="text-xs font-semibold text-slate-300">Simulation parameters and assumptions</h3>
                <p className="mt-2 text-xs text-slate-400">Patients: {simulation.simulation_cohort_size} · review-duration budget: {simulation.target_review_budget_sec}s · upload size: {simulation.parameters.fundus_image_size_kb} KB · arrival interval mean: {simulation.parameters.arrival_interval_mean_min} min</p>
                <ul className="mt-2 list-inside list-disc space-y-1 text-[11px] text-slate-500">{simulation.assumptions.map((assumption) => <li key={assumption}>{assumption}</li>)}</ul>
              </div>
            </> : <div className="rounded-xl border border-dashed border-slate-800 p-12 text-center text-xs text-slate-500">{simulationBusy ? 'Running deterministic simulation…' : 'Load the simulation to see queue metrics.'}</div>}
          </section>
        )}
      </main>
      <footer className="border-t border-slate-900 px-5 py-5 text-center text-[11px] text-slate-600">Prototype only · No patient data is retained by this application · Clinical and FHIR/ABDM validation required</footer>
    </div>
  );
}

function Metric({ title, value }) {
  const displayValue = typeof value === 'number' ? value.toFixed(2) : value ?? '—';
  return <div className="rounded-lg border border-slate-800 bg-slate-950/70 p-2"><p className="text-[10px] text-slate-500">{title}</p><p className="mt-1 font-mono text-slate-200">{displayValue}</p></div>;
}

function SimulationCard({ title, icon, tone, data }) {
  const accent = tone === 'rose' ? 'text-rose-300' : 'text-emerald-300';
  return (
    <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-5">
      <h3 className={`mb-4 flex items-center gap-2 text-sm font-semibold ${accent}`}>{icon}{title}</h3>
      <div className="grid gap-3 sm:grid-cols-2">
        <Metric title="Mean network upload" value={`${data.avg_network_upload_sec}s`} />
        <Metric title="Clinician queue wait" value={`${data.avg_clinician_queue_wait_sec}s`} />
        <Metric title="Mean review duration" value={`${data.avg_doctor_review_sec}s`} />
        <Metric title="Total turnaround" value={`${data.avg_total_patient_turnaround_sec}s`} />
        <Metric title="Review duration ≤ 30s" value={`${data.budget_compliance_rate}`} />
        <Metric title="Budget breaches" value={data.review_budget_breaches} />
      </div>
      {data.efficiency_gain_factor && <p className="mt-3 text-xs text-emerald-300">Turnaround gain: {data.efficiency_gain_factor}</p>}
    </div>
  );
}
