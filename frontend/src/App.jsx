import { useState } from 'react'
import EvaluationDashboard from './components/EvaluationDashboard'
import { Activity, AlertCircle, ArrowUpRight, FileImage, HeartPulse, LoaderCircle, ShieldCheck, UploadCloud } from 'lucide-react'

const API_BASE = import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:8000'

export default function App() {
  const [file, setFile] = useState(null)
  const [preview, setPreview] = useState('')
  const [result, setResult] = useState(null)
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)

  function chooseFile(next) {
    setError(''); setResult(null)
    if (!next) return
    if (!['image/png', 'image/jpeg'].includes(next.type)) { setError('Please choose a PNG or JPEG image.'); return }
    if (next.size > 10 * 1024 * 1024) { setError('The file must be 10 MB or smaller.'); return }
    setFile(next); setPreview(URL.createObjectURL(next))
  }

  async function analyse() {
    if (!file) return
    setBusy(true); setError(''); setResult(null)
    try {
      const body = new FormData(); body.append('file', file)
      const response = await fetch(`${API_BASE}/api/v1/analyses`, { method: 'POST', body })
      const payload = await response.json()
      if (!response.ok) throw new Error(payload?.detail?.message || payload?.detail || 'Analysis request failed.')
      setResult(payload)
    } catch (e) { setError(String(e.message || e)) }
    finally { setBusy(false) }
  }

  return <main className="shell">
    <header className="topbar"><a className="brand" href="#top"><span className="brand-icon"><HeartPulse size={21}/></span><span>MediScan<span className="brand-ai">AI</span></span></a><div className="top-status"><span className="status-dot"/> Research prototype</div></header>
    <section className="hero" id="top"><div className="eyebrow"><Activity size={15}/> AI-ASSISTED IMAGING RESEARCH</div><h1>Understand the image.<br/><span>Explore the evidence.</span></h1><p className="hero-copy">A research interface for exploring chest X-ray model outputs and explainability. It does not provide a medical diagnosis.</p></section>
    <section className="workspace">
      <div className="section-heading"><div><div className="eyebrow muted">01 / IMAGE INPUT</div><h2>Upload a chest X-ray</h2></div><span className="file-limit">PNG or JPG · up to 10 MB</span></div>
      <label className="dropzone" htmlFor="xray-file">
        {preview ? <img className="preview" src={preview} alt="Selected X-ray preview"/> : <><span className="upload-icon"><UploadCloud size={25}/></span><strong>Choose an image to get started</strong><span className="muted">Select a file from your device</span></>}
        <input id="xray-file" type="file" accept="image/png,image/jpeg" onChange={e => chooseFile(e.target.files?.[0])}/>
      </label>
      {file && <div className="selected-file"><FileImage size={17}/><span>{file.name}</span><span className="file-size">{(file.size / 1024 / 1024).toFixed(2)} MB</span></div>}
      <button className="primary-button" disabled={!file || busy} onClick={analyse}>{busy ? <><LoaderCircle className="spin" size={17}/> Sending request…</> : <>Submit for model analysis <ArrowUpRight size={17}/></>}</button>
      {error && <div className="message error"><AlertCircle size={18}/><span>{error}</span></div>}
      {result && <div className="result-panel"><div className="result-title"><ShieldCheck size={19}/><strong>Model response received</strong></div><p>Analysis ID: <code>{result.analysis_id}</code></p><div className="findings">{result.findings.map(item => <div className="finding" key={item.label}><span>{item.label}</span><strong>{Number(item.score).toFixed(3)}</strong></div>)}</div><p className="muted small">These are uncalibrated sigmoid scores, not clinical probabilities. A score is not confirmation that a condition is present.</p>{result.gradcam_available && result.gradcam_overlay_base64 && <div className="gradcam-box"><strong>Grad-CAM attribution · {result.gradcam_label}</strong><img src={`data:image/png;base64,${result.gradcam_overlay_base64}`} alt={`Grad-CAM attribution overlay for ${result.gradcam_label}`}/><p className="muted small">This visualization highlights regions that influenced the selected model output. It is not proof of disease.</p></div>}{result.agent_explanation && <div className="agent-box"><strong>Literature-assisted explanation</strong><p>{result.agent_explanation}</p></div>}{result.evidence?.length > 0 && <div className="evidence-list"><strong>Retrieved sources</strong>{result.evidence.map((source, index) => <a key={source.url || index} href={source.url} target="_blank" rel="noreferrer">{source.title || source.url} ↗</a>)}</div>}{result.agent_warnings?.map((warning, index) => <p className="muted small" key={index}>Note: {warning}</p>)}<p className="muted small">Grad-CAM is shown when the trained model can generate an attribution map. Persistent history requires a configured database.</p></div>}
    </section>
    <EvaluationDashboard />
    <section className="trust-grid"><div><ShieldCheck size={19}/><strong>Privacy-aware</strong><span>Image data is sent to your configured API only.</span></div><div><Activity size={19}/><strong>Model-led</strong><span>AI agents cannot change model scores.</span></div><div><FileImage size={19}/><strong>Explainability</strong><span>Class-specific Grad-CAM attribution is generated from a trained checkpoint.</span></div></section>
    <footer><p><strong>Important:</strong> MediScan AI is an educational research prototype, not a medical device. Do not use it for diagnosis, treatment, or triage. If you have a health concern, consult a qualified healthcare professional.</p><span>MEDISCAN AI · RESEARCH BUILD 0.1</span></footer>
  </main>
}
