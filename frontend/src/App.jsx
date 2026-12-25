import { useState, useEffect } from 'react'
import PlateResult from './PlateResult'
import './App.css'

function App() {
  const [photo, setPhoto] = useState(0)
  const [plate, setPlate] = useState(0)
  const [loading, setLoading] = useState(false)
  const [result, setResult] = useState(null)
  const [error, setError] = useState(null)
  const [selection, setSelection] = useState([])
  const [method, setMethod] = useState('VGG19')

  const current = selection[photo]
  const item = result?.[photo]
  const detections = item?.detections ?? []
  const detection = detections[plate]

  useEffect(() => () => {
    selection.forEach(({ url }) => URL.revokeObjectURL(url))
  }, [selection])

  function uploadImage(e) {
    const files = Array.from(e.target.files)
    e.target.value = ''
    if (!files.length) return
    if (files.length > 10) {
      setError('Choose up to 10 photographs.')
      return
    }
    setSelection(files.map(file => ({ file, url: URL.createObjectURL(file) })))
    setPhoto(0)
    setPlate(0)
    setResult(null)
    setError(null)
  }

  const identifyImage = async () => {
    if (!selection.length) return

    setPlate(0)
    setLoading(true)
    setResult(null)
    setError(null)

    try {
      // Create FormData to send file
      const formData = new FormData()
      const batch = selection.length > 1
      selection.forEach(({ file }) => formData.append(batch ? 'files' : 'file', file))
      const path = batch ? '/detect/batch' : '/detect'
      const base = import.meta.env.VITE_API_URL || (window.location.pathname.startsWith('/web/') ? '' : 'http://127.0.0.1:8000')

      // Call backend API
      const response = await fetch(`${base}${path}?ocr_method=${method}`, {
        method: 'POST',
        body: formData,
      })

      if (!response.ok) {
        const problem = await response.json().catch(() => ({}))
        throw new Error(typeof problem.detail === 'string' ? problem.detail : 'Upload failed')
      }

      const data = await response.json()

      setResult(batch ? data.results : [{ ...data, filename: selection[0].file.name }])
    } catch (err) {
      setError(`Error: ${err.message}`)
    } finally {
      setLoading(false)
    }
  }

  return (
    <main>
      <header>
        <svg width="38" height="26" viewBox="0 0 38 26" fill="none" stroke="currentColor" strokeWidth="2" aria-hidden="true">
          <path d="M1 8V1h7m22 0h7v7m0 10v7h-7M8 25H1v-7" />
          <rect x="6" y="7" width="26" height="12" rx="2" />
          <path d="M11 11v4m4-4v4m6-4v4m5-4v4" />
        </svg>
        <h1>ANPR</h1>
        <span>Automatic number plate recognition</span>
        <a href="https://anpr-instructions.netlify.app" target="_blank" rel="noreferrer">Instructions ↗</a>
      </header>

      <div className="toolbar">
        <label className="upload">
          <input type="file" multiple accept="image/*" disabled={loading} onChange={uploadImage} />
          Choose photos
        </label>
        <span>{current ? `${selection.length} selected` : 'Up to 10 images'}</span>
        <label className="method">OCR
          <select disabled={loading} value={method} onChange={e => {
            setMethod(e.target.value)
            setResult(null)
            setError(null)
            setPlate(0)
          }}>
            <option value="VGG19">VGG19</option>
            <option value="TROCR">TrOCR</option>
          </select>
        </label>
        <button className="analyze" disabled={!current || loading} onClick={identifyImage}>
          {loading ? 'Analyzing…' : selection.length > 1 ? 'Analyze all' : 'Analyze'}
        </button>
      </div>

      <div className="workspace">
        <section className="source">
          <div className="heading">
            <h2 title={current?.file.name}>{current?.file.name || 'Photograph'}</h2>
            <Pager name="photo" index={photo} count={selection.length}
              change={i => { setPhoto(i); setPlate(0) }} />
          </div>
          <div className="preview">
            {current ? <img src={current.url} alt={current.file.name} /> :
              <div className="placeholder">
                <svg width="88" height="52" viewBox="0 0 88 52" fill="none" stroke="currentColor" strokeWidth="2" aria-hidden="true">
                  <path d="M1 12V1h12m62 0h12v11m0 28v11H75m-62 0H1V40"/>
                  <rect x="9" y="11" width="70" height="30" rx="4"/>
                  <path d="M18 19v14m8-14v14m8-14v14m12-14v14m8-14v14m8-14v14m8-14v14" strokeWidth="4"/>
                </svg>
                <p>Choose a photo to preview it here.</p>
              </div>}
          </div>
        </section>
        <section className="inspector">
          <div className="heading">
            <h2>Recognition</h2>
            <Pager name="plate" index={plate} count={detections.length} change={setPlate} />
          </div>
          <div className="output" aria-live="polite">
            {error ? <p role="alert">{error}</p>
              : loading ? <p>Reading plates with {method}… {method === 'TROCR' && 'First use downloads the model from Hugging Face.'}</p>
              : detection ? <PlateResult result={detection} />
              : item ? <p>{item.success ? 'No plates detected.' : item.error}</p>
              : <p>{current ? 'Use the analyze button to read the plate.' : 'Plate text and confidence scores will appear here.'}</p>}
          </div>
        </section>
      </div>

      <footer>
        <span>CNN–Vision Transformer Hybrid Model for Automatic Number Plate Recognition</span>
        <span>Anika Manucom, Andrea Catalan, Ashley Lavandero</span>
      </footer>
    </main>
  )
}

function Pager({ name, index, count, change }) {
  if (count < 2) return null
  return (
    <div className="pager">
      <button aria-label={`Previous ${name}`} onClick={() => change((index + count - 1) % count)}>‹</button>
      {index + 1} / {count}
      <button aria-label={`Next ${name}`} onClick={() => change((index + 1) % count)}>›</button>
    </div>
  )
}

export default App
