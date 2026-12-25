import { useState, useEffect } from 'react'
import PlateResult from './PlateResult'
import './App.css'

function App() {
  const [imageURL, setImageURL] = useState(null)
  const [loading, setLoading] = useState(false)
  const [result, setResult] = useState(null)
  const [error, setError] = useState(null)
  const [selection, setSelection] = useState([])
  const [method, setMethod] = useState('VGG19')

  useEffect(() => {
    if (imageURL) return () => URL.revokeObjectURL(imageURL)
  }, [imageURL])

  const uploadImage = (e) => {
    const { files } = e.target
    if (files.length > 0) {
      if (files.length > 10) {
        setSelection([])
        setImageURL(null)
        setResult(null)
        setError('Choose up to 10 photographs')
        e.target.value = ''
        return
      }
      const file = files[0]
      const url = URL.createObjectURL(file)
      setImageURL(url)
      setSelection(Array.from(files))
      setResult(null)
      setError(null)
    }
  }

  const identifyImage = async () => {
    if (!selection.length) return

    setLoading(true)
    setResult(null)
    setError(null)

    try {
      // Create FormData to send file
      const formData = new FormData()
      const batch = selection.length > 1
      selection.forEach(file => formData.append(batch ? 'files' : 'file', file))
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

      setResult(batch ? data.results : [{ ...data, filename: selection[0].name }])
    } catch (err) {
      setError(`Error: ${err.message}`)
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="App">
      <h1>CNN–Vision Transformer Hybrid Model for Automatic Number Plate Recognition</h1>
      <h3>Capstone Project</h3>
      <h4>by: Anika Manucom, Andrea Catalan, Ashley Lavandero</h4>
      <a href="https://anpr-instructions.netlify.app" target='_blank'> Instructions Here! </a>

      <div className="inputHolder">
        <input
          type="file" multiple
          accept="image/*"
          className="uploadInput"
          aria-label="Plate photograph" disabled={loading} onChange={uploadImage}
        />
      </div>

      <label>
        Recognition method{' '}
        <select disabled={loading} value={method} onChange={e => {
          setMethod(e.target.value)
          setResult(null)
        }}>
          <option value="VGG19">VGG19</option>
          <option value="TROCR">TrOCR</option>
        </select>
      </label>
      <p>Choose up to 10 photographs. {selection.length > 1 && 'Previewing the first one.'}</p>
      <div className="mainWrapper">
        <div className="imageHolder">
          {imageURL ? (
            <img src={imageURL} alt="Preview" />
          ) : (
            <p className="placeholder">Upload an image to preview</p>
          )}
        </div>

        {imageURL && (
          <button
            className="button"
            onClick={identifyImage}
            disabled={loading}
          >
            {loading ? 'Processing...' : `Analyze ${selection.length} image${selection.length === 1 ? "" : "s"}`}
          </button>
        )}
      </div>

      {/* loading */}
      {loading && (
        <div className="loadingBox">
          <p>{method === "TROCR" ? "Reading plates with TrOCR. First use downloads the model from Hugging Face." : "Reading plates with VGG19…"}</p>
        </div>
      )}

      <div aria-live="polite">
        {result?.map((item, index) => (
          <section key={index}>
            <h2>{item.filename}</h2>
            {!item.success ? <p role="alert">{item.error}</p>
              : item.detections.length === 0 ? <p>No plates detected.</p>
              : item.detections.map((plate, i) => <PlateResult key={i} result={plate} />)}
          </section>
        ))}
      </div>

      {/* error */}
      {error && (
        <div role="alert" className="errorBox">
          {error}
        </div>
      )}
    </div>
  )
}

export default App
