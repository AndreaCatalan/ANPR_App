export default function PlateResult({ result }) {
  return (
    <div className="resultBox">
      <h3>{result.ocr_method} prediction</h3>
      <div className="resultGrid">
        <div className="resultItem">
          <strong>Plate Number:</strong> {result.plate_text}
        </div>
        <div className="resultItem">
          <strong>Detection Confidence:</strong> {(result.confidence * 100).toFixed(2)}%
        </div>
        <div className="resultItem">
          <strong>{result.ocr_method === 'TROCR' ? 'Valid characters' : 'OCR confidence'}</strong> {(result.ocr_confidence * 100).toFixed(2)}%
        </div>
        <div className="resultItem">
          <strong>Characters Detected:</strong> {result.num_characters}
        </div>
        <div className="resultItem">
          <strong>Readable:</strong> {result.is_readable ? 'Yes' : 'No'}
        </div>
      </div>

      {/* Plate Image */}
      {result.plate_image && (
        <div className="plateImageContainer">
          <h4>Check the prediction against this crop</h4>
          <img src={result.plate_image} alt="Detected Plate" className="plateImage" />
        </div>
      )}

      {/* Character Details */}
      {result.character_details && result.character_details.length > 0 && (
        <div className="characterDetails">
          <h4>Character Breakdown:</h4>
          <div className="characterGrid">
            {result.character_details.map((char, index) => (
              <div key={index} className="characterItem">
                <img src={char.image} alt={`Char ${index}`} className="charImage" />
                <div className="charInfo">
                  <span className="charText">{char.character}</span>
                  <span className="charConfidence">{(char.confidence * 100).toFixed(1)}%</span>
                </div>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  )
}
