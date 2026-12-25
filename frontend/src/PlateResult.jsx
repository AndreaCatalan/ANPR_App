const percent = value => (value * 100).toFixed(1) + '%'

export default function PlateResult({ result }) {
  const chars = result.character_details ?? []
  return (
    <div className="reading">
      <h3>{result.plate_text}</h3>
      {result.plate_image && <img className="crop" src={result.plate_image} alt="Detected plate" />}
      <dl>
        <dt>Detection confidence</dt><dd>{percent(result.confidence)}</dd>
        <dt>{result.ocr_method === 'TROCR' ? 'Valid characters' : 'OCR confidence'}</dt>
        <dd>{percent(result.ocr_confidence)}</dd>
        <dt>Characters</dt><dd>{result.num_characters}</dd>
        <dt>Readable</dt><dd>{result.is_readable ? 'Yes' : 'No'}</dd>
      </dl>
      {chars.length > 0 && (
        <div className="characters">
          {chars.map((char, i) => (
            <div key={i}>
              <img src={char.image} alt="" />
              <strong>{char.character}</strong>
              <small>{percent(char.confidence)}</small>
            </div>
          ))}
        </div>
      )}
    </div>
  )
}
