export default function Stepper({ steps, current, onNavigate }) {
  return (
    <nav className="stepper">
      {steps.map((s, i) => (
        <div key={s}
          className={`step ${i === current ? 'active' : ''} ${i < current ? 'done' : ''}`}
          onClick={() => onNavigate(i)}>
          <div className="step-num">{i < current ? '✓' : i + 1}</div>
          <div className="step-label">{s}</div>
        </div>
      ))}
    </nav>
  );
}