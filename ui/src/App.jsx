import { useState } from 'react';
import { USE_MOCK } from './api/config';
import Stepper from './components/Stepper';
import UploadStep from './components/UploadStep';
import RolesStep from './components/RolesStep';
import PreparationStep from './components/PreparationStep';
import DetectionStep from './components/DetectionStep';
import ResultsStep from './components/ResultsStep';

export default function App() {
  const [step, setStep] = useState(0);
  const [profile, setProfile] = useState(null);
  const [roles, setRoles] = useState({});
  const [prepared, setPrepared] = useState(null);
  const [result, setResult] = useState(null);

  const steps = ['Dataset', 'Column Roles', 'Preparation', 'Detection', 'Results'];

  return (
    <div className="app">
      <header className="header">
        <div className="brand">Anomaly<span>Insight</span></div>
        <div className="mode">
          <span className={`badge ${USE_MOCK ? 'badge-warn' : 'badge-ok'}`}>
            {USE_MOCK ? 'MOCK DATA' : 'LIVE API'}
          </span>
        </div>
      </header>

      <Stepper steps={steps} current={step} onNavigate={(i) => i <= step && setStep(i)} />

      <main className="main">
        {step === 0 && (
          <UploadStep onDone={(p) => {
            setProfile(p);
            const init = {};
            p.columns.forEach((c) => (init[c.name] = c.role || 'feature'));
            setRoles(init);
            setStep(1);
          }} />
        )}
        {step === 1 && profile && (
          <RolesStep profile={profile} roles={roles} setRoles={setRoles}
            onBack={() => setStep(0)} onNext={() => setStep(2)} />
        )}
        {step === 2 && profile && (
          <PreparationStep profile={profile} roles={roles}
            onDone={(p) => { setPrepared(p); setStep(3); }} onBack={() => setStep(1)} />
        )}
        {step === 3 && prepared && (
          <DetectionStep prepared={prepared}
            onDone={(r) => { setResult(r); setStep(4); }} onBack={() => setStep(2)} />
        )}
        {step === 4 && result && (
          <ResultsStep result={result} prepared={prepared} onRestart={() => {
            setStep(0); setProfile(null); setRoles({}); setPrepared(null); setResult(null);
          }} />
        )}
      </main>
    </div>
  );
}