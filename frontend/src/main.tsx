import { useEffect, useRef, useState } from 'react';
import { createRoot } from 'react-dom/client';
import { Activity, Aperture, ArrowDownToLine, Brain, Crosshair, Layers, RotateCcw, ScanLine, Shield, ShieldAlert, Upload } from 'lucide-react';
import { motion } from 'framer-motion';
import { ConfigStudio, DomainStrip, GenerationStudio, RobustnessLab } from './workspaces';
import './tailwind.css';
import './style.css';

const labels: Record<string, string> = {glioma:'Glioma', meningioma:'Meningioma', pituitary:'Pituitary', notumor:'No tumor'};
type Sample = {label:string; name:string};
type Fixture = {id:string; kind:string; label:string; attack:string|null; epsilon:number; name:string};
type Check = {name:string; stage:string; status:string; detail:string; value:number|null; threshold:number|null};
type ComponentInfo = {available:boolean; checkpoint:string; reason?:string; architecture?:string; sha256?:string; epoch?:number};
type Gate = {decision:string; title:string; screen_decision:string; message:string|null; checks:Check[];
  signals:Record<string, number>; consensus_l1:number|null; limitation:string; threshold_provenance:string;
  thresholds:Record<string, number|boolean>;
  components:Record<string, ComponentInfo>; timings_ms:Record<string, number>; image_sha256:string};
type Report = {schema:string; image:{identifier:string; sha256:string; width:number; height:number};
  models:Record<string, ComponentInfo>; classification:{predicted_class:string; probabilities:Record<string,number>}};
type Result = {preview:string; overlay:string|null; segmentation:string|null; attention:number[]|null; display_name:string;
  vit_scores:Record<string,number>|null; gate:Gate; dice:number|null; iou:number|null; text:string; report:Report};
type Run = {key:string; url:string; file?:File; imageUrl?:string; label?:string};
type Mode = 'review'|'robustness'|'generation'|'configs';
const phases = ['Dataset Prep','CNN Classifier','U-Net Seg','Grad-CAM','ViT Classifier','Generative Models','Domain Adaptation','Research Report'];
const percent = (n:number) => (100*n).toFixed(2)+'%';
const PASSED = 'SCREENING_PASSED', INVALID = 'INVALID_INPUT';

function download(content:string, filename:string, type:string) {
  const url = URL.createObjectURL(new Blob([content], {type}));
  const link = document.createElement('a');
  link.href = url;
  link.download = filename;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

async function failure(response:Response): Promise<{message:string; gate:Gate|null}> {
  const detail = (await response.json().catch(() => null))?.detail;
  if (typeof detail === 'string') return {message:detail, gate:null};
  return {message: detail?.message ?? 'The local API could not complete the request.', gate: detail?.gate ?? null};
}

function CheckList({checks}:{checks:Check[]}) {
  return <ul className="gate-checks">{checks.map(c=><li key={c.stage+c.name} data-status={c.status}>
    <span>{c.name.replace(/_/g,' ')}</span><code>{c.status}</code><small>{c.detail}</small></li>)}</ul>;
}

function App() {
  const [samples, setSamples] = useState<Sample[]>([]);
  const [fixtures, setFixtures] = useState<Fixture[]>([]);
  const [result, setResult] = useState<Result|null>(null);
  const [gate, setGate] = useState<Gate|null>(null);
  const [current, setCurrent] = useState<Run|null>(null);
  const [mode, setMode] = useState<Mode>('review');
  const [status, setStatus] = useState('Connecting to inference API');
  const [error, setError] = useState('');
  const [busy, setBusy] = useState(false);
  const [opacity, setOpacity] = useState(55);
  const [maskOpacity, setMaskOpacity] = useState(75);
  const [showAttention, setShowAttention] = useState(false);
  const [device, setDevice] = useState('');
  const [components, setComponents] = useState<Record<string, ComponentInfo>>({});
  const [input, setInput] = useState<Blob|null>(null);
  const [contrast, setContrast] = useState(100);
  const [zoom, setZoom] = useState(100);
  const [dragging, setDragging] = useState(false);
  const active = useRef(0);
  const fileInput = useRef<HTMLInputElement>(null);

  function clearOutputs() {
    // Every new request clears the previous prediction, overlays, gate banner and downloads.
    setResult(null); setGate(null); setInput(null); setError(''); setShowAttention(false);
  }

  async function run(next:Run) {
    const id = ++active.current;
    clearOutputs(); setCurrent(next); setBusy(true);
    try {
      const response = await fetch(next.url, {method:'POST', body:next.file});
      if (!response.ok) {
        const {message, gate} = await failure(response);
        if (id === active.current) { setGate(gate); setError(message); setStatus(gate ? gate.title : 'Request failed'); }
        return;
      }
      const body:Result = await response.json();
      if (id !== active.current) return;
      setResult(body); setGate(body.gate); setStatus('Study analyzed');
      if (next.file) setInput(next.file);
      else if (next.imageUrl) fetch(next.imageUrl).then(r=>r.ok ? r.blob() : null)
        .then(bytes=>{if (id===active.current) setInput(bytes);}).catch(()=>{});
    } catch(e) {
      if (id === active.current) setError(e instanceof Error ? e.message : 'Analysis failed.');
    } finally {
      if (id === active.current) setBusy(false);
    }
  }

  function openSample(s:Sample) {
    const path = encodeURIComponent(s.label)+'/'+encodeURIComponent(s.name);
    void run({key:'sample:'+path, url:'/api/sample/'+path, imageUrl:'/api/samples/'+path, label:s.label});
  }

  function openFixture(f:Fixture) {
    void run({key:'fixture:'+f.id, url:'/api/benchmark/'+f.id, imageUrl:'/api/benchmark/'+f.id, label:f.label});
  }

  useEffect(() => {
    fetch('/api/status').then(r=>r.json()).then(info=>{
      setDevice(info.cuda ? 'CUDA available' : 'CPU inference');
      setComponents(info.components ?? {});
      if (!info.cnn) setStatus('Screening unavailable');
    }).catch(()=>{});
    fetch('/api/benchmark-samples').then(r=>r.ok ? r.json() : []).then(setFixtures).catch(()=>{});
    fetch('/api/samples').then(r => {
      if (!r.ok) throw Error();
      return r.json();
    }).then((items:Sample[]) => {
      setSamples(items); setStatus(previous=>previous==='Screening unavailable' ? previous : 'API online');
      if (items[0] && active.current === 0) openSample(items[0]);
    }).catch(() => setStatus('API unavailable'));
  }, []);

  function openFile(file?:File) {
    if (!file) return;
    setMode('review');
    if (file.size > 10*1024*1024) {
      ++active.current; clearOutputs(); setCurrent(null); setBusy(false);
      setError('Choose an image up to 10 MiB.');
      return;
    }
    void run({key:'upload:'+file.name+file.size+file.lastModified, url:'/api/predict?name='+encodeURIComponent(file.name), file});
  }

  const report = result?.report;
  const decision = gate?.decision;
  const blocked = !!gate && decision !== PASSED;
  const info = result?.gate.components ?? gate?.components ?? components;
  const vitAvailable = !!info.vit?.available, unetAvailable = !!info.unet?.available;
  const stageState = (index:number) => {
    if (busy) return index < 2 ? 'running' : 'waiting';
    if (!gate) return error && index === 0 ? 'blocked' : 'waiting';
    if (decision === INVALID) return index === 0 ? 'blocked' : 'withheld';
    if (blocked) return index === 0 ? 'complete' : index === 1 ? 'blocked' : 'withheld';
    return 'complete';
  };
  const stages = [
    {title:'Input validation', detail: busy ? 'Checking image' : decision === INVALID ? 'Invalid input' : gate ? 'Checks passed' : error ? 'Request failed' : 'JPEG or PNG'},
    {title:'Robustness screen', detail: busy ? 'Screening before results' : !gate || decision === INVALID ? 'Logit drift · margin · noise' + (vitAvailable ? ' · ViT' : '') : gate.title},
    {title:'Classification', detail: blocked ? 'Withheld' : report ? labels[report.classification.predicted_class] : 'Four-class CNN'},
    {title:'Grad-CAM', detail: blocked ? 'Withheld' : result ? result.overlay ? 'Attribution available' : 'No positive attribution' : 'Predicted-class attribution'},
    {title:'Research export', detail: blocked ? 'Withheld' : report ? 'Text and JSON ready' : 'After analysis'},
  ];
  const phaseState = (index:number) => {
    if (index === 2 && !unetAvailable) return 'unavailable';
    if (index === 4 && !vitAvailable) return 'unavailable';
    if (busy && [0,1,3].includes(index)) return 'running';
    return ({0:result,1:result,2:result?.segmentation,3:result?.overlay,4:result?.vit_scores,7:result?.report} as Record<number,unknown>)[index] ? 'complete' : 'waiting';
  };
  const problems = gate?.checks.filter(c => c.status === 'failed' || (decision === 'SCREENING_UNAVAILABLE' && c.status === 'unavailable')) ?? [];
  return <>
    <header className="masthead">
      <div className="brand"><div className="brand-icon"><Brain size={24}/></div><div><strong>NeuroLens</strong><span>AI Workstation</span></div></div>
      <nav aria-label="Workspace">
        <button aria-pressed={mode==='review'} onClick={()=>setMode('review')}><ScanLine size={16}/> Clinical XAI</button>
        <button aria-pressed={mode==='robustness'} onClick={()=>setMode('robustness')}><Shield size={16}/> Robustness &amp; domain</button>
        <button aria-pressed={mode==='generation'} onClick={()=>setMode('generation')}>Generative studio</button>
        <button aria-pressed={mode==='configs'} onClick={()=>setMode('configs')}>CLI &amp; YAML</button>
      </nav>
      <div className="header-actions flex flex-wrap"><div className="status"><i className={status==='API unavailable'?'offline':''}/>{status}<small>{device}</small></div>
        <button className="action" disabled={busy || !current} onClick={()=>{if (current) void run(current);}}><RotateCcw size={14}/> Re-run neural sweep</button>
      </div>
    </header>
    <ol className="pipeline telemetry" aria-label="Research pipeline phases">{phases.map((phase, index)=>
      <motion.li key={phase} initial={{opacity:.6}} animate={{opacity:1}} transition={{delay:index*.035}} data-state={phaseState(index)}
        title={phaseState(index)==='unavailable' ? (index===2 ? info.unet?.reason : info.vit?.reason) : undefined}>
        <span className="step-number">{index}</span><strong>{phase}</strong>
      </motion.li>)}</ol>
    {mode==='review' && <ol className="pipeline" aria-label="Current scan processing workflow" aria-live="polite">
      {stages.map((stage, index) => <li key={stage.title} data-state={stageState(index)}>
        <span className="step-number">{index+1}</span><span><strong>{stage.title}</strong><small>{stage.detail}</small></span>
      </li>)}
    </ol>}
    {mode==='review' ? <main className="workspace">
      <aside className="stack">
        <section className="panel">
          <h2><Upload size={16}/> Image input</h2>
          <label className={'drop'+(dragging?' dragging':'')} onDragOver={e=>{e.preventDefault();setDragging(true);}} onDragLeave={()=>setDragging(false)} onDrop={e=>{e.preventDefault();setDragging(false);openFile(e.dataTransfer.files[0]);}}>
            <input ref={fileInput} type="file" accept="image/jpeg,image/png" onChange={e=>{openFile(e.target.files?.[0]); e.target.value='';}} />
            <Upload size={22}/><strong>Upload MRI slice</strong><span>Drop a JPEG or PNG · up to 10 MiB</span>
          </label>
          {samples.length>0 && <><h3>Held-out samples</h3><div className="sample-grid">
            {Object.keys(labels).map(label=>{
              const sample=samples.find(s=>s.label===label);
              return sample && <button key={label} aria-pressed={current?.key==='sample:'+encodeURIComponent(sample.label)+'/'+encodeURIComponent(sample.name)} onClick={()=>openSample(sample)}><strong>{labels[label]}</strong><span>{sample.name}</span></button>;
            })}
          </div></>}
          {fixtures.length>0 && <><h3>Labeled adversarial fixtures</h3><div className="sample-grid">
            {fixtures.filter(f=>f.kind==='adversarial').map(f=><button key={f.id} aria-pressed={current?.key==='fixture:'+f.id} onClick={()=>openFixture(f)}>
              <strong>{f.attack} ε {f.epsilon}/255</strong><span>{labels[f.label]} · {f.name}</span></button>)}
          </div></>}
        </section>
        <section className="panel">
          <div className="section-head"><h2><Layers size={16}/> Display controls</h2><button className="icon-button" aria-label="Reset display controls" title="Reset display controls" onClick={()=>{setOpacity(55);setMaskOpacity(75);setShowAttention(false);setContrast(100);setZoom(100);}}><RotateCcw size={16}/></button></div>
          <label className="range">Grad-CAM overlay <output>{result?.overlay ? opacity+'%' : 'n/a'}</output><input disabled={!result?.overlay} type="range" min="0" max="100" value={opacity} onChange={e=>setOpacity(+e.target.value)}/></label>
          <label className="range">U-Net contour <output>{unetAvailable ? maskOpacity+'%' : 'Unavailable'}</output><input disabled={!result?.segmentation} type="range" min="0" max="100" value={maskOpacity} onChange={e=>setMaskOpacity(+e.target.value)}/></label>
          <label className="switch" title={vitAvailable ? undefined : info.vit?.reason}><input type="checkbox" checked={showAttention} disabled={!result?.attention} onChange={e=>setShowAttention(e.target.checked)}/> ViT patch attention{!vitAvailable && <small className="unavailable-tag">Unavailable</small>}</label>
          <label className="range">Contrast <output>{contrast}%</output><input type="range" min="60" max="180" value={contrast} onChange={e=>setContrast(+e.target.value)}/></label>
          <label className="range">Zoom <output>{(zoom/100).toFixed(2)}×</output><input type="range" min="100" max="230" value={zoom} onChange={e=>setZoom(+e.target.value)}/></label>
        </section>
      </aside>
      <section className="panel viewer">
        <div className="section-head"><h2><Crosshair size={17}/> MRI viewport</h2><span className="mono dim">{report ? report.image.width+' × '+report.image.height+' px' : 'Single slice'}</span></div>
        <div className="canvas" aria-busy={busy}>
          <span className="corner top-left"/><span className="corner top-right"/><span className="corner bottom-left"/><span className="corner bottom-right"/>
          {result ? <div className="scan" style={{transform:'scale('+zoom/100+')'}}><img src={result.preview} alt="Selected MRI slice" style={{filter:'contrast('+contrast+'%)'}}/>{result.overlay && <img aria-hidden="true" className="overlay" src={result.overlay} alt="" style={{opacity:opacity/100}}/>}{result.segmentation && <img aria-hidden="true" className="overlay" src={result.segmentation} alt="" style={{opacity:maskOpacity/100}}/>}
            {showAttention && result.attention && <div className="patch-grid" aria-label="ViT patch attention">{result.attention.map((weight,index)=><i key={index} style={{backgroundColor:'rgb(0 229 255 / '+weight*.55+')'}}/>)}</div>}
          </div>
          : blocked && gate ? <div className="gate-banner" role="alert" data-outcome={decision}>
            <ShieldAlert size={30}/><strong>{gate.title}</strong>
            <p>{gate.message ?? 'The screen did not pass.'}</p>
            {problems.length>0 && <CheckList checks={problems}/>}
            {decision==='ADVERSARIAL_SUSPECTED' && <p className="muted">{gate.limitation}</p>}
            <p className="muted">No classification, Grad-CAM, segmentation or report was generated.</p>
            <button className="action" onClick={()=>fileInput.current?.click()}><Upload size={14}/> Choose another image</button>
          </div>
          : <div className="empty" role="status"><Aperture size={36}/>{busy?'Screening slice…': error || 'Upload a slice or select a sample'}
            {error && !busy && <button className="action" onClick={()=>fileInput.current?.click()}><Upload size={14}/> Choose another image</button>}</div>}
        </div>
        <footer className="viewer-footer"><span>{result?.display_name ?? (blocked ? 'Blocked image' : 'Awaiting image')}</span>{result?.overlay && <span><i/>Grad-CAM attribution</span>}</footer>
        {result?.overlay && <p className="muted cam-note">Warmer areas contributed more to the predicted-class score. This is model attribution, not a verified tumor location.</p>}
        <DomainStrip/>
      </section>
      <aside className="stack">
        <section className="panel">
          <h2><Activity size={17}/> CNN classification</h2>
          {report && result ? <>
            <p className="stability"><Shield size={14}/> Stage 1 robustness screen passed · {Object.entries(result.gate.signals).map(([k,v])=>k.replace(/_/g,' ')+' '+v.toFixed(2)).join(' · ')}</p>
            <details className="gate-details"><summary>Checks performed ({result.gate.checks.length})</summary><CheckList checks={result.gate.checks}/>
              <p className="muted">Thresholds: {result.gate.threshold_provenance}</p></details>
            <div className="prediction"><small>Highest-scoring class</small><strong>{labels[report.classification.predicted_class]}</strong><span>{percent(report.classification.probabilities[report.classification.predicted_class])} model score</span></div>
            {current?.label && <p className="sample-label">Dataset label <strong>{labels[current.label]}</strong></p>}
            {Object.entries(report.classification.probabilities).sort((a,b)=>b[1]-a[1]).map(([label,score])=><div key={label} className="score"><span>{labels[label]}</span><output>{percent(score)}</output><progress value={score} max="1" aria-label={labels[label]+' model score'}/></div>)}
            <div className="diagnostics"><strong>ViT-Base/16</strong>
              {result.vit_scores ? Object.entries(result.vit_scores).map(([label,score])=><div className="score" key={label}><span>{labels[label]}</span><output>{percent(score)}</output><progress value={score} max="1" aria-label={labels[label]+' ViT score'}/></div>) : <p className="muted">Unavailable · {info.vit?.reason}</p>}
              <strong>U-Net metrics</strong><p className="muted">{unetAvailable ? '' : 'U-Net unavailable · '+info.unet?.reason+'. '}Dice and IoU unavailable: no matched reference mask.</p>
            </div>
          </> : blocked && gate ? <p className="muted withheld"><ShieldAlert size={14}/> Withheld · {gate.title}</p>
            : <p className="muted">Scores appear after the image passes screening.</p>}
        </section>
        <section className="panel">
          <h2><ArrowDownToLine size={17}/> Research summary</h2>
          {result ? <><div className="report"><span>{result.report.models.cnn.checkpoint}</span><code>{result.report.image.identifier} · SHA-256 {result.report.image.sha256.slice(0,16)}…</code></div>
          <details><summary>View report</summary><pre>{result.text}</pre></details>
          <div className="exports"><button onClick={()=>download(result.text,'neurolens-'+result.report.image.identifier+'.txt','text/plain')}>Text report</button><button onClick={()=>download(JSON.stringify(result.report,null,2),'neurolens-'+result.report.image.identifier+'.json','application/json')}>JSON</button></div></>
          : <p className="muted">{blocked ? 'Exports withheld for a blocked scan.' : 'Analyze an image to export its summary.'}</p>}
        </section>
      </aside>
    </main> : mode==='robustness' ? <RobustnessLab input={input}/> : mode==='generation' ? <GenerationStudio/> : <ConfigStudio/>}
    <footer className="global-footer"><span>EfficientNet-B0</span><span>Research classification only</span></footer>
  </>;
}

createRoot(document.getElementById('root')!).render(<App/>);
