import { useEffect, useState } from 'react';
import { motion } from 'framer-motion';
import { Copy, Database, FlaskConical, Play, Pause, Shield, Terminal } from 'lucide-react';

export const pct = (value: number) => (value * 100).toFixed(2) + '%';
const names: Record<string,string> = {glioma:'Glioma', meningioma:'Meningioma', pituitary:'Pituitary', notumor:'No tumor'};

export async function apiError(response: Response) {
  const message = (await response.json().catch(() => null))?.detail;
  return typeof message === 'string' ? message : message?.message ?? 'The local API could not complete the request.';
}

type Drift = {clean: Record<string,number>; changed: Record<string,number>; l1: number};
type Comparison = {clean:string; changed:string; amplified:string; cnn:Drift; vit:Drift|null};
export function RobustnessLab({input}: {input: Blob|null}) {
  const [local, setLocal] = useState<Blob|null>(null);
  const [budget, setBudget] = useState(0);
  const [split, setSplit] = useState(50);
  const [amplify, setAmplify] = useState(false);
  const [comparison, setComparison] = useState<Comparison|null>(null);
  const [status, setStatus] = useState('');
  const file = local ?? input;
  useEffect(() => {
    setComparison(null);
    if (!file) return;
    const controller = new AbortController();
    setStatus('Checking image and measuring score drift…');
    const timer = setTimeout(async () => {
      try {
        const response = await fetch('/api/robustness-preview?pixel_budget=' + budget,
          {method:'POST', body:file, signal:controller.signal});
        if (!response.ok) throw Error(await apiError(response));
        const comparison = await response.json();
        if (!controller.signal.aborted) {setComparison(comparison); setStatus('');}
      } catch (error) {
        if (!controller.signal.aborted) setStatus(error instanceof Error ? error.message : 'Preview failed.');
      }
    }, 250);
    return () => {clearTimeout(timer); controller.abort();};
  }, [file, budget]);
  return <main className="lab"><section className="panel work-panel">
    <h2><FlaskConical size={18}/> Robustness &amp; domain lab</h2>
    <p>Compare an original slice with a bounded brightness change. The pixel budget is the maximum change per 8-bit channel. The image must pass the upload screen first.</p>
    <label className="range">Comparison image <input type="file" accept="image/jpeg,image/png" onChange={e=>setLocal(e.target.files?.[0] ?? null)}/></label>
    <label className="range">Pixel budget <output>{budget} / 255</output><input type="range" min="0" max="8" value={budget} onChange={e=>setBudget(+e.target.value)}/></label>
    {status && <p role="status">{status}</p>}
    {!file && <p>Select a scan in Clinical XAI or upload a comparison image here.</p>}
    {comparison && <>
      <div className="comparison">
        <img src={comparison.clean} alt="Original MRI"/>
        <img src={amplify ? comparison.amplified : comparison.changed} alt={amplify ? 'Amplified difference map' : 'Brightness-adjusted MRI'} style={{clipPath:'inset(0 0 0 '+split+'%)'}}/>
        <span style={{left:split+'%'}}/>
      </div>
      <label className="range">Comparison divider <input type="range" min="0" max="100" value={split} onChange={e=>setSplit(+e.target.value)}/></label>
      <label className="switch"><input type="checkbox" checked={amplify} onChange={e=>setAmplify(e.target.checked)}/> Show difference map at 10×</label>
      <div className="lab-metrics">{([['EfficientNet-B0', comparison.cnn], ['ViT-Base/16', comparison.vit]] as const).map(([name, drift]) =>
        <section className="panel" key={name}><h2>{name}</h2>{drift ? <>
          <p>L1 score drift {drift.l1.toFixed(4)}</p>
          {Object.keys(names).map(label=><div className="drift" key={label}><span>{names[label]}</span><code>{pct(drift.clean[label])} → {pct(drift.changed[label])}</code></div>)}
        </> : <p>Checkpoint unavailable</p>}</section>
      )}</div>
    </>}
    <GateTradeoff/>
    <DomainStrip/>
  </section></main>;
}

type AttackRow = {family:string; samples:number; attack_success_without_gate:number; detection_rate:number; residual_misclassification_among_accepted:number|null};
type Evaluation = {generated_utc:string; frozen_threshold:{thresholds:Record<string, number>; target_clean_flag_rate:number};
  held_out_clean:{samples:number; without_gate:{accuracy:number}; with_gate:{rejection_rate:number; accuracy_among_accepted:number|null}};
  attacks:Record<string, AttackRow>; tradeoff_held_out:{rows:(Record<string, number> & {frozen:boolean})[]}; coverage:{family:string; norm:string; budget:string|number; status:string}[]};
function GateTradeoff() {
  const [data, setData] = useState<Evaluation|null>(null);
  const [status, setStatus] = useState('Loading measured gate evaluation…');
  useEffect(()=>{
    fetch('/api/gate-evaluation').then(async r=>{if (!r.ok) throw Error(await apiError(r)); return r.json();})
      .then(d=>{setData(d); setStatus('');}).catch(e=>setStatus(e instanceof Error ? e.message : 'Evaluation unavailable.'));
  },[]);
  if (!data) return <p role="status">{status}</p>;
  const attacks = Object.keys(data.attacks);
  const missing = data.coverage.filter(c=>c.status!=='Evaluated');
  return <section className="tradeoff" aria-label="Measured gate trade-off">
    <h2><Shield size={16}/> Measured upload-gate trade-off (held-out)</h2>
    <p>Stage 1 screen, thresholds frozen on calibration ({Object.entries(data.frozen_threshold.thresholds).map(([k,v])=>k.replace(/_/g,' ')+' '+v.toPrecision(3)).join(', ')}) · classifier accuracy {pct(data.held_out_clean.without_gate.accuracy)} without gate,
      {' '}{pct(data.held_out_clean.with_gate.accuracy_among_accepted ?? 0)} among accepted · clean rejection {pct(data.held_out_clean.with_gate.rejection_rate)} ({data.held_out_clean.samples} scans).</p>
    <div className="table-wrap"><table><thead><tr><th>Attack</th><th>n</th><th>Success without gate</th><th>Detected</th><th>Residual misclass. (accepted)</th></tr></thead>
      <tbody>{attacks.map(k=>{const a=data.attacks[k]; return <tr key={k}><td>{k.replace('_linf',' ε ')}/255</td><td>{a.samples}</td><td>{pct(a.attack_success_without_gate)}</td><td>{pct(a.detection_rate)}</td><td>{a.residual_misclassification_among_accepted==null?'n/a':pct(a.residual_misclassification_among_accepted)}</td></tr>;})}</tbody></table></div>
    <div className="table-wrap"><table><thead><tr><th>Calibration target</th><th>Clean rejection</th>{attacks.map(k=><th key={k}>{k.replace('_linf',' ε')}</th>)}</tr></thead>
      <tbody>{data.tradeoff_held_out.rows.map(row=><tr key={row.target} className={row.frozen?'frozen':''}><td>{pct(row.target)}{row.frozen?' (frozen)':''}</td><td>{pct(row.clean_rejection)}</td>{attacks.map(k=><td key={k}>{pct(row[k])}</td>)}</tr>)}</tbody></table></div>
    <p className="muted">Each row's thresholds come from the calibration split for that target; held-out data only measures them. Not evaluated: {missing.map(c=>`${c.family} ${c.norm} ${c.budget}`).join(' · ')}.</p>
  </section>;
}

export function DomainStrip() {
  return <div className="domain-strip" aria-label="Dataset roles">
    {Object.entries({'Nickparvar':'CNN source','Figshare':'Transfer dataset','BraTS 2021':'Segmentation dataset','Br35H':'Binary dataset'}).map(([name,role])=>
      <div key={name}><strong>{name}</strong><small>{role}</small></div>)}
  </div>;
}

export function GenerationStudio() {
  const [model, setModel] = useState('DDPM');
  const [frames, setFrames] = useState<string[]>([]);
  const [frame, setFrame] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [status, setStatus] = useState('Loading artifacts…');
  useEffect(()=>{
    const controller = new AbortController();
    setFrames([]); setFrame(0); setPlaying(false); setStatus('Loading artifacts…');
    fetch('/api/generative/'+model,{signal:controller.signal}).then(r=>{
      if (!r.ok) throw Error();
      return r.json();
    }).then((items:string[])=>{if (!controller.signal.aborted) {setFrames(items); setStatus(items.length ? '' : 'No generated samples are saved for this model.');}})
      .catch(()=>{if (!controller.signal.aborted) setStatus('Could not load artifacts.');});
    return ()=>controller.abort();
  },[model]);
  useEffect(()=>{
    if (!playing || frames.length<2) return;
    const timer=setInterval(()=>setFrame(i=>(i+1)%frames.length),800);
    return ()=>clearInterval(timer);
  },[playing,frames.length]);
  return <main className="lab"><section className="panel work-panel">
    <h2><Database size={18}/> Generative studio</h2>
    <nav aria-label="Generator">{['DDPM','DCGAN','Conv-VAE'].map(name=><button key={name} aria-pressed={name===model} onClick={()=>setModel(name)}>{name}</button>)}</nav>
    {status && <div className="artifact-empty" role="status">{status}</div>}
    {frames[frame] && <motion.img key={model+frame} initial={{opacity:.65}} animate={{opacity:1}} className="artifact" alt={frames[frame]} src={'/api/generative/'+model+'/'+encodeURIComponent(frames[frame])}/>}
    {frames.length>1 && <><label className="range">Saved frame <output>{frame+1} / {frames.length}</output><input type="range" min="0" max={frames.length-1} value={frame} onChange={e=>setFrame(+e.target.value)}/></label>
      <button className="action" onClick={()=>setPlaying(!playing)}>{playing?<Pause size={14}/>:<Play size={14}/>} {playing?'Pause':'Play saved frames'}</button></>}
  </section></main>;
}

const commands = {
  'Paired robustness CLI': 'python -m src.eval.evaluate_robustness --clean CLEAN_DIR --perturbed PAIRED_DIR --pixel-budget 2 --gate',
  'Adversarial benchmark CLI': 'python -m src.eval.adversarial_benchmark --attacks FGSM:2,4,8 PGD:2,4,8 Square:8',
  'Gate evaluation CLI': 'python -m src.eval.evaluate_gate --target-clean-rejection 0.05',
  'Phase 7 report CLI':'python -m src.report.llm_report --image-path MRI.png --output-dir results/phase7',
};
export function ConfigStudio() {
  const files = ['base.yaml','cnn_classifier.yaml','vit_classifier.yaml'];
  const [active,setActive] = useState(files[0]);
  const [body,setBody] = useState('');
  const [copy,setCopy] = useState('');
  useEffect(()=>{
    setCopy('');
    if (active in commands) {setBody(commands[active as keyof typeof commands]); return;}
    setBody('Loading configuration…');
    const controller = new AbortController();
    fetch('/api/config/'+active,{signal:controller.signal}).then(r=>{
      if (!r.ok) throw Error();
      return r.text();
    }).then(text=>{if (!controller.signal.aborted) setBody(text);}).catch(()=>{
      if (!controller.signal.aborted) setBody('Configuration unavailable.');
    });
    return ()=>controller.abort();
  },[active]);
  return <main className="lab"><section className="panel work-panel">
    <div className="section-head"><h2><Terminal size={18}/> 8-phase CLI &amp; YAML</h2><button className="action" onClick={async()=>{try {await navigator.clipboard.writeText(body);setCopy('Copied');} catch {setCopy('Copy unavailable');}}}><Copy size={14}/> {copy || 'Copy'}</button></div>
    <nav className="file-nav" aria-label="Configuration file">{[...files,...Object.keys(commands)].map(name=><button key={name} aria-pressed={active===name} onClick={()=>setActive(name)}>{name}</button>)}</nav>
    <pre>{body}</pre>
  </section></main>;
}
