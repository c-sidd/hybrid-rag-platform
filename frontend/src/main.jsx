import React, { useEffect, useState } from 'react';
import { createRoot } from 'react-dom/client';
import './style.css';

const API = import.meta.env.VITE_API_URL || '';
const displayName = name => name?.replaceAll('+', ' ') || '';

function App() {
  const [docs, setDocs] = useState([]);
  const [selected, setSelected] = useState('');
  const [question, setQuestion] = useState('');
  const [mode, setMode] = useState('hybrid');
  const [messages, setMessages] = useState([]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [uploading, setUploading] = useState(false);
  const [source, setSource] = useState(null);
  const [token, setToken] = useState('');

  async function refresh(credential) {
    const response = await fetch(`${API}/api/documents`, { headers: { Authorization: `Bearer ${credential}` } });
    if (!response.ok) throw new Error('Could not load documents');
    const list = await response.json();
    setDocs(list);
    setSelected(current => current || list[0]?.id || '');
  }
  useEffect(() => {
    const saved = localStorage.getItem('sourcebound_demo_token');
    if (!saved) return;
    fetch(`${API}/api/session`, { headers: { Authorization: `Bearer ${saved}` } })
      .then(response => {
        if (!response.ok) throw new Error('Session expired');
        setToken(saved);
        return refresh(saved);
      })
      .catch(() => localStorage.removeItem('sourcebound_demo_token'));
  }, []);

  async function openDemo() {
    setBusy(true); setError('');
    try {
      const response = await fetch(`${API}/api/demo`, { method: 'POST' });
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || 'Could not open demo');
      localStorage.setItem('sourcebound_demo_token', data.token);
      setToken(data.token);
      await refresh(data.token);
    } catch (e) { setError(e.message); }
    finally { setBusy(false); }
  }

  async function upload(event) {
    const file = event.target.files?.[0];
    if (!file) return;
    setUploading(true); setError('');
    try {
      const form = new FormData(); form.append('file', file);
      const response = await fetch(`${API}/api/documents`, { method: 'POST', headers: { Authorization: `Bearer ${token}` }, body: form });
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || 'Upload failed');
      await refresh(token); setSelected(data.id); setMessages([]);
    } catch (e) { setError(e.message); }
    finally { setUploading(false); event.target.value = ''; }
  }

  async function ask(event) {
    event.preventDefault();
    if (!selected || !question.trim() || busy) return;
    const asked = question.trim();
    setQuestion(''); setBusy(true); setError('');
    setMessages(items => [...items, { question: asked, pending: true }]);
    try {
      const response = await fetch(`${API}/api/query/stream`, { method: 'POST', headers: { 'Content-Type': 'application/json', Authorization: `Bearer ${token}` }, body: JSON.stringify({ document_id: selected, question: asked, mode }) });
      if (!response.ok) {
        const data = await response.json();
        throw new Error(data.detail || 'Query failed');
      }
      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = '';
      let answer = '';
      let finished = false;
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const frames = buffer.split('\n\n');
        buffer = frames.pop();
        for (const frame of frames) {
          const event = frame.match(/^event: (.+)$/m)?.[1];
          const raw = frame.match(/^data: (.+)$/m)?.[1];
          if (!raw) continue;
          const data = JSON.parse(raw);
          if (event === 'error') throw new Error(data.message || 'Answer failed');
          if (event === 'delta') {
            answer += data.text;
            setMessages(items => [...items.slice(0, -1), { question: asked, answer, pending: true }]);
          }
          if (event === 'result') {
            finished = true;
            setMessages(items => [...items.slice(0, -1), { question: asked, ...data }]);
          }
        }
      }
      if (!finished) throw new Error('Answer stream ended unexpectedly');
    } catch (e) {
      setMessages(items => items.slice(0, -1)); setQuestion(asked); setError(e.message);
    } finally { setBusy(false); }
  }

  function answerWithCitations(message) {
    const inline = text => text.split(/(\*\*[^*]+\*\*|`[^`]+`)/g).map((part, index) => {
      if (part.startsWith('**') && part.endsWith('**')) return <strong key={index}>{part.slice(2, -2)}</strong>;
      if (part.startsWith('`') && part.endsWith('`')) return <code key={index}>{part.slice(1, -1)}</code>;
      return <React.Fragment key={index}>{part}</React.Fragment>;
    });
    return message.answer.split(/(\[\d+\])/g).map((part, index) => {
      const number = /^\[(\d+)\]$/.exec(part)?.[1];
      const citation = message.citations?.find(c => c.number === Number(number));
      return citation ? <button className="citation" key={index} onClick={() => setSource(citation)}>p. {citation.page}</button> : <React.Fragment key={index}>{inline(part)}</React.Fragment>;
    });
  }

  const selectedName = docs.find(d => d.id === selected)?.name || '';
  const prompts = selectedName.includes('NIST')
    ? ['What are the six functions of the CSF 2.0 Core?', 'What does the GOVERN function cover?', 'How are Functions, Categories, and Subcategories related?']
    : selectedName.includes('Service+Level+Agreement')
      ? ['What is the API and console availability commitment?', 'What are the incident response commitments?', 'How are service credits calculated?']
      : ['What is the main purpose of this document?', 'Which terms are defined in this document?', 'What does this document say about its scope?'];

  return <div className="shell">
    <aside className="sidebar">
      <div className="brand"><span className="brand-icon">◈</span> SOURCEBOUND</div>
      <div className="side-heading">WORKSPACE</div>
      <div className="side-copy">Ask questions. Inspect the evidence.</div>
      <label className="upload">{uploading ? 'Indexing PDF…' : '+ Add a PDF'}<input type="file" accept="application/pdf,.pdf" disabled={!token || uploading} onChange={upload}/></label>
      <div className="side-heading docs-heading">DOCUMENTS <span>{docs.length}</span></div>
      <div className="docs">{docs.map(doc => <button key={doc.id} className={`doc ${selected === doc.id ? 'active' : ''}`} onClick={() => { setSelected(doc.id); setMessages([]); setSource(null); }}><span>▤</span><span title={displayName(doc.name)}>{displayName(doc.name)}</span></button>)}</div>
      <div className="side-footer">HYBRID RETRIEVAL · CITED ANSWERS</div>
    </aside>
    <main className="main">
      <header><div><span className="eyebrow">DOCUMENT INTELLIGENCE</span><h1>{displayName(selectedName) || 'Your research workspace'}</h1></div><span className="status"><i/> System ready</span></header>
      <section className="conversation">
        {!selected ? <div className="empty"><div className="empty-icon">◈</div><h2>Answers with a paper trail.</h2><p>Open a demo workspace with the sample documents, then inspect evidence behind every cited answer.</p><button className="demo-button" onClick={openDemo} disabled={busy}>{busy ? 'Opening…' : 'Open demo workspace ↗'}</button></div> : messages.length === 0 ? <div className="empty"><div className="empty-icon">⌕</div><h2>Explore this document</h2><p>Ask for a precise figure, a section summary, or an explanation. Open the page badges to inspect the supporting passage.</p><div className="prompts">{prompts.map(p => <button key={p} onClick={() => setQuestion(p)}>{p} ↗</button>)}</div></div> : messages.map((message, i) => <article className="exchange" key={i}><div className="user-question"><span>YOU</span><p>{message.question}</p></div><div className="answer"><span className="answer-label">◈ SOURCEBOUND</span>{message.pending ? <p className="working">{message.answer ? answerWithCitations(message) : 'Searching document…'}</p> : <><p>{answerWithCitations(message)}</p><div className="telemetry"><span>{message.latency_ms} ms</span><span>{message.cached ? '⚡ Cached' : 'Fresh answer'}</span><span>{message.sources} sources</span><span>{message.mode === 'hybrid' ? 'Hybrid RRF' : 'Vector'}</span></div></>}</div></article>)}
      </section>
      <div className="composer-area">{error && <div className="error">{error}</div>}<form onSubmit={ask}><input aria-label="Ask a question" value={question} onChange={e => setQuestion(e.target.value)} placeholder={selected ? 'Ask a question about this document…' : 'Add a PDF to begin'} disabled={!selected || busy}/><select aria-label="Search mode" value={mode} onChange={e => setMode(e.target.value)}><option value="hybrid">Hybrid</option><option value="vector">Vector only</option></select><button disabled={!selected || !question.trim() || busy}>Ask ↗</button></form><p>Answers are generated from indexed passages. Check citations for important claims.</p></div>
    </main>
    {source && <div className="source-backdrop" onClick={() => setSource(null)}><aside className="source-panel" onClick={e => e.stopPropagation()}><button className="close" onClick={() => setSource(null)}>×</button><span className="eyebrow">SOURCE PASSAGE</span><h2>Page {source.page}</h2><p>{source.excerpt}</p><small>Chunk {source.chunk_id}</small></aside></div>}
  </div>;
}

createRoot(document.getElementById('root')).render(<App />);
