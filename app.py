"""
Heart Disease Risk Predictor - Flask app serving a KNN classifier.
Run locally:  python app.py
Render start: gunicorn app:app
"""
import glob
import os

import joblib
import pandas as pd
from flask import Flask, jsonify, request, Response

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def find_model_path():
    env = os.environ.get("MODEL_PATH")
    if env:
        return env
    for name in ("knnmodel.pkl", "knnmodel__2_.pkl"):
        p = os.path.join(BASE_DIR, name)
        if os.path.exists(p):
            return p
    found = glob.glob(os.path.join(BASE_DIR, "*.pkl"))
    if found:
        return found[0]
    raise FileNotFoundError("No .pkl model file found next to app.py")


model = joblib.load(find_model_path())
FEATURES = list(model.feature_names_in_)

# Encodings (alphabetical label encoding, verified against the model's training data)
# Sex: F=0, M=1 | ChestPainType: ASY=0, ATA=1, NAP=2, TA=3
# RestingECG: LVH=0, Normal=1, ST=2 | ExerciseAngina: N=0, Y=1
# ST_Slope: Down=0, Flat=1, Up=2
RULES = {
    "Age": (1, 120, int),
    "Sex": (0, 1, int),
    "ChestPainType": (0, 3, int),
    "RestingBP": (0, 300, float),
    "Cholesterol": (0, 800, float),
    "FastingBS": (0, 1, int),
    "RestingECG": (0, 2, int),
    "MaxHR": (30, 250, float),
    "ExerciseAngina": (0, 1, int),
    "Oldpeak": (-5, 10, float),
    "ST_Slope": (0, 2, int),
}

app = Flask(__name__)

PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>CardioScan · Heart Risk Predictor</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap" rel="stylesheet">
<style>
:root{
  --bg:#0b1020; --card:rgba(255,255,255,.06); --border:rgba(255,255,255,.12);
  --text:#eef1ff; --muted:#9aa3c7; --accent:#7c5cff; --accent2:#ff5c8a;
  --good:#2ee6a6; --bad:#ff5c7a; --warn:#ffb84d;
}
*{box-sizing:border-box;margin:0;padding:0}
body{
  font-family:'Inter',system-ui,sans-serif;color:var(--text);min-height:100vh;
  background:
    radial-gradient(900px 500px at 10% -10%,rgba(124,92,255,.35),transparent 60%),
    radial-gradient(800px 500px at 100% 0%,rgba(255,92,138,.28),transparent 60%),
    radial-gradient(700px 500px at 50% 120%,rgba(46,230,166,.15),transparent 60%),
    var(--bg);
  padding:32px 16px 60px;
}
.wrap{max-width:1100px;margin:0 auto}
header{text-align:center;margin-bottom:32px}
.logo{display:inline-flex;align-items:center;gap:10px;font-weight:800;letter-spacing:.3px;font-size:14px;
  padding:8px 16px;border-radius:999px;background:var(--card);border:1px solid var(--border);color:var(--muted)}
.pulse{width:10px;height:10px;border-radius:50%;background:var(--accent2);box-shadow:0 0 0 0 rgba(255,92,138,.7);animation:pulse 1.6s infinite}
@keyframes pulse{70%{box-shadow:0 0 0 12px rgba(255,92,138,0)}100%{box-shadow:0 0 0 0 rgba(255,92,138,0)}}
h1{font-size:clamp(30px,5vw,48px);font-weight:800;margin:18px 0 10px;line-height:1.1}
h1 span{background:linear-gradient(90deg,var(--accent),var(--accent2));-webkit-background-clip:text;background-clip:text;color:transparent}
header p{color:var(--muted);max-width:560px;margin:0 auto;line-height:1.6}
.grid{display:grid;grid-template-columns:1.4fr 1fr;gap:24px;align-items:start}
@media(max-width:900px){.grid{grid-template-columns:1fr}}
.card{background:var(--card);border:1px solid var(--border);border-radius:24px;padding:28px;backdrop-filter:blur(18px);
  box-shadow:0 20px 60px rgba(0,0,0,.35)}
.card h2{font-size:18px;margin-bottom:20px;display:flex;align-items:center;gap:10px}
.fields{display:grid;grid-template-columns:1fr 1fr;gap:20px 22px}
@media(max-width:600px){.fields{grid-template-columns:1fr}}
.field.full{grid-column:1/-1}
label.lbl{display:flex;justify-content:space-between;align-items:baseline;font-size:13px;font-weight:600;color:var(--muted);margin-bottom:9px}
label.lbl b{color:var(--text);font-size:15px;font-variant-numeric:tabular-nums}
input[type=range]{-webkit-appearance:none;appearance:none;width:100%;height:6px;border-radius:99px;outline:none;
  background:linear-gradient(90deg,var(--accent) var(--p,50%),rgba(255,255,255,.14) var(--p,50%))}
input[type=range]::-webkit-slider-thumb{-webkit-appearance:none;width:20px;height:20px;border-radius:50%;background:#fff;
  border:4px solid var(--accent);cursor:pointer;box-shadow:0 2px 10px rgba(0,0,0,.4)}
input[type=range]::-moz-range-thumb{width:14px;height:14px;border-radius:50%;background:#fff;border:4px solid var(--accent);cursor:pointer}
select{width:100%;padding:12px 14px;border-radius:14px;border:1px solid var(--border);background:rgba(255,255,255,.07);
  color:var(--text);font:inherit;font-size:14px;outline:none;cursor:pointer}
select:focus{border-color:var(--accent)}
select option{background:#151a33;color:#fff}
.seg{display:flex;background:rgba(255,255,255,.07);border:1px solid var(--border);border-radius:14px;padding:4px;gap:4px}
.seg input{display:none}
.seg label{flex:1;text-align:center;padding:9px 6px;font-size:13px;font-weight:600;color:var(--muted);border-radius:10px;cursor:pointer;transition:.2s}
.seg input:checked+label{background:linear-gradient(135deg,var(--accent),var(--accent2));color:#fff;box-shadow:0 4px 14px rgba(124,92,255,.45)}
button.go{margin-top:26px;width:100%;padding:16px;border:0;border-radius:16px;font:inherit;font-size:16px;font-weight:700;color:#fff;cursor:pointer;
  background:linear-gradient(135deg,var(--accent),var(--accent2));box-shadow:0 12px 30px rgba(124,92,255,.4);transition:.2s}
button.go:hover{transform:translateY(-2px)}
button.go:disabled{opacity:.6;cursor:wait;transform:none}
.result{text-align:center;position:sticky;top:20px}
.placeholder{color:var(--muted);padding:40px 10px;line-height:1.7}
.placeholder .heart{font-size:54px;display:block;margin-bottom:10px;animation:beat 1.4s infinite}
@keyframes beat{0%,100%{transform:scale(1)}15%{transform:scale(1.18)}30%{transform:scale(1)}45%{transform:scale(1.12)}}
.gauge{position:relative;width:220px;height:220px;margin:6px auto 18px}
.gauge svg{transform:rotate(-90deg)}
.gauge .track{stroke:rgba(255,255,255,.1)}
.gauge .bar{transition:stroke-dashoffset 1.2s cubic-bezier(.2,.8,.2,1),stroke .4s}
.gauge .val{position:absolute;inset:0;display:flex;flex-direction:column;align-items:center;justify-content:center}
.gauge .val strong{font-size:46px;font-weight:800;font-variant-numeric:tabular-nums}
.gauge .val span{font-size:12px;color:var(--muted);text-transform:uppercase;letter-spacing:1.5px}
.badge{display:inline-block;padding:8px 18px;border-radius:999px;font-weight:700;font-size:14px;margin-bottom:12px}
.badge.low{background:rgba(46,230,166,.15);color:var(--good);border:1px solid rgba(46,230,166,.4)}
.badge.high{background:rgba(255,92,122,.15);color:var(--bad);border:1px solid rgba(255,92,122,.4)}
.badge.mid{background:rgba(255,184,77,.15);color:var(--warn);border:1px solid rgba(255,184,77,.4)}
.msg{color:var(--muted);font-size:14px;line-height:1.6;margin-bottom:18px}
.dots{display:flex;justify-content:center;gap:8px;margin-bottom:8px}
.dots i{width:26px;height:26px;border-radius:50%;display:grid;place-items:center;font-style:normal;font-size:13px;
  background:rgba(255,255,255,.08);border:1px solid var(--border)}
.dots i.pos{background:rgba(255,92,122,.2);border-color:var(--bad)}
.dots i.neg{background:rgba(46,230,166,.2);border-color:var(--good)}
.dots-cap{font-size:12px;color:var(--muted)}
.err{color:var(--bad);font-size:14px;margin-top:10px}
.disclaimer{margin-top:22px;padding:14px 16px;border-radius:14px;background:rgba(255,184,77,.08);border:1px solid rgba(255,184,77,.25);
  color:#e8c88c;font-size:12.5px;line-height:1.6;text-align:left}
footer{text-align:center;color:var(--muted);font-size:12.5px;margin-top:36px}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div class="logo"><span class="pulse"></span> CARDIOSCAN · KNN MODEL</div>
    <h1>Heart Disease <span>Risk Predictor</span></h1>
    <p>Enter a patient's clinical details and let the K-Nearest Neighbors model compare them with similar past cases.</p>
  </header>

  <div class="grid">
    <form class="card" id="form" autocomplete="off">
      <h2>🩺 Patient details</h2>
      <div class="fields">
        <div class="field">
          <label class="lbl">Age <b id="v-Age">50</b></label>
          <input type="range" name="Age" min="18" max="100" step="1" value="50">
        </div>
        <div class="field">
          <label class="lbl">Sex</label>
          <div class="seg">
            <input type="radio" name="Sex" id="sx1" value="1" checked><label for="sx1">Male</label>
            <input type="radio" name="Sex" id="sx0" value="0"><label for="sx0">Female</label>
          </div>
        </div>
        <div class="field full">
          <label class="lbl">Chest pain type</label>
          <select name="ChestPainType">
            <option value="0">ASY · Asymptomatic</option>
            <option value="1">ATA · Atypical angina</option>
            <option value="2">NAP · Non-anginal pain</option>
            <option value="3">TA · Typical angina</option>
          </select>
        </div>
        <div class="field">
          <label class="lbl">Resting BP <b><span id="v-RestingBP">120</span> mm Hg</b></label>
          <input type="range" name="RestingBP" min="0" max="220" step="1" value="120">
        </div>
        <div class="field">
          <label class="lbl">Cholesterol <b><span id="v-Cholesterol">200</span> mg/dl</b></label>
          <input type="range" name="Cholesterol" min="0" max="620" step="1" value="200">
        </div>
        <div class="field">
          <label class="lbl">Max heart rate <b><span id="v-MaxHR">150</span> bpm</b></label>
          <input type="range" name="MaxHR" min="60" max="220" step="1" value="150">
        </div>
        <div class="field">
          <label class="lbl">Oldpeak (ST depression) <b id="v-Oldpeak">0.0</b></label>
          <input type="range" name="Oldpeak" min="-3" max="7" step="0.1" value="0">
        </div>
        <div class="field">
          <label class="lbl">Fasting blood sugar</label>
          <div class="seg">
            <input type="radio" name="FastingBS" id="fb0" value="0" checked><label for="fb0">≤ 120 mg/dl</label>
            <input type="radio" name="FastingBS" id="fb1" value="1"><label for="fb1">&gt; 120 mg/dl</label>
          </div>
        </div>
        <div class="field">
          <label class="lbl">Exercise-induced angina</label>
          <div class="seg">
            <input type="radio" name="ExerciseAngina" id="ea0" value="0" checked><label for="ea0">No</label>
            <input type="radio" name="ExerciseAngina" id="ea1" value="1"><label for="ea1">Yes</label>
          </div>
        </div>
        <div class="field">
          <label class="lbl">Resting ECG</label>
          <select name="RestingECG">
            <option value="1">Normal</option>
            <option value="2">ST-T wave abnormality</option>
            <option value="0">LV hypertrophy</option>
          </select>
        </div>
        <div class="field">
          <label class="lbl">ST slope</label>
          <select name="ST_Slope">
            <option value="2">Up</option>
            <option value="1">Flat</option>
            <option value="0">Down</option>
          </select>
        </div>
      </div>
      <button class="go" id="btn" type="submit">Analyze risk →</button>
      <div class="err" id="err"></div>
    </form>

    <aside class="card result" id="result">
      <div class="placeholder">
        <span class="heart">❤️</span>
        Your prediction will appear here.<br>Fill in the form and hit <b>Analyze risk</b>.
      </div>
    </aside>
  </div>
  <footer>Built with Flask &amp; scikit-learn · Deployed on Render</footer>
</div>

<script>
const form = document.getElementById('form');
const resultEl = document.getElementById('result');
const btn = document.getElementById('btn');
const errEl = document.getElementById('err');

function paint(r){
  const min = +r.min, max = +r.max, p = ((+r.value - min) / (max - min)) * 100;
  r.style.setProperty('--p', p + '%');
  const out = document.getElementById('v-' + r.name);
  if(out) out.textContent = r.name === 'Oldpeak' ? (+r.value).toFixed(1) : r.value;
}
form.querySelectorAll('input[type=range]').forEach(r => {
  paint(r); r.addEventListener('input', () => paint(r));
});

form.addEventListener('submit', async e => {
  e.preventDefault();
  errEl.textContent = '';
  btn.disabled = true; btn.textContent = 'Analyzing…';
  const data = Object.fromEntries(new FormData(form).entries());
  try {
    const res = await fetch('/predict', {
      method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify(data)
    });
    const j = await res.json();
    if(!res.ok) throw new Error(j.error || 'Something went wrong');
    show(j);
  } catch(err){
    errEl.textContent = err.message;
  } finally {
    btn.disabled = false; btn.textContent = 'Analyze risk →';
  }
});

function show(j){
  const pct = Math.round(j.probability * 100);
  const level = pct >= 60 ? 'high' : pct >= 40 ? 'mid' : 'low';
  const color = {high:'var(--bad)', mid:'var(--warn)', low:'var(--good)'}[level];
  const label = {high:'Higher risk', mid:'Uncertain', low:'Lower risk'}[level];
  const text = {
    high:'Most of the nearest matching patients in the training data had heart disease.',
    mid:'The nearest matching patients are split. Treat this result with extra caution.',
    low:'Most of the nearest matching patients in the training data did not have heart disease.'
  }[level];
  const R = 90, C = 2 * Math.PI * R;
  const dots = j.neighbors.map(n => `<i class="${n ? 'pos':'neg'}">${n ? '♥' : '✓'}</i>`).join('');
  resultEl.innerHTML = `
    <div class="gauge">
      <svg width="220" height="220" viewBox="0 0 220 220">
        <circle class="track" cx="110" cy="110" r="${R}" fill="none" stroke-width="16"/>
        <circle class="bar" id="bar" cx="110" cy="110" r="${R}" fill="none" stroke-width="16"
          stroke-linecap="round" stroke="${color}" stroke-dasharray="${C}" stroke-dashoffset="${C}"/>
      </svg>
      <div class="val"><strong id="num">0%</strong><span>Heart disease</span></div>
    </div>
    <div class="badge ${level}">${label}</div>
    <p class="msg">${text}</p>
    <div class="dots">${dots}</div>
    <div class="dots-cap">${j.positive_votes} of ${j.k} nearest neighbours had heart disease</div>
    <div class="disclaimer">⚠️ For educational purposes only. This is not a medical diagnosis. Please consult a qualified doctor.</div>`;
  requestAnimationFrame(() => {
    document.getElementById('bar').style.strokeDashoffset = C * (1 - j.probability);
  });
  const num = document.getElementById('num'); let cur = 0;
  const t = setInterval(() => {
    cur += Math.max(1, Math.ceil(pct / 30));
    if(cur >= pct){ cur = pct; clearInterval(t); }
    num.textContent = cur + '%';
  }, 30);
}
</script>
</body>
</html>"""


@app.get("/")
def index():
    return Response(PAGE, mimetype="text/html")


@app.get("/health")
def health():
    return jsonify(status="ok")


@app.post("/predict")
def predict():
    payload = request.get_json(silent=True) or {}
    row = {}
    for name in FEATURES:
        if name not in payload:
            return jsonify(error=f"Missing field: {name}"), 400
        lo, hi, cast = RULES.get(name, (float("-inf"), float("inf"), float))
        try:
            value = cast(float(payload[name]))
        except (TypeError, ValueError):
            return jsonify(error=f"Invalid value for {name}"), 400
        if not lo <= value <= hi:
            return jsonify(error=f"{name} must be between {lo} and {hi}"), 400
        row[name] = value

    X = pd.DataFrame([row], columns=FEATURES)
    proba = model.predict_proba(X)[0]
    classes = list(model.classes_)
    p_pos = float(proba[classes.index(1)])

    _, idx = model.kneighbors(X)
    y_train = getattr(model, "_y", None)
    neighbors = [int(model.classes_[y_train[i]]) for i in idx[0]] if y_train is not None else []
    k = len(neighbors) or int(model.n_neighbors)

    return jsonify(
        prediction=int(model.predict(X)[0]),
        probability=p_pos,
        neighbors=neighbors,
        positive_votes=sum(neighbors) if neighbors else round(p_pos * k),
        k=k,
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)
