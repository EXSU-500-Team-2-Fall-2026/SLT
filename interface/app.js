const $ = id => document.getElementById(id);
const models = [
  ['metadata_baseline', 'Metadata baseline', 'This baseline uses age, sex and body site. It does not use the image.'],
  ['classical_ml', 'Classical ML', 'This model uses measured features of the image, including lesion shape, colour and texture.'],
  ['cnn', 'CNN', 'This convolutional neural network learns visual patterns directly from dermoscopic image pixels.']
];
for (const site of ['abdomen','acral','back','chest','ear','face','foot','genital','hand','lower extremity','neck','scalp','trunk','upper extremity']) {
  $('site').add(new Option(site[0].toUpperCase()+site.slice(1), site));
}
let selected, previewUrl, stream, ready = false, cameraTicket = 0, revision = 0, busy = false;
function update() {
  $('analyze').disabled = !ready || !selected || busy || !$('age').validity.valid || !$('cameraControls').hidden;
}
function invalidate() {
  revision++;
  busy = false;
  $('results').textContent = 'Analyze an image to see the three model results.';
  update();
}
function stopCamera() {
  cameraTicket++;
  if (stream) stream.getTracks().forEach(track => track.stop());
  stream = null;
  $('video').srcObject = null;
  $('video').hidden = true;
  $('cameraControls').hidden = true;
  $('preview').hidden = !selected;
  $('empty').hidden = Boolean(selected);
  update();
}
async function choose(blob, sample = false) {
  stopCamera();
  selected = null;
  invalidate();
  const ticket = revision;
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  $('preview').hidden = true;
  $('empty').hidden = false;
  $('imageStatus').textContent = '';
  if (!blob || !['image/jpeg','image/png'].includes(blob.type) || blob.size > 10*1024*1024) {
    $('imageStatus').textContent = 'Choose a JPEG or PNG up to 10 MiB.'; return;
  }
  previewUrl = URL.createObjectURL(blob);
  $('preview').src = previewUrl;
  try { await $('preview').decode(); }
  catch { if (revision === ticket) $('imageStatus').textContent = 'Unable to read this image.'; return; }
  if (revision !== ticket) return;
  selected = blob;
  $('preview').hidden = false;
  $('empty').hidden = true;
  $('age').value = sample ? '40' : '';
  $('sex').value = sample ? 'female' : '';
  $('site').value = sample ? 'back' : '';
  $('imageStatus').textContent = sample ? 'Sample case · ISIC_0034524' : 'Image ready.';
  update();
}
$('upload').onclick = () => { $('file').value=''; $('file').click(); };
$('file').onchange = () => { if ($('file').files[0]) choose($('file').files[0]); };
$('sample').onclick = async () => {
  const ticket = ++revision;
  try {
    const response = await fetch('/assets/ISIC_0034524.jpg');
    if (!response.ok) throw Error();
    const blob = await response.blob();
    if (ticket === revision) await choose(blob,true);
  } catch { $('imageStatus').textContent = 'Unable to load the sample.'; busy=false;update(); }
};
$('camera').onclick = async () => {
  stopCamera(); invalidate();
  const ticket = cameraTicket;
  try {
    const media = await navigator.mediaDevices.getUserMedia({video:{facingMode:{ideal:'environment'}},audio:false});
    if (ticket !== cameraTicket) {media.getTracks().forEach(track=>track.stop());return;}
    stream = media;
    $('video').srcObject = media;
    $('video').hidden = false;
    $('empty').hidden = $('preview').hidden = true;
    $('cameraControls').hidden = false;
    $('imageStatus').textContent = 'Position the camera through the dermatoscope.';
    update();
  } catch { if(ticket === cameraTicket) $('imageStatus').textContent = 'Camera unavailable. Allow camera access on localhost or HTTPS, or upload an image.'; }
};
$('capture').onclick = () => {
  const video = $('video');
  if (!video.videoWidth) return;
  const canvas = document.createElement('canvas');
  canvas.width = video.videoWidth; canvas.height = video.videoHeight;
  canvas.getContext('2d').drawImage(video,0,0);
  const ticket = cameraTicket;
  canvas.toBlob(blob => {if(ticket === cameraTicket) choose(blob);},'image/jpeg',0.95);
};
$('cancel').onclick = () => {stopCamera();$('imageStatus').textContent='';};
window.addEventListener('pagehide',stopCamera);
for (const id of ['age','sex','site']) $(id).oninput = invalidate;
function line(element, tag, text) {
  const child = document.createElement(tag);
  child.textContent = text;
  element.append(child);
}
function render(predictions) {
  const cards = document.createElement('div');
  cards.className = 'cards';
  const flags = [], below = [];
  for (const [key,name,input] of models) {
    const card = document.createElement('article');
    const heading = document.createElement('h3');
    heading.textContent = name;
    const info = document.createElement('button');
    info.className = 'info';
    info.type = 'button';
    info.textContent = 'ⓘ';
    info.setAttribute('aria-label','About '+name);
    const tip = document.createElement('span');
    tip.id = 'about-'+key;
    tip.className = 'model-tip';
    tip.textContent = input;
    info.setAttribute('aria-controls',tip.id);
    function explain(open) {
      tip.hidden = !open;
      info.setAttribute('aria-expanded',String(open));
    }
    let pinned = false;
    explain(false);
    heading.onmouseenter = () => explain(true);
    heading.onmouseleave = () => { if (!pinned) explain(false); };
    info.onfocus = () => explain(true);
    info.onclick = () => { pinned = !pinned; explain(pinned); };
    info.onblur = () => { pinned = false; explain(false); };
    heading.onkeydown = event => {
      if (event.key === 'Escape') { pinned = false; explain(false); }
    };
    heading.append(info,tip);
    card.append(heading);
    const value = predictions[key];
    if (value) {
      const estimate = document.createElement('p');
      estimate.className = 'estimate';
      line(estimate,'strong',(100*value.recalibrated).toFixed(1)+'%');
      estimate.append(' estimated chance this lesion is malignant or premalignant.');
      card.append(estimate);
      line(card,'p',(value.flagged?'At or above':'Below')+' study threshold ('+(100*value.threshold_recalibrated).toFixed(2)+'%).');
      (value.flagged?flags:below).push(name);
      if (key === 'cnn') {
        const heading = document.createElement('h4');
        heading.textContent = 'CNN Grad-CAM';
        card.append(heading);
        if (value.gradcam_png) {
          const overlay = document.createElement('img');
          overlay.src = 'data:image/png;base64,' + value.gradcam_png;
          overlay.alt = 'Grad-CAM overlay showing regions contributing positively to the CNN score';
          overlay.style.cssText = 'display:block;max-width:100%;height:auto;border-radius:8px;';
          card.append(overlay);
          line(card,'p','Warm regions contributed positively to the CNN score. Colours are relative to this image, not cancer probability or lesion boundaries. This is not a diagnostic explanation.');
        } else {
          line(card,'p',value.gradcam_error || 'Grad-CAM unavailable.');
        }
      }
    } else { line(card,'p','Case details unavailable. Enter age, sex or body site to include this model.'); }
    cards.append(card);
  }
  $('results').replaceChildren(cards);
  const summary = [];
  if(flags.length) summary.push('Flagged: '+flags.join(', ')+'.');
  if(below.length) summary.push('Below threshold: '+below.join(', ')+'.');
  line($('results'),'p',summary.join(' '));
}
$('analyze').onclick = async () => {
  const ticket = revision;
  busy = true; update(); $('results').textContent = 'Analyzing image…';
  try {
    const response = await fetch('/predict',{method:'POST',body:selected,headers:{
      'X-Case-Age':$('age').value,'X-Case-Sex':$('sex').value,'X-Case-Site':$('site').value
    }});
    const data = await response.json();
    if(!response.ok) throw Error(data.error);
    if(revision === ticket) render(data);
  } catch(error) { if(revision === ticket) $('results').textContent=error.message || 'Unable to score this image.'; }
  finally { if(revision === ticket) {busy=false;update();} }
};
fetch('/status').then(response=>response.json()).then(data=>{
  ready=data.available; $('status').textContent=data.message || '';update();
}).catch(()=>{$('status').textContent='Scoring service unavailable.';});
