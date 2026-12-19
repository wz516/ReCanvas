const $ = selector => document.querySelector(selector);
const samples = [...document.querySelectorAll('.samples button')];
const chapters = [...document.querySelectorAll('.chapters button')];
const video = $('video');
const split = $('#split');
const texts = [...document.querySelectorAll('[data-en]')];
for (const item of texts) item.dataset.zh = item.textContent;

function language(code) {
  const en = code === 'en';
  document.documentElement.lang = en ? 'en' : 'zh-CN';
  document.title = en ? 'ReCanvas — Offline manga and illustration restoration' : '拾绘 ReCanvas — 离线插画与漫画修复';
  for (const item of texts) item.textContent = item.dataset[code];
  $('#manual').href = 'https://github.com/wz516/ReCanvas/blob/main/README_RESTORE' + (en ? '.en' : '') + '.md';
  split.setAttribute('aria-label', en ? 'Before and after comparison' : '左右拖动查看修复前后');
}
const url = new URL(location.href);
let initial = url.searchParams.get('lang');
try { initial ||= localStorage.getItem('lang'); } catch {}
language(initial === 'en' || initial !== 'zh' && !navigator.language.startsWith('zh') ? 'en' : 'zh');
$('#lang').onclick = () => {
  const code = document.documentElement.lang === 'en' ? 'zh' : 'en';
  language(code);
  try { localStorage.setItem('lang', code); } catch {}
  const next = new URL(location.href);
  next.searchParams.set('lang',code);
  history.replaceState(null,'',next);
};

function compare() {
  $('#scene').style.setProperty('--split', split.value + '%');
  $('.before').hidden = split.value < 20;
  $('.after').hidden = split.value > 80;
}
split.oninput = compare;
compare();
samples.forEach((button,i) => button.onclick = () => {
  samples.forEach(el => el.setAttribute('aria-pressed', String(el === button)));
  $('#input').src = i ? 'demo-source.png' : 'before.webp';
  $('#out').src = i ? 'demo-result.png' : 'after.webp';
  $('#sample').href = i ? 'demo-source.png' : 'seaside.png';
  $('#sample').download = i ? 'Sunset.png' : 'Seaside.png';
  split.value = i ? 70 : 50;
  compare();
});
async function playAt(seconds) {
  video.currentTime = seconds;
  try { await video.play(); } catch { video.focus(); }
}
$('.watch').onclick = () => playAt(0);
chapters.forEach(button => button.onclick = () => playAt(Number(button.dataset.time)));
video.ontimeupdate = () => chapters.forEach((button,i) => {
  button.classList.toggle('active',video.currentTime >= Number(button.dataset.time) &&
    (!chapters[i+1] || video.currentTime < Number(chapters[i+1].dataset.time)));
});
