// Letter guide: the moving-letter videos play while they are on screen, and each has its own Play/Pause button.
// With "reduce motion" switched on in the system, they wait for the visitor to press Play.
const reduce = matchMedia('(prefers-reduced-motion: reduce)').matches;
const cards = [...document.querySelectorAll('.letter--video')];
const setBtn = (btn, playing) => { btn.textContent = playing ? 'Pause' : 'Play'; btn.setAttribute('aria-pressed', String(playing)); };

for (const card of cards) {
  const video = card.querySelector('video'), btn = card.querySelector('.letter__play');
  card.userPaused = reduce;
  const toggle = () => {
    if (video.paused) { card.userPaused = false; video.play().catch(() => {}); } else { card.userPaused = true; video.pause(); }
  };
  btn.addEventListener('click', (e) => { e.stopPropagation(); toggle(); });
  video.addEventListener('click', toggle);
  video.addEventListener('play', () => setBtn(btn, true));
  video.addEventListener('pause', () => setBtn(btn, false));
}

// only what is on screen plays
const io = new IntersectionObserver((entries) => entries.forEach((en) => {
  const video = en.target.querySelector('video');
  if (en.isIntersecting && !en.target.userPaused) video.play().catch(() => {});
  else if (!en.isIntersecting) video.pause();
}), { threshold: 0.4 });
cards.forEach((c) => io.observe(c));
