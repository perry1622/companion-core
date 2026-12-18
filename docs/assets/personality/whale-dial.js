/* Frame 1: the filled portion of the same whale grows from left to right.
   Keep the original personality IDs (and therefore feedback timing) independent of the artwork. */
(function (root) {
  "use strict";

  function attach({ element, personalities, current, commit }) {
    const levels = [...personalities].reverse(); // 左端理性、右端热情
    const label = element.querySelector('.dial-name');
    // Stack the five local SVGs so filling and draining never flashes a blank image.
    const motion = window.matchMedia('(prefers-reduced-motion: reduce)');
    const fullSrc = () => motion.matches ? 'assets/personality/enthusiastic-still.png' : 'assets/personality/enthusiastic.svg';
    const logos = levels.map(p => {
      const img = new Image();
      img.src = p.id === 'enthusiastic' ? fullSrc() : `assets/personality/${p.id}.svg`;
      img.alt = '';
      img.draggable = false;
      return img;
    });
    element.querySelector('.dial-whale').replaceChildren(...logos);
    motion.addEventListener('change', () => {
      logos[levels.findIndex(p => p.id === 'enthusiastic')].src = fullSrc();
    });
    const rail = element.querySelector('.dial-rail');
    const thumb = element.querySelector('.dial-thumb');
    const last = levels.length - 1;
    const clamp = value => Math.min(last, Math.max(0, value));
    const index = () => levels.findIndex(p => p.id === current().id);
    let drag = null;
    let timer;
    let displayed = -1;
    element.setAttribute('aria-valuemax', levels.length);

    // The thumb follows the finger continuously. The personality only changes at a detent.
    function paint(i, position = i) {
      rail.style.setProperty('--fraction', position / last);
      if (i === displayed) return;
      displayed = i;
      const p = levels[i];
      element.dataset.personality = p.id;
      element.setAttribute('aria-valuenow', i + 1);
      element.setAttribute('aria-valuetext', `${p.name}，${p.rhythm}`);
      label.textContent = p.name;
      logos.forEach((logo, n) => logo.classList.toggle('charged', n <= i));
    }
    function hide() {
      clearTimeout(timer);
      element.classList.remove('revealed');
    }
    function reveal(ms = 3000) {
      clearTimeout(timer);
      element.classList.add('revealed');
      if (!drag) timer = setTimeout(hide, ms);
    }
    function choose(i) {
      if (i !== index() && element.getAttribute('aria-disabled') !== 'true') commit(levels[i]);
      paint(index());
      reveal();
    }
    function move(e) {
      if (!drag || e.pointerId !== drag.id) return;
      const dx = e.clientX - drag.x;
      if (!drag.rail && Math.abs(dx) < 6 && !drag.moved) return;
      drag.moved = true;
      // Near the right edge one swipe must still be able to reach full charge.
      const step = dx > 0 ? drag.right : drag.left;
      const position = clamp(drag.rail ? (e.clientX - drag.origin) / drag.step : drag.start + dx / step);
      // Small dead band at a boundary prevents a shaking finger from flipping the label.
      const next = Math.abs(position - displayed) >= 0.56 ? Math.round(position) : displayed;
      paint(next, position);
    }
    function finish(e, cancelled) {
      if (!drag || (e && e.pointerId !== drag.id)) return;
      if (!cancelled) move(e);
      const { id, moved } = drag;
      drag = null;
      element.classList.remove('scrubbing');
      if (element.hasPointerCapture(id)) element.releasePointerCapture(id);
      if (cancelled) { paint(index()); hide(); }
      else if (moved) choose(displayed);
      else reveal();
    }
    function cancel() { finish(null, true); hide(); }
    element.addEventListener('pointerdown', e => {
      if (drag || !e.isPrimary || e.button !== 0) return;
      if (element.getAttribute('aria-disabled') === 'true') { reveal(); return; }
      const start = index();
      const stride = (room, steps) => Math.min(30, Math.max(10, (room - 5) / Math.max(1, steps)));
      drag = { id: e.pointerId, x: e.clientX, start, moved: false,
        right: stride(innerWidth - e.clientX, levels.length - 1 - start), left: stride(e.clientX, start) };
      if (rail.contains(e.target)) {
        const box = rail.getBoundingClientRect();
        const radius = thumb.offsetWidth / 2;
        drag.rail = true;
        drag.step = (box.width - 2 * radius) / last;
        // Keep the offset if the user grabbed the thumb off-centre. Tapping the track jumps to it.
        const center = box.left + radius + start * drag.step;
        drag.origin = box.left + radius + (Math.abs(center - e.clientX) <= radius ? e.clientX - center : 0);
      }
      element.setPointerCapture(e.pointerId);
      element.classList.add('scrubbing');
      if (drag.rail) move(e);
      reveal();
    });
    element.addEventListener('pointermove', move);
    rail.addEventListener('pointerenter', () => { if (!drag) reveal(); });
    element.addEventListener('pointerup', e => finish(e, false));
    for (const event of ['pointercancel', 'lostpointercapture']) {
      element.addEventListener(event, e => finish(e, true));
    }
    element.addEventListener('contextmenu', e => e.preventDefault());
    element.addEventListener('click', e => { if (e.detail === 0) reveal(); });
    element.addEventListener('keydown', e => {
      if (e.key === 'Escape') { cancel(); return; }
      if (drag) return;
      if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); reveal(); return; }
      const i = index();
      const next = { ArrowRight: i + 1, ArrowUp: i + 1, ArrowLeft: i - 1,
        ArrowDown: i - 1, Home: 0, End: levels.length - 1 }[e.key];
      if (next === undefined) return;
      e.preventDefault();
      choose(clamp(next));
    });
    document.addEventListener('pointerdown', e => { if (!drag && !element.contains(e.target)) hide(); });
    window.addEventListener('blur', cancel);
    element.addEventListener('blur', () => { if (!drag) hide(); });
    paint(index());
    return {
      reveal,
      setBusy(busy) {
        if (busy) cancel();
        element.setAttribute('aria-disabled', String(busy));
      }
    };
  }
  root.MomoDial = { attach };
})(window);
