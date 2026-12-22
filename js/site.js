// Swivel public page: galleries, carousel and video loading.
// Every gallery video starts with preload="none" and no autoplay, so opening the page fetches only posters.
// A slide loads when its gallery comes within half a screen of the viewport, nearest first and at most two
// slides at a time, and its videos start together from the first frame once all of them have buffered.
// Hovering or touching a thumbnail (or a carousel arrow) loads that slide ahead of the click, and the next
// slide of a visible gallery loads in the background. The hover overlays (cubes drawn over a result) load
// after the videos they sit on. Galleries that leave the screen pause.
(function () {
  'use strict';
  var MAX_LOADING = 2, READY_TIMEOUT = 4000, NO_PRELOAD_AFTER = 800;
  var saveData = !!(navigator.connection && navigator.connection.saveData);
  var slice = function (x) { return Array.prototype.slice.call(x); };

  // ---------------------------------------------------------------- units: one per slide
  var units = new Map();   // slide element -> {base, ov, state, want, fresh}
  slice(document.querySelectorAll('.slide')).forEach(function (s) {
    var vids = slice(s.querySelectorAll('video'));
    if (!vids.length) return;
    var u = { el: s, base: vids.filter(function (v) { return !v.classList.contains('ov'); }),
              ov: vids.filter(function (v) { return v.classList.contains('ov'); }), state: 0, want: false, fresh: true };
    units.set(s, u);
    if (u.base.length > 1) {   // keep the row in step with its first video
      var lead = u.base[0];
      lead.addEventListener('timeupdate', function () {
        if (!u.want) return;
        u.base.forEach(function (v) { if (v !== lead && !v.paused && Math.abs(v.currentTime - lead.currentTime) > 0.15) v.currentTime = lead.currentTime; });
      });
    }
  });
  // state: 0 idle, 1 queued, 2 loading, 3 ready

  var queue = [], loading = 0;
  function posters(u) { slice(u.el.querySelectorAll('video[data-poster]')).forEach(function (v) { v.poster = v.dataset.poster; v.removeAttribute('data-poster'); }); }
  function request(u, urgent) {
    if (!u) return;
    if (u.state === 1 && urgent) { queue.splice(queue.indexOf(u), 1); queue.unshift(u); }
    if (u.state === 0) { u.state = 1; posters(u); if (urgent) queue.unshift(u); else queue.push(u); }
    pump();
  }
  function pump() { while (loading < MAX_LOADING && queue.length) start(queue.shift()); }
  // a failed download is fetched again, at most three times; returns false once it has given up
  function retry(v) {
    if (v.dataset.waiting) return true;
    var n = +(v.dataset.tries || 0) + 1;
    if (n > 3) return false;
    v.dataset.tries = n; v.dataset.waiting = 1;
    setTimeout(function () { delete v.dataset.waiting; v.src = v.getAttribute('src').split('?')[0] + '?r=' + n; v.load(); }, 500 * n);
    return true;
  }
  function start(u) {
    u.state = 2; loading++;
    var done = false;
    function finish() {
      if (done) return;
      done = true; u.state = 3; loading--;
      u.ov.forEach(function (v) { v.preload = 'auto'; v.load(); });   // overlays after the videos they sit on
      if (u.want) play(u);
      pump();
    }
    function check() { if (u.base.every(function (v) { return v.readyState >= 3 || (v.error && !retry(v)); })) finish(); }
    u.base.forEach(function (v) {
      v.addEventListener('canplay', function () { if (done && u.want && v.paused) play(u); });   // arrived late, e.g. after a retry
      v.addEventListener('canplay', check); v.addEventListener('canplaythrough', check); v.addEventListener('error', check);
      v.preload = 'auto'; v.load();
    });
    // a browser that only buffers on play() (iOS) shows no progress at all: start right away there
    setTimeout(function () { if (u.base.every(function (v) { return v.readyState === 0 && v.networkState !== 2; })) finish(); }, NO_PRELOAD_AFTER);
    setTimeout(finish, READY_TIMEOUT);   // never hold a slide back on one slow file
    check();
  }
  function play(u) {
    if (!u) return;
    u.want = true;
    if (u.state < 3) { request(u, true); return; }   // plays when loaded
    if (u.fresh) { u.base.forEach(function (v) { v.currentTime = 0; }); u.fresh = false; }
    u.base.forEach(function (v) { v.play().catch(function () {}); });
  }
  function pause(u) {
    if (!u) return;
    u.want = false;
    u.base.concat(u.ov).forEach(function (v) { v.pause(); });
  }

  // ---------------------------------------------------------------- the demo at the top: no controls, plays while on screen, click to pause
  slice(document.querySelectorAll('video.demo')).forEach(function (v) {
    var held = false;
    v.addEventListener('click', function () { held = !v.paused; if (held) v.pause(); else v.play().catch(function () {}); });
    new IntersectionObserver(function (es) {
      if (!es[es.length - 1].isIntersecting) v.pause(); else if (!held) v.play().catch(function () {});
    }, { threshold: 0.2 }).observe(v);
  });

  // ---------------------------------------------------------------- galleries and the carousel
  var boxes = [];   // {box, slides, cur}
  function select(g, i) {
    i = (i + g.slides.length) % g.slides.length;
    g.slides.forEach(function (s, k) {
      var on = k === i;
      if (on === s.classList.contains('active')) return;
      s.classList.toggle('active', on);
      var u = units.get(s);
      if (!u) return;
      if (on) { u.fresh = true; if (g.visible) play(u); } else pause(u);
    });
    g.cur = i;
    if (g.visible && !saveData) request(units.get(g.slides[(i + 1) % g.slides.length]), false);
    return i;
  }
  function ahead(g, i) { request(units.get(g.slides[(i + g.slides.length) % g.slides.length]), true); }

  slice(document.querySelectorAll('.thumbs[data-gallery]')).forEach(function (bar) {
    var box = document.getElementById(bar.dataset.gallery), btns = slice(bar.querySelectorAll('.thumb'));
    var g = { box: box, slides: slice(box.querySelectorAll('.slide')), cur: 0, visible: false };
    boxes.push(g);
    btns.forEach(function (b) {
      var i = +b.dataset.i;
      ['pointerenter', 'focus'].forEach(function (ev) { b.addEventListener(ev, function () { ahead(g, i); }); });
      b.addEventListener('touchstart', function () { ahead(g, i); }, { passive: true });
      b.addEventListener('click', function () { select(g, i); btns.forEach(function (x) { x.classList.toggle('active', x === b); }); });
    });
  });
  slice(document.querySelectorAll('.carousel')).forEach(function (c) {
    var box = c.querySelector('.slides'), dots = slice(document.querySelectorAll('.dots[data-carousel="' + c.id + '"] .dot'));
    var g = { box: box, slides: slice(box.querySelectorAll('.slide')), cur: 0, visible: false };
    boxes.push(g);
    function go(i) { i = select(g, i); dots.forEach(function (d, k) { d.classList.toggle('active', k === i); }); }
    var prev = c.querySelector('.arrow.prev'), next = c.querySelector('.arrow.next');
    prev.addEventListener('click', function () { go(g.cur - 1); });
    next.addEventListener('click', function () { go(g.cur + 1); });
    prev.addEventListener('pointerenter', function () { ahead(g, g.cur - 1); });
    next.addEventListener('pointerenter', function () { ahead(g, g.cur + 1); });
    dots.forEach(function (d) {
      d.addEventListener('pointerenter', function () { ahead(g, +d.dataset.i); });
      d.addEventListener('click', function () { go(+d.dataset.i); });
    });
  });

  // ---------------------------------------------------------------- hover overlays follow the video under them
  slice(document.querySelectorAll('.ovwrap')).forEach(function (w) {
    var base = w.querySelector('video:not(.ov)'), ov = w.querySelector('video.ov');
    if (!base || !ov) return;
    base.addEventListener('timeupdate', function () {
      if (ov.readyState < 2) return;
      if (Math.abs(ov.currentTime - base.currentTime) > 0.1) ov.currentTime = base.currentTime;
      if (ov.paused && !base.paused) ov.play().catch(function () {});
    });
    base.addEventListener('pause', function () { ov.pause(); });
  });

  // ---------------------------------------------------------------- load and play what is on screen
  var byBox = new Map(boxes.map(function (g) { return [g.box, g]; }));
  var io = new IntersectionObserver(function (es) {
    var shown = [];
    es.forEach(function (e) {   // entries arrive in page order: queue in that order so the top loads first
      var g = byBox.get(e.target), u = units.get(g.slides[g.cur]);
      g.visible = e.isIntersecting;
      if (!u) return;
      if (g.visible) { u.want = true; if (u.state === 3) play(u); else request(u, false); shown.push(g); }
      else pause(u);
    });
    // the slides on screen first, then the next slide of each of those galleries
    if (!saveData) shown.forEach(function (g) { request(units.get(g.slides[(g.cur + 1) % g.slides.length]), false); });
  }, { rootMargin: '50% 0px' });
  boxes.forEach(function (g) {
    g.cur = Math.max(0, g.slides.findIndex(function (s) { return s.classList.contains('active'); }));
    io.observe(g.box);
  });
})();
