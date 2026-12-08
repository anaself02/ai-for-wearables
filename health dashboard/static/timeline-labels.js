/* Days timeline: place the session-band labels so none overlaps another.
   Each label starts at the left edge of its band. If it would overlap the
   previous label on the same row it moves up a row (3 rows at most, stacked
   above the chart; row 0 is the one next to the chart). A band too narrow for
   its name, even alone, shows its short code; the full name and the start-end
   time stay in the title. A hairline runs from each label down to the left
   edge of its band. No libraries; colours come from CSS tokens. */
(function () {
  var ROWS = 3, ROW_H = 16, GAP = 6;

  function layout(box) {
    var labels = Array.prototype.slice.call(box.querySelectorAll('.tl-band-label'));
    Array.prototype.forEach.call(box.querySelectorAll('.tl-tick'), function (t) { t.remove(); });
    var width = box.clientWidth;
    if (!labels.length || !width) { return; }
    box.classList.add('tl-bands-js');

    var items = labels.map(function (el) {
      var band = parseFloat(el.style.left) / 100 * width;
      var bandW = parseFloat(el.style.width) / 100 * width;
      el.style.width = 'auto';
      el.textContent = el.dataset.full;
      var full = el.offsetWidth;
      el.textContent = el.dataset.code;
      var code = el.offsetWidth;
      return { el: el, x: band, full: full, code: code, narrow: full > bandW };
    }).sort(function (a, b) { return a.x - b.x; });

    var placed = [];   // {row, x0, x1, tick}
    function fits(row, x0, x1, tick) {
      return placed.every(function (p) {
        if (p.row === row && x0 < p.x1 + GAP && x1 > p.x0 - GAP) { return false; }
        // a lower row's text must not sit on this label's hairline
        if (p.row < row && tick >= p.x0 && tick < p.x1) { return false; }
        return true;
      });
    }
    function place(it, useCode) {
      var w = useCode ? it.code : it.full;
      var x0 = Math.max(0, Math.min(it.x, width - w));
      for (var r = 0; r < ROWS; r++) {
        if (fits(r, x0, x0 + w, it.x)) { return { row: r, x0: x0, x1: x0 + w, code: useCode }; }
      }
      return null;
    }
    var used = 1;
    items.forEach(function (it) {
      var spot = (!it.narrow && place(it, false)) || place(it, true);
      if (!spot) {   // crowded beyond 3 rows: last row, code, accepted overlap
        var w = it.code, x0 = Math.max(0, Math.min(it.x, width - w));
        spot = { row: ROWS - 1, x0: x0, x1: x0 + w, code: true };
      }
      it.spot = spot;
      spot.tick = it.x;
      placed.push(spot);
      used = Math.max(used, spot.row + 1);
    });

    box.style.height = used * ROW_H + 'px';
    items.forEach(function (it) {
      var s = it.spot, top = (used - 1 - s.row) * ROW_H;
      it.el.textContent = s.code ? it.el.dataset.code : it.el.dataset.full;
      it.el.style.left = s.x0 + 'px';
      it.el.style.width = 'auto';
      it.el.style.top = top + 'px';
      var tick = document.createElement('span');
      tick.className = 'tl-tick';
      tick.style.left = it.x + 'px';
      tick.style.top = (top + 12) + 'px';
      tick.style.height = (used * ROW_H - top - 12) + 'px';
      box.appendChild(tick);
    });
  }

  // Positions are re-derived from the server's percentages on every pass.
  function init() {
    var boxes = document.querySelectorAll('[data-tl-bands]');
    Array.prototype.forEach.call(boxes, function (box) {
      var saved = Array.prototype.map.call(box.querySelectorAll('.tl-band-label'), function (el) {
        return { left: el.style.left, width: el.style.width };
      });
      var lastW = -1;
      function run() {
        if (box.clientWidth === lastW) { return; }
        lastW = box.clientWidth;
        Array.prototype.forEach.call(box.querySelectorAll('.tl-band-label'), function (el, i) {
          el.style.left = saved[i].left; el.style.width = saved[i].width; el.style.top = '';
        });
        layout(box);
      }
      run();
      if (window.ResizeObserver) { new ResizeObserver(run).observe(box.parentNode); }
      else { window.addEventListener('resize', run); }
    });
  }
  if (document.readyState === 'loading') { document.addEventListener('DOMContentLoaded', init); }
  else { init(); }
})();
