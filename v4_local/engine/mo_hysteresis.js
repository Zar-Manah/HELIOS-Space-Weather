/* MO-Net Schmitt decoder - single source of truth for Python and browser.

   Rule (identical to v4_08_train_mo._states):
     * enter after three consecutive raw scores >= enter, with no time gap
       longer than gapMs between any of the three samples;
     * stay active while the current raw score remains >= stay;
     * drop out as soon as raw < stay, and reset after a data gap > gapMs.

   The old v5 "3x>=enter OR 2x>=stay" expression was stateless: the stay
   branch could OPEN a new episode (and with enter==stay it collapsed to a
   two-sample rule).  This file implements a real Schmitt trigger with memory.
   Episodes must be decoded with minRun=1: an active tick is a live alert.
*/
function moSchmittStates(raws, times, enter, stay, gapMs) {
  var n = raws ? raws.length : 0;
  var st = new Array(n);
  var active = false;
  var gap = (Number.isFinite(gapMs) && gapMs > 0) ? gapMs : 15 * 60000;
  for (var i = 0; i < n; i++) {
    var t = times ? times[i] : NaN;
    var r = raws[i];
    if (i > 0) {
      var prev = times ? times[i - 1] : NaN;
      if (!(Number.isFinite(t) && Number.isFinite(prev)) || (t - prev) > gap || t < prev) {
        active = false;
      }
    }
    if (!Number.isFinite(r)) {
      active = false;
      st[i] = false;
      continue;
    }
    if (active) {
      if (r < stay) active = false;
    } else if (i >= 2) {
      var prev = times ? times[i - 1] : NaN;
      var t2 = times ? times[i - 2] : NaN;
      // Strictly increasing triple: a backwards jump must never complete an
      // episode (audit v5.2, backwards_time).  `t >= prev >= t2` is not enough.
      var ordered = Number.isFinite(t) && Number.isFinite(prev) && Number.isFinite(t2)
        && t > prev && prev > t2;
      var okGap = ordered && (t - t2) <= gap;
      if (okGap && r >= enter && raws[i - 1] >= enter && raws[i - 2] >= enter) {
        active = true;
      }
    }
    st[i] = active;
  }
  return st;
}

function moSchmittActive(raws, times, enter, stay, gapMs) {
  var st = moSchmittStates(raws, times, enter, stay, gapMs);
  return st.length ? st[st.length - 1] === true : false;
}
