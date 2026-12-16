// The screenshot carousel. Without this script it is still a strip you scroll sideways, one screenshot at a
// time, each with its caption under it (site.css, scroll-snap). This shows the current screenshot's caption on
// one slip under the strip, with the controls on it, and keeps them in step with the scrolling.
(function () {
  Array.prototype.forEach.call(document.querySelectorAll('[data-carousel]'), function (root) {
    var track = root.querySelector('.carousel__track');
    var slides = Array.prototype.slice.call(root.querySelectorAll('.carousel__slide'));
    var bar = root.querySelector('.carousel__bar');
    var caption = root.querySelector('.carousel__caption');
    var count = root.querySelector('.carousel__count');
    var dots = root.querySelector('.carousel__dots');
    if (!track || slides.length < 2 || !bar) return;

    var buttons = slides.map(function (slide, i) {
      var dot = document.createElement('button');
      dot.type = 'button';
      dot.className = 'carousel__dot';
      dot.textContent = i + 1;
      dot.setAttribute('aria-label', 'Screenshot ' + (i + 1) + ' of ' + slides.length);
      dot.addEventListener('click', function () { go(i); });
      dots.appendChild(dot);
      return dot;
    });
    bar.hidden = false;
    root.classList.add('carousel--live');

    var shown = -1;
    function current() {
      return Math.max(0, Math.min(slides.length - 1, Math.round(track.scrollLeft / track.clientWidth)));
    }
    function go(i) {
      i = (i + slides.length) % slides.length; // past the last is the first again
      track.scrollTo({ left: i * track.clientWidth, behavior: 'smooth' });
    }
    function mark() {
      var at = current();
      if (at === shown) return;
      shown = at;
      caption.innerHTML = slides[at].querySelector('figcaption').innerHTML;
      count.textContent = (at + 1) + ' / ' + slides.length;
      buttons.forEach(function (dot, i) {
        if (i === at) dot.setAttribute('aria-current', 'true'); else dot.removeAttribute('aria-current');
      });
    }

    root.querySelector('.carousel__prev').addEventListener('click', function () { go(current() - 1); });
    root.querySelector('.carousel__next').addEventListener('click', function () { go(current() + 1); });
    track.addEventListener('keydown', function (e) {
      if (e.key === 'ArrowRight') { e.preventDefault(); go(current() + 1); }
      if (e.key === 'ArrowLeft') { e.preventDefault(); go(current() - 1); }
    });
    track.addEventListener('scroll', function () { window.requestAnimationFrame(mark); }, { passive: true });
    mark();
  });
})();
