// The screenshot carousel. Without this script it is still a strip you scroll sideways, one screenshot at a
// time (site.css, scroll-snap); this adds the arrows and the dots, and keeps them in step with the scrolling.
(function () {
  Array.prototype.forEach.call(document.querySelectorAll('[data-carousel]'), function (root) {
    var track = root.querySelector('.carousel__track');
    var slides = Array.prototype.slice.call(root.querySelectorAll('.carousel__slide'));
    var nav = root.querySelector('.carousel__nav');
    var dots = root.querySelector('.carousel__dots');
    if (!track || slides.length < 2 || !nav) return;

    var buttons = slides.map(function (slide, i) {
      var dot = document.createElement('button');
      dot.type = 'button';
      dot.className = 'carousel__dot';
      dot.setAttribute('aria-label', 'Screenshot ' + (i + 1) + ' of ' + slides.length);
      dot.addEventListener('click', function () { go(i); });
      dots.appendChild(dot);
      return dot;
    });
    nav.hidden = false;

    function current() {
      return Math.max(0, Math.min(slides.length - 1, Math.round(track.scrollLeft / track.clientWidth)));
    }
    function go(i) {
      i = (i + slides.length) % slides.length; // past the last is the first again
      track.scrollTo({ left: i * track.clientWidth, behavior: 'smooth' });
    }
    function mark() {
      var at = current();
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
