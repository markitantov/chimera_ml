function createStudioGallery({shell, motion, reducedMotion}) {
  const galleryAnimations = new WeakMap();
  reducedMotion.addEventListener('change', () => {
    if (reducedMotion.matches) galleryAnimations.get(shell.querySelector('.studio-gallery-motion'))?.onfinish();
  });
  shell.addEventListener('click', event => {
    const summary = event.target.closest('.studio-gallery > summary');
    if (summary) {
      const gallery = summary.parentElement;
      const reveal = summary.nextElementSibling;
      const clip = reveal.firstElementChild;
      const running = galleryAnimations.get(reveal);
      if (reducedMotion.matches) {
        running?.onfinish();
        return;
      }

      event.preventDefault();
      // Opacity tracks the eased fraction shared by all three properties.
      const fraction = running ? Number(getComputedStyle(reveal).opacity) : Number(gallery.open);
      const opening = running ? clip.inert : !gallery.open;
      if (running) {
        running.onfinish = null;
        running.cancel();
      }

      gallery.open = true;
      gallery.toggleAttribute('data-closing', !opening);
      clip.inert = !opening;
      const animation = reveal.animate(
        [{gridTemplateRows: fraction + 'fr', opacity: fraction, transform: 'translateY(' + (-4 * (1 - fraction)) + 'px)'},
         opening ? {gridTemplateRows: '1fr', opacity: 1, transform: 'translateY(0)'} :
           {gridTemplateRows: '0fr', opacity: 0, transform: 'translateY(-4px)'}],
        {duration: parseFloat(motion.getPropertyValue('--studio-motion-duration')),
          easing: motion.getPropertyValue('--studio-motion-curve').trim(), fill: 'both'}
      );
      galleryAnimations.set(reveal, animation);
      animation.onfinish = () => {
        gallery.open = !clip.inert;
        gallery.removeAttribute('data-closing');
        clip.inert = false;
        galleryAnimations.delete(reveal);
        animation.onfinish = null;
        animation.cancel();
      };
    }
  });
}
