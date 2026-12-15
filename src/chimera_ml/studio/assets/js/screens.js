function createStudioScreens({shell, stage, state, motion, reducedMotion, number, t}) {
  const overviewScreen = shell.querySelector('#studio-screen-overview');
  const analysisScreen = shell.querySelector('#studio-screen-analysis');
  const videoColumn = overviewScreen.querySelector('.studio-video-column');
  overviewScreen.tabIndex = analysisScreen.tabIndex = -1;
  stage.dataset.screen = 'overview';
  analysisScreen.inert = true;
  const updateSummary = () => {
    const chip = shell.querySelector('.studio-analysis-summary');
    const results = [...overviewScreen.querySelectorAll('[data-studio-summary-value]')];
    const labelClassifications = results.filter(element => element.matches('.studio-result-label')).length > 1;
    const values = results.map(element => {
      const value = element.textContent.trim();
      return labelClassifications && element.matches('.studio-result-label')
        ? element.closest('article').querySelector('h3').textContent + ' ' + value
        : value;
    });
    const hasResults = values.length > 0;
    if (hasResults) {
      const duration = state.video?.duration;
      const fps = state.data?.waveform.fps;
      const media = [];
      if (Number.isFinite(duration) && duration > 0) media.push(number(duration) + ' ' + t('unit.s'));

      if (Number.isFinite(fps) && fps > 0) media.push(number(fps) + ' ' + t('unit.fps'));

      if (media.length) values.push(media.join(', '));
    }

    if (chip.children.length !== values.length || values.some((value, index) => chip.children[index].textContent !== value)) {
      chip.replaceChildren(...values.map(value => {
        const part = document.createElement('span');
        part.textContent = value;
        return part;
      }));
    }

    chip.hidden = !hasResults;
  };
  const showScreen = toAnalysis => {
    const target = toAnalysis ? analysisScreen : overviewScreen;
    target.inert = false;
    const control = target.querySelector('[data-studio-section]');
    (control?.getClientRects().length ? control : target).focus({preventScroll: true});
    overviewScreen.inert = toAnalysis;
    analysisScreen.inert = !toAnalysis;
    stage.dataset.screen = toAnalysis ? 'analysis' : 'overview';
  };
  const updateResults = (host, data) => {
    const hasResults = host.hasAttribute('data-studio-results-ready') &&
      Boolean(overviewScreen.querySelector('[data-studio-final-results]') ||
        data.predictions.length || data.xai.length || data.texts?.length);
    if (hasResults !== (overviewScreen.dataset.results === 'true')) {
      const before = videoColumn.getBoundingClientRect();
      state.overviewMotion?.cancel();
      overviewScreen.dataset.results = String(hasResults);
      if (!reducedMotion.matches) {
        const after = videoColumn.getBoundingClientRect();
        state.overviewMotion = videoColumn.animate(
          [{transform: 'translate(' + (before.x - after.x) + 'px, ' + (before.y - after.y) + 'px)'}, {transform: 'none'}],
          {duration: parseFloat(motion.getPropertyValue('--studio-motion-duration')),
            easing: motion.getPropertyValue('--studio-motion-curve').trim()}
        );
      }

      if (!hasResults && stage.dataset.screen === 'analysis') showScreen(false);
    }
  };
  shell.addEventListener('click', event => {
    const button = event.target.closest('[data-studio-section]');
    if (!button) return;

    const toAnalysis = button.dataset.studioSection === 'analysis';
    if (!toAnalysis || overviewScreen.dataset.results === 'true') showScreen(toAnalysis);
  });
  return {updateSummary, updateResults};
}
