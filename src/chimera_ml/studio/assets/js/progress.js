function createStudioProgress({shell, stage, reducedMotion, t, display}) {
  const progressBar = document.createElement('div');
  progressBar.className = 'studio-inference-progress';
  progressBar.hidden = true;
  progressBar.setAttribute('role', 'progressbar');
  progressBar.setAttribute('aria-valuemin', '0');
  stage.append(progressBar);
  const configSteps = JSON.parse(shell.querySelector('[data-config-steps]').dataset.configSteps);
  // Gradio's CSS scoper drops @supports blocks.
  const textClip = CSS.supports('background-clip', 'text') || CSS.supports('-webkit-background-clip', 'text');
  let progressKey, rotation, currentStep, progressRevision;
  const seenSteps = new Set();
  const renderProgress = (advance = false) => {
    const status = shell.querySelector('[data-progress-revision]');
    const current = shell.querySelector('[data-selection-revision]')?.dataset.selectionRevision;
    const valid = status && status.dataset.progressRevision === current;
    const step = valid && status.querySelector('[data-active-steps]');
    const active = step ? JSON.parse(step.dataset.activeSteps) : [];
    const key = valid ? JSON.stringify([current, active]) : '';
    if (!valid || current !== progressRevision) seenSteps.clear();
    progressRevision = valid ? current : undefined;
    if (key !== progressKey) {
      clearInterval(rotation);
      advance = false;
      if (!active.includes(currentStep)) currentStep = active[0];
      progressKey = key;
      if (active.length > 1) rotation = setInterval(() => renderProgress(true), 2000);
    }

    progressBar.hidden = !valid;
    if (status && !valid) {
      status.dataset.phase = 'previous_run';
      const label = status.querySelector('[data-i18n]');
      label.dataset.i18n = 'status.previous_run_active';
      if (label.textContent !== t(label.dataset.i18n)) label.textContent = t(label.dataset.i18n);
      status.querySelector('[data-active-steps]')?.remove();
    }

    if (!valid) return;

    const total = Number(step?.dataset.total) || 0;
    const completed = Number(step?.dataset.completed) || 0;
    progressBar.setAttribute('aria-label', t('status.inference_progress'));
    if (total) {
      progressBar.setAttribute('aria-valuemax', String(total));
      progressBar.setAttribute('aria-valuenow', String(completed));
    } else {
      progressBar.removeAttribute('aria-valuemax');
      progressBar.removeAttribute('aria-valuenow');
    }
    progressBar.style.setProperty('--completion', (total ? 100 * completed / total : 0) + '%');
    if (!step) return;

    if (advance) currentStep = active[(active.indexOf(currentStep) + 1) % active.length];
    const [translations = {}, names = {}] = configSteps[Number(status.dataset.configIndex)] || [];
    const stepName = id => display('steps', id,
      id.replace(/_step$/, '').replaceAll('_', ' ').trim().replace(/^./, c => c.toUpperCase()) || id,
      'steps.' + (Object.hasOwn(names, id) ? names[id] : id), translations);
    const label = (currentStep && stepName(currentStep)) ||
      t(total === completed && total ? 'status.preparing_results' : 'status.preparing_inference');
    active.forEach(id => seenSteps.add(id));
    const sizes = [...seenSteps].map(stepName);
    const signature = JSON.stringify([key, label, sizes]);
    if (step.dataset.rendered === signature) return;

    const previous = step.querySelector('[data-current-step]')?.textContent;
    const switching = advance && previous && previous !== label && !reducedMotion.matches;
    const incoming = document.createElement('span');
    const text = document.createElement('span');
    text.className = 'studio-step-label';
    text.toggleAttribute('data-shimmer', textClip);
    text.setAttribute('data-current-step', '');
    text.textContent = label;
    incoming.append(text);
    const measures = sizes.map(name => {
      const element = document.createElement('span');
      element.className = 'studio-step-measure';
      element.setAttribute('aria-hidden', 'true');
      element.textContent = name;
      return element;
    });
    step.dataset.rendered = signature;
    step.replaceChildren(...measures, incoming);
    if (switching) {
      const outgoing = document.createElement('span');
      outgoing.className = 'studio-step-exit';
      outgoing.setAttribute('aria-hidden', 'true');
      const oldText = document.createElement('span');
      oldText.className = 'studio-step-label';
      oldText.toggleAttribute('data-shimmer', textClip);
      oldText.textContent = previous;
      outgoing.append(oldText);
      incoming.className = 'studio-step-enter';
      step.append(outgoing);
      outgoing.addEventListener('animationend', () => outgoing.remove(), {once: true});
    }
  };
  return renderProgress;
}
