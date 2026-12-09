// Package locale resources and configuration-scoped display labels.
function createStudioLocalization(shell, state, resources) {
  const t = key => resources[state.language][key] ?? resources.en[key] ?? key;
  const pretty = name => String(name).replaceAll('_', ' ').replace(/^./, c => c.toUpperCase());
  const display = (category, id, fallback, localeKey, translations = state.data?.translations) => {
    const key = category + '.' + id;
    return translations?.[state.language]?.[key]
      ?? (localeKey ? resources[state.language][localeKey] : undefined)
      ?? translations?.en?.[key]
      ?? (localeKey ? resources.en[localeKey] : undefined)
      ?? fallback;
  };
  const unitLabel = unit => display('units', unit, unit, unit === 'model units · unspecified'
    ? 'unit.unspecified_model_units' : 'unit.' + unit.replaceAll(' ', '_'));
  const taskLabel = item => display('tasks', item.task, item.label, item.task === 'video-level prediction' ? 'result.video_level_prediction' : null);
  const xaiLabel = item => {
    const group = state.data.predictions[item.prediction];
    if (item.class_id) return display('tasks', item.task + '.classes.' + item.class_id, item.label);
    if (group && !group.probability && state.data.xai.filter(value => value.prediction === item.prediction).length === 1) {
      return independent(group) ? predictionLabel(group, Object.keys(group.labels)[0]) : taskLabel(group);
    }

    return item.label;
  };
  const independent = group => state.data.predictions.some(
    other => other !== group && other.task === group.task && !other.probability
  );
  const predictionLabel = (group, output) => group.probability
    ? display('tasks', group.task + '.classes.' + group.classes?.[output], group.labels[output])
    : independent(group) ? group.labels[output] : taskLabel(group);
  const groupLabel = group => !group.probability && independent(group)
    ? taskLabel(group) + ' — ' + predictionLabel(group, Object.keys(group.labels)[0]) : taskLabel(group);
  const xaiStatus = (name, fallback = pretty(name)) => Object.hasOwn(resources.en, 'xai.' + name) ? t('xai.' + name) : fallback;
  const decimals = Object.fromEntries(['en', 'ru'].map(language => [
    language, new Intl.NumberFormat(language, {minimumFractionDigits: 2, maximumFractionDigits: 2, useGrouping: false})
  ]));
  const number = (value, probability = false) => {
    const scaled = probability ? value * 100 : value;
    if (!Number.isFinite(value) || !Number.isFinite(scaled)) return t('result.unavailable');

    return decimals[state.language].format(Math.abs(scaled) < .005 ? 0 : scaled).replace(/^-/, '−') +
      (probability ? '%' : '');
  };
  const modality = name => display('modalities', name, pretty(name), 'modalities.' + name);
  const waveformTitle = status => {
    const key = Object.keys(resources.en).find(key => key.startsWith('waveform.') && resources.en[key] === status);
    return key ? t(key) : status || t('waveform.no_audio_available');
  };
  const configNames = JSON.parse(shell.querySelector('[data-config-names]').dataset.configNames);
  const gradioWords = new WeakMap();
  const localize = () => {
    shell.querySelectorAll('[data-i18n], [data-i18n-title], [data-i18n-aria-label], [data-label-kind]').forEach(element => {
      if (element.dataset.labelKind) {
        const {labelKind, labelId, labelFallback, labelLocale} = element.dataset;
        const text = labelKind === 'modalities' ? modality(labelId) : labelKind === 'units' ? unitLabel(labelId)
          : display(labelKind, labelId, labelFallback, labelLocale);
        if (element.textContent !== text) element.textContent = text;
      }

      for (const [attribute, key] of [['aria-label', element.dataset.i18nAriaLabel], ['title', element.dataset.i18nTitle]]) {
        if (!key) continue;

        const translated = t(key).replace('{number}', element.dataset.i18nNumber ?? '{number}');
        if (element.getAttribute(attribute) !== translated) element.setAttribute(attribute, translated);
      }

      if (element.dataset.i18n && element.textContent !== t(element.dataset.i18n)) element.textContent = t(element.dataset.i18n);
    });

    for (const element of shell.querySelectorAll('[data-display-number]')) {
      const shown = number(Number(element.dataset.displayNumber), element.hasAttribute('data-probability'));
      if (element.textContent !== shown) element.textContent = shown;
      if (element.hasAttribute('title') && element.title !== shown) element.title = shown;
    }

    // These are Gradio-owned controls. Change presentation only. The option
    // index, search text, selected value, and Gradio event handlers stay intact.
    const config = shell.querySelector('#studio-config');
    const configInput = config.querySelector('input');
    const nameFor = ([source, names]) => names[state.language] || source;
    config.querySelectorAll('[data-testid="dropdown-option"][data-index]').forEach(option => {
      const row = configNames[Number(option.dataset.index)];
      if (!row) return;

      const label = nameFor(row);
      const text = option.lastChild;
      if (text?.nodeType === Node.TEXT_NODE && text.textContent !== ' ' + label) text.textContent = ' ' + label;
      if (option.ariaLabel !== label) option.ariaLabel = label;
    });
    if (configInput) {
      const selected = configNames.filter(([source]) => source === configInput.value);
      const shown = selected.length === 1 ? nameFor(selected[0]) : '';
      const container = configInput.closest('.wrap-inner');
      const localized = shown === configInput.value ? '' : shown;
      if (container && container.dataset.studioConfigLabel !== localized) container.dataset.studioConfigLabel = localized;
      if (localized && configInput.getAttribute('aria-valuetext') !== localized) configInput.setAttribute('aria-valuetext', localized);
      if (!localized && configInput.hasAttribute('aria-valuetext')) configInput.removeAttribute('aria-valuetext');
    }

    for (const [selector, keys] of [
      ['#studio-run', ['nav.run_inference']],
      ['#studio-config [data-testid="block-info"]', ['config.inference_configuration']],
      ['#studio-device [data-testid="block-info"]', ['config.device']],
      ['#studio-video :is(label, button, span)', [
        'video.source_video', 'video.drop_video_here', 'video.click_to_upload',
        'video.upload', 'video.clear', 'video.download', 'video.fullscreen', 'video.webcam',
        'video.record', 'video.stop_recording'
      ]]
    ]) {
      shell.querySelectorAll(selector).forEach(element => {
        for (const node of element.childNodes) {
          if (node.nodeType !== Node.TEXT_NODE) continue;

          const value = node.textContent.trim();
          const previous = gradioWords.get(node);
          const key = previous?.value === value ? previous.key : keys.find(key => resources.en[key] === value);
          if (!key) continue;

          const translated = t(key);
          gradioWords.set(node, {key, value: translated});
          if (value !== translated) node.textContent = node.textContent.replace(value, translated);
        }

        for (const attr of ['title', 'aria-label']) {
          const value = element.getAttribute(attr);
          const marker = 'data-i18n-' + attr;
          const key = element.getAttribute(marker) || keys.find(key => resources.en[key] === value);
          if (!key) continue;

          if (!element.hasAttribute(marker)) element.setAttribute(marker, key);
          if (value !== t(key)) element.setAttribute(attr, t(key));
        }
      });
    }
    const language = shell.querySelector('[data-studio-language]');
    if (language.textContent !== state.language.toUpperCase()) language.textContent = state.language.toUpperCase();
    const dark = document.documentElement.classList.contains('dark') || document.body.classList.contains('dark');
    const button = shell.querySelector('[data-studio-theme]');
    button.title = button.ariaLabel = t(dark ? 'settings.light_theme' : 'settings.dark_theme');
    const icon = dark ? '<circle cx="12" cy="12" r="4"/><path d="M12 2v2m0 16v2M2 12h2m16 0h2M5 5l1.5 1.5m11 11L19 19M5 19l1.5-1.5m11-11L19 5"/>' : '<path d="M20 15.5A8.5 8.5 0 0 1 8.5 4 8.5 8.5 0 1 0 20 15.5Z"/>';
    if (button.dataset.dark !== String(dark)) {
      button.innerHTML = '<svg viewBox="0 0 24 24" width="20" height="20" fill="none" stroke="currentColor" stroke-width="1.7" aria-hidden="true">' + icon + '</svg>';
      button.dataset.dark = String(dark);
    }
  };
  return {t, display, unitLabel, taskLabel, groupLabel, xaiLabel, predictionLabel, xaiStatus, number, modality, localize, waveformTitle};
}
