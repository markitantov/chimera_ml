() => {
  const shell = document.querySelector('.gradio-container');
  if (!shell || shell.__chimeraStudioSync) return;

  const stage = shell.querySelector('.studio-viewport-stage');
  const overviewScreen = shell.querySelector('#studio-screen-overview');
  const analysisScreen = shell.querySelector('#studio-screen-analysis');
  const footer = shell.querySelector('.studio-navigation-footer');
  const videoColumn = overviewScreen.querySelector('.studio-video-column');
  const dialog = stage.querySelector('[data-studio-expanded-frame]');
  const motion = getComputedStyle(shell);
  const expanded = dialog.querySelector('[data-studio-expanded-canvas]');
  const expandedTime = dialog.querySelector('[data-studio-expanded-time]');
  const closeFrame = dialog.querySelector('[data-studio-frame-close]');
  const frameToggle = footer.querySelector('[data-studio-frame-toggle]');
  const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)');
  overviewScreen.tabIndex = analysisScreen.tabIndex = -1;
  stage.dataset.screen = 'overview';
  analysisScreen.inert = true;
  const state = shell.__chimeraStudioSync = {charts: [], mode: 'aggregated', range: null, time: 0, rawID: null, follow: true, revision: 0, tab: 'timeline', language: 'en', drag: 'zoom'};
  // __STUDIO_MODULES__
  const {
    t, display, unitLabel, taskLabel, groupLabel, xaiLabel, predictionLabel, xaiStatus, number, modality, localize, waveformTitle
  } = createStudioLocalization(shell, state, __STUDIO_LOCALES__);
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
  const token = name => getComputedStyle(shell).getPropertyValue('--studio-' + name).trim();
  const escape = value => String(value ?? '').replace(/[&<>"']/g, char => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[char]));
  const palette = ['audio', 'video', 'text-modality', 'positive', 'danger', 'series-6', 'series-7', 'series-8', 'series-9', 'series-10'];
  const color = (name, index) => {
    const position = name === undefined ? index : state.modalities.indexOf(name);
    return (position < palette.length ? token(palette[position]) : '') || 'hsl(' + (position * 137.508 % 360) + ', 55%, 52%)';
  };
  const query = name => state.host?.querySelector('[data-studio-' + name + ']') || footer.querySelector('[data-studio-' + name + ']');
  const options = (select, entries) => {
    const signature = JSON.stringify([state.language, entries]);
    if (select.dataset.options === signature) return;

    const previous = select.value;
    select.replaceChildren(...(entries.length ? entries : [['', t('filter.no_outputs')]]).map(([value, label]) => new Option(label, String(value))));
    if (entries.some(([value]) => String(value) === previous)) select.value = previous;

    select.disabled = !entries.length;
    select.dataset.options = signature;
  };
  const task = () => state.tasks?.find(item => item.id === query('output')?.value);
  const prediction = () => state.data?.predictions[task()?.prediction];
  const explanation = () => {
    const value = query('xai-output')?.value;
    return value ? state.data?.xai[Number(value)] : undefined;
  };
  const contains = record => record.start === record.end ? Math.abs(state.time - record.start) < 1e-7 : state.time >= record.start && (state.time < record.end || state.time === record.end && record.end === state.data.final_boundary);
  const recordID = (record, index, mode = state.mode) => mode === 'aggregated' ? 'range:' + record.start + ':' + record.end : record.sample_id == null ? 'anonymous:' + index : 'id:' + record.sample_id;
  const records = (mode = state.mode) => {
    const predictions = prediction()?.[mode];
    if (predictions?.length) return predictions;

    const samples = Object.values(explanation()?.modalities || {}).flatMap(item => item[mode]);
    return [...new Map(samples.map((record, index) => [recordID(record, index, mode), record])).values()]
      .sort((left, right) => left.start - right.start || left.end - right.end);
  };
  const summary = record => {
    const group = prediction();
    const pred = group?.[state.mode]?.length ? group : undefined;
    const finite = Object.entries(record.values).filter(([, value]) => Number.isFinite(value));
    if (!finite.length) return t('result.unavailable');

    const winner = pred?.probability ? finite.reduce((a, b) => b[1] > a[1] ? b : a) : finite[0];
    return pred?.probability ? predictionLabel(pred, winner[0]) + ' ' + number(winner[1], true) : number(winner[1]) + ' ' + unitLabel(pred?.unit || explanation()?.unit || '');
  };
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
  const seek = target => {
    if (!state.video || !Number.isFinite(target)) return;

    const duration = Number.isFinite(state.video.duration) ? state.video.duration : state.duration;
    state.video.currentTime = Math.max(0, Math.min(duration, target));
    update();
  };
  const setRange = range => {
    const width = Math.max(0.01, Math.min(state.duration, range[1] - range[0]));
    const start = Math.max(0, Math.min(state.duration - width, range[0]));
    state.range = [start, Math.min(state.duration, start + width)];
    state.relayout = true;
    const revision = ++state.revision;
    const time = state.video?.currentTime;
    Promise.all(state.charts.filter(chart => chart.plot._fullLayout).map(chart => Plotly.relayout(chart.plot, {'xaxis.range': state.range}))).finally(() => {
      if (revision !== state.revision) return;

      state.relayout = false;
      update(time !== state.video?.currentTime ? {type: 'seeked'} : undefined);
    });
  };
  let previewFocus;
  const setFramePreview = (open, keyboard = false) => {
    cancelAnimationFrame(previewFocus);
    if (open) {
      dialog.style.setProperty('--frame-aspect', state.video.videoWidth / state.video.videoHeight);
      dialog.removeAttribute('data-reset');
    }

    const returnFocus = keyboard || dialog.contains(document.activeElement);
    dialog.toggleAttribute('data-open', open);
    dialog.inert = !open;
    frameToggle.setAttribute('aria-expanded', String(open));
    if (open) {
      navigation();
      if (keyboard) {
        previewFocus = requestAnimationFrame(() => closeFrame.focus({preventScroll: true}));
      }
    } else if (returnFocus) {
      (frameToggle.disabled ? stage.querySelector('#studio-screen-' + stage.dataset.screen) : frameToggle).focus({preventScroll: true});
    }
  };
  const paintFrame = (canvas, video, ratio, fitSource = false) => {
    let width = Math.max(1, Math.round(canvas.clientWidth * ratio));
    let height = Math.max(1, Math.round(canvas.clientHeight * ratio));
    const scale = Math.min(width / video.videoWidth, height / video.videoHeight, fitSource ? 1 : Infinity);
    const w = video.videoWidth * scale, h = video.videoHeight * scale;
    if (fitSource) {
      width = Math.max(1, Math.round(w));
      height = Math.max(1, Math.round(h));
    }

    if (canvas.width !== width || canvas.height !== height) {
      canvas.width = width;
      canvas.height = height;
    }

    const context = canvas.getContext('2d');
    context.clearRect(0, 0, width, height);
    context.drawImage(video, (width - w) / 2, (height - h) / 2, w, h);
  };
  const navigation = event => {
    if (!state.data) return;

    const canvas = query('waveform'), context = canvas.getContext('2d');
    const width = Math.max(1, canvas.clientWidth), height = Math.max(1, canvas.clientHeight), ratio = window.devicePixelRatio || 1;
    if (canvas.width !== Math.round(width * ratio) || canvas.height !== Math.round(height * ratio)) {
      canvas.width = Math.round(width * ratio);
      canvas.height = Math.round(height * ratio);
    }

    context.setTransform(ratio, 0, 0, ratio, 0, 0);
    context.clearRect(0, 0, width, height);
    const peaks = state.data.waveform.peaks || [];
    const amplitude = Math.max(.0001, ...peaks.flatMap(peak => [Math.abs(peak[2]), Math.abs(peak[3])]));
    context.strokeStyle = token('audio');
    context.lineWidth = 1.5;
    context.beginPath();
    if (!peaks.length) {context.moveTo(0, height / 2); context.lineTo(width, height / 2);}

    for (const [start, end, low, high] of peaks) {
      const x = (start + end) / 2 / state.duration * width;
      context.moveTo(x, height / 2 - high / amplitude * (height / 2 - 2));
      context.lineTo(x, height / 2 - low / amplitude * (height / 2 - 2));
    }

    context.stroke();
    context.strokeStyle = token('text');
    context.lineWidth = 2;
    context.beginPath();
    const playhead = Math.min(width - 1, state.time / state.duration * width);
    context.moveTo(playhead, 0); context.lineTo(playhead, height); context.stroke();
    canvas.setAttribute('aria-valuemax', String(state.duration));
    canvas.setAttribute('aria-valuenow', String(state.time));
    canvas.setAttribute('aria-valuetext', number(state.time) + ' ' + t('unit.s'));
    canvas.title = waveformTitle(state.data.waveform.status);
    const frame = query('frame');
    const video = state.video;
    const source = video?.isConnected && !video.srcObject && video.getAttribute('src') ? video.src : undefined;
    const resetFrame = event?.type === 'emptied' || event?.type === 'loadstart';
    if (video !== state.frameVideo || source !== state.frameSource || resetFrame) {
      frame.getContext('2d').clearRect(0, 0, frame.width, frame.height);
      expanded.getContext('2d').clearRect(0, 0, expanded.width, expanded.height);
      state.expandedTime = undefined;
      frameToggle.disabled = true;
      dialog.setAttribute('data-reset', '');
      expandedTime.textContent = '';
      if (!dialog.inert) setFramePreview(false, dialog.contains(document.activeElement));
      state.frameVideo = video;
      state.frameSource = source;
    }

    // Keep the backing canvas intact until the current source has a frame.
    // CSS continues to size the retained image if the footer resizes mid-seek.
    if (!resetFrame && source && video.currentSrc === source && video.readyState >= 2 && video.videoWidth && !video.seeking) {
      paintFrame(frame, video, ratio);
      frameToggle.disabled = false;
      if (!dialog.inert) {
        paintFrame(expanded, video, ratio, true);
        state.expandedTime = video.currentTime;
      }
    }

    if (!dialog.inert && state.expandedTime !== undefined) {
      const timestamp = number(state.expandedTime) + ' ' + t('unit.s');
      if (expandedTime.textContent !== timestamp) expandedTime.textContent = timestamp;
    }

    const play = query('play');
    const label = state.video && !state.video.paused ? 'Pause' : 'Play';
    if (play.dataset.icon !== label) {
      play.innerHTML = label === 'Pause' ? '<svg viewBox="0 0 24 24" width="14" height="14" aria-hidden="true"><path fill="currentColor" d="M6 4h4v16H6zm8 0h4v16h-4z"/></svg>' : '<svg viewBox="0 0 24 24" width="14" height="14" aria-hidden="true"><path fill="currentColor" d="M6 4l14 8-14 8z"/></svg>';
      play.dataset.icon = label;
    }
    play.title = play.ariaLabel = t('playback.' + label.toLowerCase());
    play.disabled = !state.video;
  };
  const update = event => {
    const previousTime = state.time;
    state.time = Math.max(0, Number(state.video?.currentTime || 0));
    if (!state.host) return;

    if (event?.type === 'loadedmetadata') updateSummary();
    if (event?.type === 'emptied' || event?.type === 'loadstart') cancelAnimationFrame(state.frame);

    const range = state.range || [0, state.duration];
    if (state.follow && (state.time !== previousTime || event?.type === 'seeked') && !state.relayout && (state.time < range[0] || state.time > range[1])) {
      const width = range[1] - range[0];
      setRange([state.time, state.time + width]);
    }

    state.charts.forEach(chart => {
      const axis = chart.plot._fullLayout?.xaxis;
      const cursor = chart.plot.parentElement.querySelector('.studio-playhead');
      if (!axis) return;

      const x = axis._offset + axis.d2p(state.time);
      cursor.hidden = x < axis._offset || x > axis._offset + axis._length;
      cursor.style.left = x + 'px';
      cursor.style.top = chart.plot._fullLayout.yaxis._offset + 'px';
      cursor.style.height = chart.plot._fullLayout.yaxis._length + 'px';
    });
    query('current-time').textContent = number(state.time) + ' ' + t('unit.s');
    query('range').textContent = number(range[0]) + '–' + number(range[1]) + ' ' + t('unit.s') + ', ' + number(state.duration / (range[1] - range[0])) + '×';
    query('pan').value = state.duration > range[1] - range[0] ? range[0] / (state.duration - (range[1] - range[0])) : 0;
    query('pan').disabled = range[1] - range[0] >= state.duration;
    query('range-window').style.left = (state.duration ? range[0] / state.duration * 100 : 0) + '%';
    query('range-window').style.width = (state.duration ? (range[1] - range[0]) / state.duration * 100 : 100) + '%';
    navigation(event);
    updateStudioSegments({
      state, previousTime, records, contains, recordID, prediction, explanation, query,
      summary, predictionLabel, xaiLabel, unitLabel, xaiStatus, number, modality, color, t, escape
    });
  };
  const draw = createStudioChartRenderer({
    state, query, prediction, explanation, records, recordID, setRange, update,
    t, predictionLabel, unitLabel, modality, number, token, escape, color
  });
  const redraw = event => {
    if (!state.host) return;

    renderStudioAnalysisControls({
      state, options, query, task, taskLabel, groupLabel, xaiLabel, unitLabel, records, recordID, summary, number, t, escape, seek, update
    });
    const mode = query('mode');
    const raw = [
      ...(prediction()?.raw || []),
      ...Object.values(explanation()?.modalities || {}).flatMap(item => item.raw)
    ];
    const intervals = new Set(raw.map(record => JSON.stringify([record.sample_id, record.start, record.end])));
    mode.closest('label').hidden = intervals.size < 2;
    const segments = state.host.querySelector('[data-studio-tab="segments"]');
    segments.hidden = !records().length;
    if (segments.hidden && state.tab === 'segments') {
      state.host.querySelector('[data-studio-tab="timeline"]').click();
      return;
    }

    localize();
    renderProgress();
    updateSummary();
    if (state.tab === 'timeline') {
      const selectedCharts = event?.target === query('xai-output')
        ? state.charts.filter(chart => chart.kind === 'xai') : state.charts;
      selectedCharts.forEach(draw);
    }

    update();
  };
  const playback = () => {
    cancelAnimationFrame(state.frame);
    update();
    if (state.video && !state.video.paused) state.frame = requestAnimationFrame(playback);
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
  const videoEvents = ['timeupdate', 'seeking', 'seeked', 'loadeddata', 'loadedmetadata', 'pause', 'ended', 'emptied', 'loadstart'];
  const bind = () => {
    localize();
    renderProgress();
    // Gradio also mounts a <video> for the live webcam preview.
    const video = [...shell.querySelectorAll('#studio-video video[src]')].find(
      element => element.getAttribute('src') && !element.srcObject
    );
    const videoChanged = video !== state.video;
    const sourceChanged = video?.src !== state.frameSource;
    if (videoChanged) {
      for (const event of videoEvents) state.video?.removeEventListener(event, update);

      state.video?.removeEventListener('play', playback);
      cancelAnimationFrame(state.frame);
      state.video = video;
      for (const event of videoEvents) video?.addEventListener(event, update);

      video?.addEventListener('play', playback);
    }

    const host = shell.querySelector('[data-studio-workspace]');
    if (!host) return;

    const unchanged = host === state.host && host.dataset.studioWorkspace === state.signature;
    const data = unchanged ? state.data : JSON.parse(host.dataset.studioWorkspace);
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

    if (unchanged) {
      updateSummary();
      if (videoChanged || sourceChanged) update();

      return;
    }

    state.charts.forEach(chart => {
      chart.resize.disconnect();
      window.removeEventListener('pointerup', chart.pointerUp, true);
      Plotly.purge(chart.plot);
    });
    state.navigationResize?.disconnect();
    state.charts = [];
    state.host = host;
    state.signature = host.dataset.studioWorkspace;
    state.data = data;
    state.modalities = [...new Set(data.xai.flatMap(item => Object.keys(item.modalities)))];
    state.tasks = state.data.predictions.map((_, index) => ({id: String(index), prediction: index, explanations: []}));
    const unmatched = new Map();
    state.data.xai.forEach((item, index) => {
      if (item.prediction !== undefined) {
        state.tasks[item.prediction].explanations.push(index);
        return;
      }

      if (!unmatched.has(item.task)) {
        const option = {id: 'xai-' + index, task: item.task, label: item.task, explanations: []};
        unmatched.set(item.task, option);
        state.tasks.push(option);
      }

      unmatched.get(item.task).explanations.push(index);
    });
    state.duration = Math.max(.01, state.data.duration);
    state.range = [0, state.duration];
    state.rawID = null;
    state.mode = 'aggregated';
    state.drag = 'zoom';
    state.follow = true;
    state.tab = 'timeline';
    query('mode').value = state.mode;
    query('follow').checked = true;
    host.querySelectorAll('[data-studio-tab]').forEach(button => {
      button.onclick = () => {
        state.tab = button.dataset.studioTab;
        host.querySelectorAll('[data-studio-tab]').forEach(tab => {tab.setAttribute('aria-selected', String(tab === button)); tab.tabIndex = tab === button ? 0 : -1;});
        host.querySelector('#studio-timeline-panel').hidden = state.tab !== 'timeline';
        host.querySelector('#studio-segments-panel').hidden = state.tab !== 'segments';
        redraw();
      };
      button.onkeydown = event => {
        if (['ArrowLeft', 'ArrowRight', 'Home', 'End'].includes(event.key)) {
          event.preventDefault();
          const tab = event.key === 'Home' ? 'timeline' : event.key === 'End' ? 'segments' : button.dataset.studioTab === 'timeline' ? 'segments' : 'timeline';
          const target = host.querySelector('[data-studio-tab="' + tab + '"]');
          if (target.hidden) return;

          target.click(); target.focus();
        }
      };
    });
    host.querySelectorAll('[data-studio-plot]').forEach(plot => {
      const chart = {plot, kind: plot.dataset.studioPlot, hidden: new Set()};
      state.charts.push(chart);
      let pointer;
      plot.onpointerdown = event => {pointer = [event.clientX, event.clientY];};
      chart.pointerUp = event => {
        const down = pointer; pointer = null;
        if (!down || Math.hypot(event.clientX - down[0], event.clientY - down[1]) > 4 || event.target.closest('.legend')) return;

        const rect = plot.getBoundingClientRect(), axis = plot._fullLayout?.xaxis;
        if (!axis) return;

        const x = event.clientX - rect.left - axis._offset, y = event.clientY - rect.top;
        if (x >= 0 && x <= axis._length && y >= plot._fullLayout.yaxis._offset && y <= rect.height - plot._fullLayout.margin.b) seek(axis.p2d(x));
      };
      window.addEventListener('pointerup', chart.pointerUp, true);
      plot.tabIndex = 0;
      plot.onkeydown = event => {
        if (['ArrowLeft', 'ArrowRight'].includes(event.key)) {event.preventDefault(); seek(state.time + (event.key === 'ArrowRight' ? .1 : -.1));}
      };
      chart.resize = new ResizeObserver(() => {
        if (state.tab !== 'timeline' || !plot._fullLayout) return;

        const wrap = plot.parentElement;
        if (chart.width !== wrap.clientWidth || chart.height !== wrap.clientHeight) draw(chart);
      });
      chart.resize.observe(plot.parentElement);
    });
    query('mode').onchange = event => {state.mode = event.target.value; state.rawID = null; redraw();};
    query('output').onchange = redraw;
    query('xai-output').onchange = redraw;
    footer.querySelectorAll('[data-studio-drag]').forEach(button => {
      button.setAttribute('aria-pressed', String(button.dataset.studioDrag === state.drag));
      button.onclick = () => {
        state.drag = button.dataset.studioDrag;
        footer.querySelectorAll('[data-studio-drag]').forEach(item => item.setAttribute('aria-pressed', String(item === button)));
        redraw();
      };
    });
    query('follow').onchange = event => {state.follow = event.target.checked; update();};
    query('play').onclick = () => {
      if (!state.video) return;

      if (state.video.paused) state.video.play().catch(() => update());
      else state.video.pause();
    };
    const waveform = query('waveform');
    const scrub = event => {
      const rect = waveform.getBoundingClientRect();
      seek((event.clientX - rect.left) / rect.width * state.duration);
    };
    waveform.onpointerdown = event => {
      if (!event.isPrimary || event.button !== 0) return;

      waveform.setPointerCapture(event.pointerId);
      scrub(event);
    };
    waveform.onpointermove = event => {if (waveform.hasPointerCapture(event.pointerId)) scrub(event);};
    waveform.onpointerup = event => {
      if (!waveform.hasPointerCapture(event.pointerId)) return;

      scrub(event);
      waveform.releasePointerCapture(event.pointerId);
    };
    waveform.onkeydown = event => {
      if (['ArrowLeft', 'ArrowRight', 'Home', 'End'].includes(event.key)) {
        event.preventDefault();
        seek(event.key === 'Home' ? 0 : event.key === 'End' ? state.duration : state.time + (event.key === 'ArrowRight' ? 1 : -1));
      }
    };
    state.navigationResize = new ResizeObserver(navigation);
    state.navigationResize.observe(waveform);
    state.navigationResize.observe(query('frame'));
    state.navigationResize.observe(expanded);
    query('pan').oninput = event => {
      const width = state.range[1] - state.range[0], start = Number(event.target.value) * (state.duration - width);
      setRange([start, start + width]);
    };
    const pan = query('pan');
    let panOrigin;
    pan.onpointerdown = event => {
      event.preventDefault();
      pan.blur();
      pan.setPointerCapture(event.pointerId);
      const rect = pan.getBoundingClientRect();
      const position = (event.clientX - rect.left) / rect.width * state.duration;
      const width = state.range[1] - state.range[0];
      if (position < state.range[0] || position > state.range[1]) {
        setRange([position - width / 2, position + width / 2]);
      }

      panOrigin = {x: event.clientX, start: state.range[0], width};
    };
    pan.onpointermove = event => {
      if (!pan.hasPointerCapture(event.pointerId)) return;

      const start = panOrigin.start + (event.clientX - panOrigin.x) / pan.getBoundingClientRect().width * state.duration;
      setRange([start, start + panOrigin.width]);
    };
    pan.onpointerup = event => {
      if (pan.hasPointerCapture(event.pointerId)) pan.releasePointerCapture(event.pointerId);
    };
    query('reset').onclick = () => setRange([0, state.duration]);
    redraw();
  };
  shell.querySelector('[data-studio-theme]').onclick = () => {
    const dark = !(document.documentElement.classList.contains('dark') || document.body.classList.contains('dark'));
    document.documentElement.classList.toggle('dark', dark);
    document.body.classList.toggle('dark', dark);
    redraw();
  };
  shell.querySelector('[data-studio-language]').onclick = () => {
    state.language = state.language === 'en' ? 'ru' : 'en';
    redraw();
  };
  let queued = false, webcamRequest;
  const previewStarted = ({currentTarget: preview}) => {
    if (!preview.isConnected) preview.srcObject?.getTracks().forEach(track => track.stop());

    if (webcamRequest?.preview === preview) webcamRequest = null;
  };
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
      if (running) {
        running.reverse();
        clip.inert = !clip.inert;
        return;
      }

      const opening = !gallery.open;
      gallery.open = true;
      clip.inert = !opening;
      const animation = reveal.animate(
        [{gridTemplateRows: '0fr', opacity: 0, transform: 'translateY(-4px)'},
         {gridTemplateRows: '1fr', opacity: 1, transform: 'translateY(0)'}],
        {duration: parseFloat(motion.getPropertyValue('--studio-motion-duration')),
          easing: motion.getPropertyValue('--studio-motion-curve').trim(), fill: 'both'}
      );
      galleryAnimations.set(reveal, animation);
      animation.onfinish = () => {
        gallery.open = !clip.inert;
        clip.inert = false;
        galleryAnimations.delete(reveal);
        animation.onfinish = null;
        animation.cancel();
      };
      if (!opening) animation.reverse();

      return;
    }

    const prompt = event.target.closest('#studio-video [title="grant webcam access"]');
    if (prompt) {
      const preview = shell.querySelector('#studio-video video:not([src])');
      webcamRequest = {prompt, preview};
      prompt.querySelector('.studio-webcam-error')?.remove();
      preview?.addEventListener('playing', previewStarted, {once: true});
    }

    const button = event.target.closest('[data-studio-section]');
    if (!button) return;

    const toAnalysis = button.dataset.studioSection === 'analysis';
    if (!toAnalysis || overviewScreen.dataset.results === 'true') showScreen(toAnalysis);
  });
  frameToggle.onclick = event => setFramePreview(dialog.inert, event.detail === 0);
  closeFrame.onclick = event => setFramePreview(false, event.detail === 0);
  stage.addEventListener('click', event => {
    if (!dialog.inert && !dialog.contains(event.target)) setFramePreview(false);
  });
  shell.addEventListener('keydown', event => {
    if (event.key === 'Escape' && !dialog.inert) {
      event.preventDefault();
      setFramePreview(false, true);
    }
  });
  window.addEventListener('unhandledrejection', event => {
    if (!webcamRequest) return;

    const {prompt, preview} = webcamRequest;
    if (event.reason?.name === 'AbortError' && preview && !preview.isConnected && preview.srcObject) {
      // Switching sources can destroy the preview before Gradio owns the stream.
      preview.srcObject.getTracks().forEach(track => track.stop());
      preview.removeEventListener('playing', previewStarted);
      event.preventDefault();
      webcamRequest = null;
      return;
    }

    // Gradio leaves its asynchronous webcam permission rejection unhandled.
    if (event.reason?.name !== 'NotAllowedError') return;

    preview?.removeEventListener('playing', previewStarted);
    event.preventDefault();
    webcamRequest = null;
    if (!prompt.isConnected) return;

    const notice = document.createElement('p');
    notice.className = 'studio-webcam-error';
    notice.setAttribute('role', 'alert');
    notice.dataset.i18n = 'video.permission_denied';
    notice.textContent = t(notice.dataset.i18n);
    prompt.append(notice);
  });
  state.observer = new MutationObserver(() => {
    if (queued) return;

    queued = true;
    requestAnimationFrame(() => {queued = false; bind();});
  });
  state.observer.observe(shell, {childList: true, characterData: true, subtree: true, attributes: true, attributeFilter: ['data-studio-workspace', 'src']});
  window.addEventListener('resize', navigation);
  bind();
}
