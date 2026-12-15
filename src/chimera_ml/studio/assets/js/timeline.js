() => {
  const shell = document.querySelector('.gradio-container');
  if (!shell || shell.__chimeraStudioSync) return;

  shell.addEventListener('pointerdown', () => {shell.dataset.studioFocusInput = 'pointer';}, true);
  window.addEventListener('keydown', event => {
    if (!['Shift', 'Control', 'Alt', 'Meta'].includes(event.key)) shell.dataset.studioFocusInput = 'keyboard';
  }, true);

  const stage = shell.querySelector('.studio-viewport-stage');
  const footer = shell.querySelector('.studio-navigation-footer');
  const motion = getComputedStyle(shell);
  const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)');
  const state = shell.__chimeraStudioSync = {charts: [], mode: 'aggregated', range: null, time: 0, rawID: null, follow: true, revision: 0, tab: 'timeline', language: 'en', drag: 'zoom'};
  // __STUDIO_MODULES__
  const {
    t, display, unitLabel, taskLabel, groupLabel, xaiLabel, predictionLabel, xaiStatus, number, modality, localize, waveformTitle
  } = createStudioLocalization(shell, state, __STUDIO_LOCALES__);
  const renderProgress = createStudioProgress({shell, stage, reducedMotion, t, display});
  const {updateSummary, updateResults} = createStudioScreens({shell, stage, state, motion, reducedMotion, number, t});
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
  const {navigation, bind: bindNavigation, disconnect: disconnectNavigation} = createStudioNavigation({
    shell, stage, footer, state, query, token, number, t, waveformTitle, seek, update: () => update()
  });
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
    updateResults(host, data);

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
    disconnectNavigation();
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
    bindNavigation();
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
  createStudioGallery({shell, motion, reducedMotion});
  createStudioWebcam({shell, t});
  let queued = false;
  state.observer = new MutationObserver(() => {
    if (queued) return;

    queued = true;
    requestAnimationFrame(() => {queued = false; bind();});
  });
  state.observer.observe(shell, {childList: true, characterData: true, subtree: true, attributes: true, attributeFilter: ['data-studio-workspace', 'src']});
  bind();
}
