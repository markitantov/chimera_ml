() => {
  const shell = document.querySelector('.gradio-container');
  if (!shell || shell.__chimeraStudioSync) return;

  const state = shell.__chimeraStudioSync = {charts: new Map(), range: null, time: 0};
  const pretty = (name) => /^\d+$/.test(name) ? `Model output ${name}` : name.split('.').map(
    (part) => part.replace(/_(probs|prob|pred)$/, '').replaceAll('_', ' ').replace(/^./, (c) => c.toUpperCase())
  ).join(' · ');
  const escape = (value) => String(value).replace(/[&<>"']/g, (char) => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[char]));
  const number = (value) => value == null || !Number.isFinite(value) ? 'Unavailable' : Number(value).toLocaleString('en', {maximumFractionDigits: 4});
  const token = (name) => getComputedStyle(shell).getPropertyValue(`--studio-${name}`).trim();
  const modality = (name) => ({a_features: 'Audio', audio: 'Audio', v_features: 'Video', video: 'Video', image: 'Image', t_features: 'Text', text: 'Text'}[name] || pretty(name));
  const color = (name, index = 0) => {
    const key = {a_features: 'audio', audio: 'audio', v_features: 'video', video: 'video', image: 'video', t_features: 'text-modality', text: 'text-modality'}[name];
    return token(key || ['audio', 'video', 'text-modality', 'positive', 'danger', 'series-6', 'series-7', 'series-8', 'series-9', 'series-10'][index % 10]);
  };
  const signature = (host) => [host.dataset.series, host.dataset.outputMetadata, host.dataset.start, host.dataset.end].join('|');
  const charts = () => [...state.charts.values()];
  const seek = (target) => {
    if (!state.video) return;

    const limit = Number.isFinite(state.video.duration) ? state.video.duration : Math.max(0, ...charts().map((c) => c.end));
    state.video.currentTime = Math.max(0, Math.min(limit, target));
    update();
  };
  const options = (select, entries, empty) => {
    const signature = JSON.stringify(entries);
    if (select.dataset.options === signature) return;

    const old = select.value;
    select.replaceChildren(...(entries.length ? entries : [['', empty]]).map(([value, label]) => new Option(label, value)));
    if (entries.some(([value]) => value === old)) select.value = old;

    select.disabled = !entries.length;
    select.dataset.options = signature;
  };
  const update = () => {
    state.time = Math.max(0, Number(state.video?.currentTime || 0));
    charts().forEach((chart) => {
      const axis = chart.plot._fullLayout?.xaxis;
      const cursor = chart.host.querySelector('.studio-playhead');
      if (!axis || !cursor) return;

      const x = axis._offset + axis.d2p(state.time);
      cursor.hidden = x < axis._offset || x > axis._offset + axis._length;
      cursor.style.left = `${x}px`;
      cursor.style.top = `${chart.plot._fullLayout.yaxis._offset}px`;
    });
    const panel = state.panel;
    if (!panel) return;

    panel.querySelector('[data-studio-current-time]').textContent = `${state.time.toFixed(2)} s`;
    const current = (item) => state.time >= item.start && state.time <= item.end;
    const predictionChart = charts().find((chart) => chart.kind === 'prediction');
    const selected = predictionChart?.groups[predictionChart.select.value] || [];
    const segments = state.segments.filter((item) => current(item) && (!predictionChart || selected.some((entry) => entry.output === item.output && entry.source === item.source)));
    const windows = [...new Set(segments.map((item) => `${item.start}:${item.end}`))];
    const windowSelect = panel.querySelector('[data-studio-window]');
    options(windowSelect, windows.map((key) => [key, `${key.split(':').join('–')} s`]), 'No interval at this time');
    const predictions = segments.filter((item) => `${item.start}:${item.end}` === windowSelect.value);
    const predictionBox = panel.querySelector('[data-studio-current-predictions]');
    predictionBox.innerHTML = predictions.length ? predictions.map((item) => `<div class="studio-segment-row"><span>${escape(pretty(item.output))}</span><strong>${number(item.value)}</strong></div>`).join('') : '<p class="studio-muted">No prediction interval at the current time.</p>';
    const samples = state.samples.filter(current);
    const sampleSelect = panel.querySelector('[data-studio-sample]');
    options(sampleSelect, samples.map((sample, index) => [String(index), `Sample ${sample.sample_id} · ${sample.start}–${sample.end} s`]), 'No sample at this time');
    const sample = samples[Number(sampleSelect.value)];
    const xaiBox = panel.querySelector('[data-studio-current-xai]');
    if (!sample) {
      xaiBox.innerHTML = `<p class="studio-muted">${state.samples.length ? 'No XAI sample at the current time.' : 'Temporal XAI is not linked to explicit sample intervals.'}</p>`;
      return;
    }

    const xaiChart = charts().find((chart) => chart.kind === 'xai');
    const output = xaiChart?.select.value || sample.baseline[0]?.[0];
    const outputLabel = xaiChart?.metadata[output]?.label || pretty(output || 'Output');
    const outputUnit = xaiChart?.metadata[output]?.unit || 'model units';
    const baseline = sample.baseline.find(([key]) => key === output)?.[1];
    const scale = Math.max(1e-9, ...sample.modalities.map((item) => Math.abs(item.delta.find(([key]) => key === output)?.[1] || 0)));
    xaiBox.innerHTML = `<p class="studio-baseline">${escape(outputLabel)} · Baseline <strong>${number(baseline)}</strong> ${escape(outputUnit)}</p>` + sample.modalities.map((item, index) => {
      const value = item.status === 'evaluated' ? item.delta.find(([key]) => key === output)?.[1] : null;
      const width = Number.isFinite(value) ? Math.abs(value) / scale * 48 : 0;
      return `<div class="studio-delta-row"><span>${escape(modality(item.name))}</span><span class="studio-delta-track"><span class="studio-delta-fill" style="left:${value < 0 ? 50 - width : 50}%;width:${width}%;background:${color(item.name, index)}"></span></span><strong class="studio-number">${value > 0 ? '+' : ''}${number(value)}</strong><span class="studio-delta-status">${escape(pretty(item.status))}${item.reason ? ` · ${escape(item.reason)}` : ''}</span></div>`;
    }).join('');
  };
  const draw = (chart) => {
    const entries = chart.groups[chart.select.value];
    const probability = chart.kind === 'prediction' && entries.some((entry) => entry.probability);
    const traces = entries.map((entry, index) => {
      const x = [], y = [], customdata = [];
      entry.points.forEach((point, windowIndex) => {
        if (!Number.isFinite(point.value)) return;

        const detail = [point.start, point.end, escape(point.sample_id ?? `window ${windowIndex + 1}`)];
        x.push(point.start, point.end, null);
        y.push(point.value, point.value, null);
        customdata.push(detail, detail, null);
      });
      return {
        type: 'scatter', mode: 'lines+markers', x, y, customdata, connectgaps: false,
        name: chart.kind === 'xai' ? modality(entry.source) : pretty(entry.output.split('.').at(-1)),
        line: {color: color(chart.kind === 'xai' ? entry.source : '', index), width: 2.5},
        marker: {size: 5, symbol: 'circle'},
        hovertemplate: '%{customdata[2]}<br>%{customdata[0]:.2f}–%{customdata[1]:.2f} s<br>%{y:.4f}<extra>%{fullData.name}</extra>',
      };
    });
    const unit = chart.kind === 'xai' ? `Signed delta · ${chart.metadata[chart.select.value]?.unit || 'model units'}` : probability ? 'Probability' : entries[0]?.points.find((point) => point.unit)?.unit || 'Value · unit unspecified';
    if (chart.kind === 'xai') {
      const metadata = chart.metadata[chart.select.value];
      chart.host.querySelector('.studio-chart-caption').textContent = metadata?.unit
        ? `Time (s) · Signed delta in ${metadata.unit}. Baseline − masked output; no probability transform.`
        : 'Time (s) · Original model output units; class names and units are unavailable without output metadata. No probability transform.';
    }

    chart.columns = Math.max(1, Math.floor((chart.plot.clientWidth - 76) / 100));
    const extra = Math.max(0, Math.ceil(traces.length / chart.columns) - 1) * 20;
    chart.plot.style.height = `${270 + extra}px`;
    const layout = {
      autosize: true, height: 270 + extra, margin: {l: 58, r: 18, t: 34 + extra, b: 48},
      paper_bgcolor: token('surface'), plot_bgcolor: token('surface'),
      font: {family: 'Inter, system-ui, sans-serif', size: 11, color: token('muted')},
      xaxis: {range: state.range || [chart.start, chart.end], title: {text: 'Time (s)', standoff: 8}, gridcolor: token('border'), zeroline: false},
      yaxis: {title: {text: unit, standoff: 8}, gridcolor: token('border'), zeroline: chart.kind === 'xai', zerolinecolor: token('muted'), zerolinewidth: 1.5, ...(probability ? {range: [0, 1], tickformat: '.0%'} : {rangemode: chart.kind === 'xai' ? 'tozero' : 'normal'})},
      legend: {orientation: 'h', x: 0, y: 1.04, yanchor: 'bottom', font: {size: 11}}, hovermode: 'closest', dragmode: 'zoom',
      uirevision: chart.select.value,
    };
    Plotly.react(chart.plot, traces, layout, {responsive: true, displaylogo: false, showTips: false, scrollZoom: false, modeBarButtonsToRemove: ['select2d', 'lasso2d', 'toImage']}).then(update);
  };
  const bind = () => {
    const status = shell.querySelector('#studio-status');
    if (status) {
      const text = status.textContent.trim();
      status.dataset.phase = text.startsWith('Running') ? 'running' : text.startsWith('Failed') ? 'error' : text.includes('complete') ? 'complete' : 'ready';
      status.setAttribute('role', 'status');
    }

    const video = shell.querySelector('#studio-video video');
    if (video !== state.video) {
      state.video?.removeEventListener('timeupdate', update);
      state.video?.removeEventListener('seeking', update);
      state.video = video;
      video?.addEventListener('timeupdate', update);
      video?.addEventListener('seeking', update);
      update();
    }

    state.charts.forEach((chart, host) => {
      if (host.isConnected && chart.signature === signature(host)) return;

      chart.resize.disconnect();
      window.removeEventListener('pointerup', chart.pointerUp, true);
      Plotly.purge(chart.plot);
      state.charts.delete(host);
      if (!state.charts.size) state.range = null;
    });
    shell.querySelectorAll('[data-studio-chart]').forEach((host) => {
      if (state.charts.has(host)) return;

      if (!window.Plotly) {
        host.querySelector('[data-studio-plot]').textContent = 'Plotly could not load. Restart Studio with its optional dependencies installed.';
        return;
      }

      const chart = {host, signature: signature(host), kind: host.dataset.studioChart, start: Number(host.dataset.start), end: Number(host.dataset.end), groups: {}, plot: host.querySelector('[data-studio-plot]'), metadata: JSON.parse(host.dataset.outputMetadata || '{}'), select: host.querySelector('[data-studio-output], [data-studio-xai-output]')};
      const data = JSON.parse(host.dataset.series);
      Object.entries(data).forEach(([source, outputs]) => Object.entries(outputs).forEach(([output, points]) => {
        const probability = points.some((point) => point.probability) || /prob/.test(output);
        const task = probability && output.includes('.') ? output.split('.').slice(0, -1).join('.') : output;
        const key = chart.kind === 'xai' ? output : `${task}|${probability ? 'probability' : 'value'}`;
        (chart.groups[key] ||= []).push({source, output, points, probability});
      }));
      options(chart.select, Object.keys(chart.groups).map((key) => [key, pretty(key.split('|')[0])]), 'No outputs');
      if (chart.kind === 'xai') {
        const taskSelect = host.querySelector('[data-studio-xai-task]');
        const tasks = {};
        Object.keys(chart.groups).forEach((output) => {
          const task = chart.metadata[output]?.task || (output.includes('.') ? pretty(output.split('.')[0]) : 'Model outputs');
          (tasks[task] ||= []).push([output, chart.metadata[output]?.label || pretty(output)]);
        });
        options(taskSelect, Object.keys(tasks).map((task) => [task, task]), 'No tasks');
        options(chart.select, tasks[taskSelect.value], 'No outputs');
        taskSelect.onchange = () => {
          options(chart.select, tasks[taskSelect.value], 'No outputs');
          draw(chart);
        };
      }

      state.charts.set(host, chart);
      draw(chart);
      chart.select.onchange = () => draw(chart);
      chart.plot.on('plotly_relayout', (event) => {
        if (state.relayout) return;

        let range = event['xaxis.range'] || (event['xaxis.range[0]'] != null ? [event['xaxis.range[0]'], event['xaxis.range[1]']] : null);
        if (event['xaxis.autorange']) range = [chart.start, chart.end];

        if (!range) return;

        state.range = range;
        state.relayout = true;
        Promise.all(charts().map((other) => Plotly.relayout(other.plot, {'xaxis.range': range}))).finally(() => {state.relayout = false; update();});
      });
      chart.plot.tabIndex = 0;
      chart.plot.addEventListener('keydown', (event) => {
        if (event.key === 'ArrowLeft' || event.key === 'ArrowRight') {
          event.preventDefault();
          seek(state.time + (event.key === 'ArrowRight' ? 0.1 : -0.1));
        }
      });
      let pointer;
      chart.plot.addEventListener('pointerdown', (event) => {pointer = [event.clientX, event.clientY];}, true);
      chart.pointerUp = (event) => {
        const down = pointer;
        pointer = null;
        if (!down || Math.hypot(event.clientX - down[0], event.clientY - down[1]) > 4 || event.target.closest('.legend, .modebar')) return;

        const rect = chart.plot.getBoundingClientRect();
        const axis = chart.plot._fullLayout.xaxis;
        const plotLeft = axis._offset;
        const x = event.clientX - rect.left - plotLeft;
        const y = event.clientY - rect.top;
        if (x >= 0 && x <= axis._length && y >= chart.plot._fullLayout.yaxis._offset && y <= rect.height - 48) seek(axis.p2d(x));
      };
      window.addEventListener('pointerup', chart.pointerUp, true);
      chart.resize = new ResizeObserver(() => {
        const columns = Math.max(1, Math.floor((chart.plot.clientWidth - 76) / 100));
        if (columns !== chart.columns) draw(chart);
        else Plotly.Plots.resize(chart.plot).then(update);
      });
      chart.resize.observe(chart.plot);
    });
    const panel = shell.querySelector('[data-studio-current-panel]');
    if (panel !== state.panel || panel?.dataset.studioSegments !== state.segmentSignature || panel?.dataset.studioXai !== state.sampleSignature) {
      state.segmentSignature = panel?.dataset.studioSegments;
      state.sampleSignature = panel?.dataset.studioXai;
      state.panel = panel;
      state.segments = JSON.parse(panel?.dataset.studioSegments || '[]');
      state.samples = JSON.parse(panel?.dataset.studioXai || '[]');
      panel?.querySelectorAll('select').forEach((select) => {select.onchange = update;});
      update();
    }
  };
  const themeButton = shell.querySelector('[data-studio-theme]');
  const applyTheme = () => {
    if (themeButton) themeButton.textContent = document.documentElement.classList.contains('dark') || document.body.classList.contains('dark') ? 'Light theme' : 'Dark theme';

    charts().forEach(draw);
  };
  themeButton?.addEventListener('click', () => {
    const dark = !(document.documentElement.classList.contains('dark') || document.body.classList.contains('dark'));
    document.documentElement.classList.toggle('dark', dark);
    document.body.classList.toggle('dark', dark);
    applyTheme();
  });
  let queued = false;
  state.observer = new MutationObserver(() => {
    if (queued) return;

    queued = true;
    requestAnimationFrame(() => {queued = false; bind();});
  });
  state.observer.observe(shell, {childList: true, subtree: true, attributes: true, attributeFilter: ['data-series', 'data-output-metadata', 'data-start', 'data-end', 'data-studio-segments', 'data-studio-xai']});
  bind();
  applyTheme();
}
