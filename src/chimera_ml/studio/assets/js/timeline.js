() => {
  const shell = document.querySelector('.gradio-container');
  if (!shell || shell.__chimeraStudioSync) return;

  const state = shell.__chimeraStudioSync = {charts: [], mode: 'aggregated', range: null, time: 0, rawID: null, follow: true, revision: 0};
  const token = name => getComputedStyle(shell).getPropertyValue(`--studio-${name}`).trim();
  const escape = value => String(value ?? '').replace(/[&<>"']/g, char => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[char]));
  const pretty = name => String(name).replaceAll('_', ' ').replace(/^./, c => c.toUpperCase());
  const number = (value, probability = false) => !Number.isFinite(value) ? 'Unavailable' : probability ? `${(value * 100).toFixed(1)}%` : value.toLocaleString('en', {maximumFractionDigits: 3});
  const modality = name => ({audio: 'Audio', a_features: 'Audio', video: 'Video', image: 'Image', v_features: 'Video', text: 'Text', t_features: 'Text'}[name] || pretty(name));
  const color = (name, index) => token(({audio: 'audio', a_features: 'audio', video: 'video', image: 'video', v_features: 'video', text: 'text-modality', t_features: 'text-modality'})[name] || ['audio', 'video', 'text-modality', 'positive', 'danger', 'series-6', 'series-7'][index % 7]);
  const query = name => state.host?.querySelector(`[data-studio-${name}]`);
  const options = (select, entries, empty = 'No outputs') => {
    if (!select) return;

    const signature = JSON.stringify(entries);
    if (select.dataset.options === signature) return;

    const previous = select.value;
    select.replaceChildren(...(entries.length ? entries : [['', empty]]).map(([value, label]) => new Option(label, String(value))));
    if (entries.some(([value]) => String(value) === previous)) select.value = previous;

    select.disabled = !entries.length;
    select.dataset.options = signature;
  };
  const prediction = () => state.data?.predictions[Number(query('output')?.value)];
  const explanation = () => state.data?.xai[Number(query('xai-output')?.value)];
  const contains = record => record.start === record.end ? Math.abs(state.time - record.start) < 1e-7 : state.time >= record.start && (state.time < record.end || state.time === record.end && record.end === state.data.final_boundary);
  const recordID = (record, index) => record.sample_id == null ? `anonymous:${index}` : `id:${record.sample_id}`;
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
    Promise.all(state.charts.filter(chart => chart.plot._fullLayout).map(chart => Plotly.relayout(chart.plot, {'xaxis.range': state.range}))).finally(() => {
      if (revision === state.revision) state.relayout = false;

      update();
    });
  };
  const update = () => {
    const previousTime = state.time;
    state.time = Math.max(0, Number(state.video?.currentTime || 0));
    if (!state.host) return;

    const range = state.range || [0, state.duration];
    if (state.follow && state.time !== previousTime && !state.relayout && (state.time < range[0] || state.time > range[1])) {
      const width = range[1] - range[0];
      setRange([state.time, state.time + width]);
    }

    state.charts.forEach(chart => {
      const axis = chart.plot._fullLayout?.xaxis;
      const cursor = chart.plot.parentElement.querySelector('.studio-playhead');
      if (!axis) return;

      const x = axis._offset + axis.d2p(state.time);
      cursor.hidden = x < axis._offset || x > axis._offset + axis._length;
      cursor.style.left = `${x}px`;
      cursor.style.top = `${chart.plot._fullLayout.yaxis._offset}px`;
      cursor.style.bottom = '42px';
    });
    query('time').textContent = `${state.time.toFixed(2)} s`;
    query('current-time').textContent = `${state.time.toFixed(2)} s`;
    query('range').textContent = `${range[0].toFixed(2)}–${range[1].toFixed(2)} s · ${(state.duration / (range[1] - range[0])).toFixed(1)}×`;
    query('pan').value = state.duration > range[1] - range[0] ? range[0] / (state.duration - (range[1] - range[0])) : 0;
    query('pan').disabled = range[1] - range[0] >= state.duration;
    query('playhead').max = state.duration;
    query('playhead').value = state.time;
    query('seek').max = state.duration;
    const pred = prediction(), xai = explanation();
    const raw = state.mode === 'raw';
    state.host.querySelectorAll('[data-studio-raw-control]').forEach(element => {element.hidden = !raw;});
    const predRecords = (pred?.[state.mode] || []).filter(contains);
    const xaiRecords = Object.values(xai?.modalities || {}).flatMap(item => item[state.mode]).filter(contains);
    const activeIDs = new Set([...predRecords, ...xaiRecords].filter(item => item.sample_id != null).map(item => `id:${item.sample_id}`));
    if (!activeIDs.has(state.rawID) && !String(state.rawID).startsWith('anonymous:')) state.rawID = activeIDs.values().next().value || (predRecords.length ? recordID(predRecords[0], 0) : null);

    const windowEntries = predRecords.map((record, index) => [recordID(record, index), `${record.sample_id == null ? 'Unlinked window' : `Sample ${record.sample_id}`} · ${record.start}–${record.end} s`]);
    const sampleEntries = [...new Map(xaiRecords.map((record, index) => [recordID(record, index), `${record.sample_id == null ? 'Unlinked sample' : `Sample ${record.sample_id}`} · ${record.start}–${record.end} s`])).entries()];
    options(query('window'), windowEntries, 'No active window');
    options(query('sample'), sampleEntries, 'No active sample');
    for (const select of [query('window'), query('sample')]) {
      if (state.rawID && [...select.options].some(option => option.value === state.rawID)) select.value = state.rawID;
      else select.selectedIndex = -1;
    }

    const shown = raw ? predRecords.filter((record, index) => recordID(record, index) === (state.rawID || query('window').value)) : predRecords;
    query('current-predictions').innerHTML = shown.length ? shown.map(record => {
      const finite = Object.entries(record.values).filter(([, value]) => Number.isFinite(value));
      const winner = pred.probability && finite.length ? finite.reduce((a, b) => b[1] > a[1] ? b : a)[0] : null;
      return `<p class="studio-baseline">${record.start}–${record.end} s${raw ? '' : ` · ${record.active_count} active · ${record.valid_count} valid samples`}${winner ? ` · ${escape(pred.labels[winner])}` : ''}</p>` + Object.entries(record.values).map(([output, value]) => `<div class="studio-segment-row"><span>${escape(pred.labels[output])}</span><strong>${number(value, pred.probability)}${pred.probability ? '' : ` ${escape(pred.unit)}`}</strong></div>`).join('');
    }).join('') : '<p class="studio-muted">No prediction observation at this time for the selected sample.</p>';
    query('current-text').textContent = (state.data.texts || []).filter(item => contains({start: item.start_sec ?? item.start, end: item.end_sec ?? item.end})).map(item => item.text || '').filter(Boolean).join('\n');
    const rows = Object.entries(xai?.modalities || {}).flatMap(([name, item]) => item[state.mode].filter(contains).filter((record, index) => !raw || recordID(record, index) === state.rawID).map(record => ({name, record, value: (!raw || record.status === 'evaluated') ? record.values[xai.output] : null})));
    const scale = Math.max(1e-9, ...rows.map(row => Math.abs(row.value || 0)));
    query('current-xai').innerHTML = rows.length ? `<p class="studio-baseline">${escape(xai.label)} · ${escape(xai.unit)} · ${escape(xai.policy)}</p>` + rows.map(({name, record, value}, index) => {
      const width = Number.isFinite(value) ? Math.abs(value) / scale * 48 : 0;
      const baseline = record.baseline?.[xai.output], ablated = record.ablated?.[xai.output];
      const statuses = raw ? [{status: record.status, reason: record.reason}] : record.statuses;
      const details = statuses.map(item => `${pretty(item.status)}${item.reason ? `: ${item.reason}` : ''}`).join('; ');
      return `<div class="studio-delta-row"><span>${escape(modality(name))}</span><span class="studio-delta-track"><span class="studio-delta-fill" style="left:${value < 0 ? 50 - width : 50}%;width:${width}%;background:${color(name, index)}"></span></span><strong>${value > 0 ? '+' : ''}${number(value, xai.unit === 'probability')}</strong><span class="studio-delta-status">${record.start}–${record.end} s · ${raw ? escape(details) : `${record.valid_count}/${record.active_count} valid samples${details ? ` · ${escape(details)}` : ''}`}<br>Baseline ${number(baseline, xai.unit === 'probability')} · Ablated ${number(ablated, xai.unit === 'probability')} ${escape(xai.unit)}</span></div>`;
    }).join('') : '<p class="studio-muted">No XAI observation at this time for the selected sample.</p>';
  };
  const draw = chart => {
    const pred = prediction(), xai = explanation();
    let entries = [], unit, probability = false;
    if (chart.kind === 'audio') {
      const peaks = state.data.waveform.peaks || [];
      const x = [], y = [];
      peaks.forEach(([start, end, low, high]) => {x.push((start + end) / 2, (start + end) / 2, null); y.push(low, high, null);});
      entries = [{x, y, type: 'scatter', mode: 'lines', line: {color: token('audio'), width: 1}, name: 'Audio', hovertemplate: '%{x:.2f} s<br>Amplitude %{y:.3f}<extra>Audio envelope</extra>'}];
      unit = 'Amplitude';
      query('audio-status').textContent = state.data.waveform.status || 'No audio available.';
    } else {
      const streams = chart.kind === 'prediction' ? Object.keys(pred?.labels || {}).map(output => ({name: pred.labels[output], output, records: pred[state.mode]})) : Object.entries(xai?.modalities || {}).map(([name, item]) => ({name: modality(name), modality: name, output: xai.output, records: item[state.mode]}));
      probability = chart.kind === 'prediction' && pred?.probability;
      unit = chart.kind === 'prediction' ? pred?.unit || 'Value' : `Signed delta · ${xai?.unit || 'model units'}`;
      entries = streams.map((stream, index) => {
        const x = [], y = [], customdata = [];
        stream.records.forEach(record => {
          const value = record.values[stream.output];
          if (!Number.isFinite(value) || state.mode === 'raw' && record.status && record.status !== 'evaluated') return;

          const detail = [record.start, record.end, state.mode === 'raw' ? `Sample ${escape(record.sample_id ?? 'unlinked')}` : `${record.valid_count}/${record.active_count} valid samples`];
          x.push(record.start); y.push(value); customdata.push(detail);
          if (record.end !== record.start) {x.push(record.end); y.push(value); customdata.push(detail);}

          x.push(null); y.push(null); customdata.push(null);
        });
        return {type: 'scatter', mode: 'lines+markers', x, y, customdata, name: stream.name, connectgaps: false, line: {color: color(stream.modality, index), width: 2.5}, marker: {size: 4}, hovertemplate: `%{customdata[2]}<br>%{customdata[0]:.2f}–%{customdata[1]:.2f} s<br>%{y:${probability ? '.1%' : '.4f'}} ${escape(probability ? '' : unit)}<extra>%{fullData.name}</extra>`};
      });
    }

    chart.columns = Math.max(1, Math.floor((chart.plot.clientWidth - 96) / 110));
    const extra = Math.max(0, Math.ceil(entries.length / chart.columns) - 1) * 22;
    const audio = chart.kind === 'audio';
    const height = audio ? 150 : 260 + extra;
    const layout = {autosize: true, height, margin: {l: 76, r: 20, t: audio ? 12 : 36 + extra, b: 42}, paper_bgcolor: token('surface'), plot_bgcolor: token('surface'), font: {family: 'system-ui, sans-serif', size: 11, color: token('muted')}, xaxis: {range: state.range || [0, state.duration], title: {text: 'Time (s)'}, gridcolor: token('border'), zeroline: false, automargin: false}, yaxis: {title: {text: unit, standoff: 8}, fixedrange: true, automargin: false, gridcolor: token('border'), zeroline: true, zerolinecolor: token('muted'), ...(probability ? {range: [0, 1], tickformat: '.0%'} : audio ? {range: [-1, 1].map(sign => sign * Math.max(0.0001, ...state.data.waveform.peaks.flatMap(peak => [Math.abs(peak[2]), Math.abs(peak[3])])) * 1.1), fixedrange: true} : {rangemode: chart.kind === 'xai' ? 'tozero' : 'normal'})}, showlegend: !audio, legend: {orientation: 'h', x: 0, y: 1.04, yanchor: 'bottom'}, hovermode: 'closest', dragmode: query('drag').value, uirevision: `${state.mode}:${query('output').value}:${query('xai-output').value}`};
    chart.plot.style.height = `${height}px`;
    return Plotly.react(chart.plot, entries, layout, {displayModeBar: false, showTips: false, responsive: true, scrollZoom: false}).then(update);
  };
  const redraw = () => {
    query('prediction-caption').textContent = state.mode === 'aggregated' ? 'Exact interval means · shared valid samples for each class distribution · gaps remain missing.' : 'Original windows · select an explicit sample ID in Current segment · gaps remain missing.';
    const xai = explanation();
    query('xai-caption').textContent = `Signed delta = baseline − ablated · ${xai?.unit || 'original model units, unspecified'} · ${xai?.policy || 'unknown policy'} · valid counts are shown per modality. No probability transform.`;
    state.charts.forEach(draw);
  };
  const updateXai = () => {
    options(query('xai-output'), state.data.xai.map((item, index) => [index, state.data.xai.filter(other => other.output === item.output).length > 1 ? `${item.label} · ${item.unit} · ${item.policy}` : item.label]).filter(([index]) => state.data.xai[index].task === query('xai-task').value));
    redraw();
  };
  const playback = () => {
    update();
    if (state.video && !state.video.paused) state.frame = requestAnimationFrame(playback);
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
      for (const event of ['timeupdate', 'seeking', 'loadedmetadata']) state.video?.removeEventListener(event, update);

      state.video?.removeEventListener('play', playback);
      cancelAnimationFrame(state.frame);
      state.video = video;
      for (const event of ['timeupdate', 'seeking', 'loadedmetadata']) video?.addEventListener(event, update);

      video?.addEventListener('play', playback);
    }

    const host = shell.querySelector('[data-studio-workspace]');
    if (!host || host === state.host && host.dataset.studioWorkspace === state.signature) return;

    state.charts.forEach(chart => {
      chart.resize.disconnect();
      window.removeEventListener('pointerup', chart.pointerUp, true);
      Plotly.purge(chart.plot);
    });
    state.charts = [];
    state.host = host;
    state.signature = host.dataset.studioWorkspace;
    state.data = JSON.parse(state.signature);
    state.duration = Math.max(0.01, state.data.duration);
    state.range = [0, state.duration];
    state.rawID = null;
    state.mode = 'aggregated';
    state.follow = true;
    query('mode').value = state.mode;
    query('follow').checked = true;
    options(query('output'), state.data.predictions.map((item, index) => [index, `${item.label} · ${item.unit === 'probability' ? '%' : item.unit}`]));
    options(query('xai-task'), [...new Set(state.data.xai.map(item => item.task))].map(task => [task, task]));
    options(query('xai-output'), state.data.xai.map((item, index) => [index, state.data.xai.filter(other => other.output === item.output).length > 1 ? `${item.label} · ${item.unit} · ${item.policy}` : item.label]).filter(([index]) => state.data.xai[index].task === query('xai-task').value));
    host.querySelectorAll('[data-studio-plot]').forEach(plot => {
      const chart = {plot, kind: plot.dataset.studioPlot};
      state.charts.push(chart);
      draw(chart).then(() => {
        plot.on('plotly_relayout', event => {
          if (state.relayout) return;

          const range = event['xaxis.range'] || (event['xaxis.range[0]'] != null ? [event['xaxis.range[0]'], event['xaxis.range[1]']] : null);
          if (event['xaxis.autorange']) setRange([0, state.duration]);
          else if (range) setRange(range);
        });
      });
      let pointer;
      plot.onpointerdown = event => {pointer = [event.clientX, event.clientY];};
      chart.pointerUp = event => {
        const down = pointer; pointer = null;
        if (!down || Math.hypot(event.clientX - down[0], event.clientY - down[1]) > 4 || event.target.closest('.legend')) return;

        const rect = plot.getBoundingClientRect(), axis = plot._fullLayout?.xaxis;
        if (!axis) return;

        const x = event.clientX - rect.left - axis._offset, y = event.clientY - rect.top;
        if (x >= 0 && x <= axis._length && y >= plot._fullLayout.yaxis._offset && y <= rect.height - 42) seek(axis.p2d(x));
      };
      window.addEventListener('pointerup', chart.pointerUp, true);
      plot.tabIndex = 0;
      plot.onkeydown = event => {
        if (['ArrowLeft', 'ArrowRight'].includes(event.key)) {event.preventDefault(); seek(state.time + (event.key === 'ArrowRight' ? 0.1 : -0.1));}
      };
      chart.resize = new ResizeObserver(() => {
        if (!plot._fullLayout) return;

        const columns = Math.max(1, Math.floor((plot.clientWidth - 96) / 110));
        if (columns !== chart.columns) draw(chart);
        else Plotly.Plots.resize(plot).then(update);
      });
      chart.resize.observe(plot);
    });
    query('mode').onchange = event => {state.mode = event.target.value; redraw();};
    query('output').onchange = redraw;
    query('xai-task').onchange = updateXai;
    query('xai-output').onchange = redraw;
    query('drag').onchange = redraw;
    query('follow').onchange = event => {state.follow = event.target.checked; update();};
    query('window').onchange = event => {state.rawID = event.target.value; update();};
    query('sample').onchange = event => {state.rawID = event.target.value; update();};
    query('go').onclick = () => seek(Number(query('seek').value));
    query('seek').onkeydown = event => {if (event.key === 'Enter') seek(Number(event.target.value));};
    query('playhead').oninput = event => seek(Number(event.target.value));
    query('pan').oninput = event => {
      const width = state.range[1] - state.range[0], start = Number(event.target.value) * (state.duration - width);
      setRange([start, start + width]);
    };
    query('reset').onclick = () => setRange([0, state.duration]);
    host.querySelectorAll('[data-studio-zoom]').forEach(button => {button.onclick = () => {
      const center = (state.range[0] + state.range[1]) / 2, half = (state.range[1] - state.range[0]) * (button.dataset.studioZoom === 'in' ? 0.25 : 1);
      setRange([center - half, center + half]);
    };});
    redraw();
  };
  const themeButton = shell.querySelector('[data-studio-theme]');
  const applyTheme = () => {
    if (themeButton) themeButton.textContent = document.documentElement.classList.contains('dark') || document.body.classList.contains('dark') ? 'Light theme' : 'Dark theme';

    if (state.host) redraw();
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
  state.observer.observe(shell, {childList: true, subtree: true, attributes: true, attributeFilter: ['data-studio-workspace']});
  bind();
  applyTheme();
}
