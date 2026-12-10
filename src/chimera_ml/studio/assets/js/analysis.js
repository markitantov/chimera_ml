// Render the task selectors and segment details from the current workspace.
function renderStudioAnalysisControls({
  state, options, query, task, taskLabel, groupLabel, xaiLabel, unitLabel, records, recordID, summary, number, t, escape, seek, update
}) {
    const taskNames = state.tasks.map(item => item.prediction === undefined
      ? (item.task ? taskLabel(item) : t('result.model_outputs')) + ' (' + t('filter.xai_only') + ')'
      : groupLabel(state.data.predictions[item.prediction]));
    const taskOptions = taskNames.map((name, index) => {
      const item = state.data.predictions[state.tasks[index].prediction];
      return !item || taskNames.indexOf(name) === taskNames.lastIndexOf(name)
        ? name : name + ' (' + (item.probability ? '%' : unitLabel(item.unit)) + ')';
    });
    options(query('output'), taskOptions.map((name, index) => [
      state.tasks[index].id, taskOptions.indexOf(name) === taskOptions.lastIndexOf(name) ? name : name + ' #' + (index + 1)
    ]));
    const explanations = task()?.explanations || [];
    const outputLabels = explanations.map(index => xaiLabel(state.data.xai[index]));
    const outputOptions = explanations.map((index, position) => {
      const item = state.data.xai[index], label = outputLabels[position];
      return outputLabels.indexOf(label) === outputLabels.lastIndexOf(label)
        ? label : label + ' (' + unitLabel(item.unit) + ', ' + item.policy + ')';
    });
    options(query('xai-output'), explanations.map((index, position) => [
      index, outputOptions.indexOf(outputOptions[position]) === outputOptions.lastIndexOf(outputOptions[position])
        ? outputOptions[position] : outputOptions[position] + ' #' + (position + 1)
    ]));
    const list = query('segments');
    const scroll = list.scrollTop;
    list.replaceChildren(...records().map((record, index) => {
      const button = document.createElement('button');
      button.type = 'button';
      button.dataset.segmentId = recordID(record, index);
      button.innerHTML = '<strong>' + t('segment.segment') + ' ' + (index + 1) + '</strong><span>' + escape(summary(record)) + '</span><small>' + number(record.start) + '–' + number(record.end) + ' ' + t('unit.s') + '</small>';
      button.onclick = () => {state.rawID = recordID(record, index); seek(record.start); update();};
      return button;
    }));
    if (!list.children.length) list.textContent = t('segment.no_segments');

    list.scrollTop = scroll;
}

function updateStudioSegments({
  state, previousTime, records, contains, recordID, prediction, explanation, query,
  summary, predictionLabel, xaiLabel, unitLabel, xaiStatus, number, modality, color, t, escape
}) {
    const all = records();
    const point = all.findIndex(record => record.start === record.end && contains(record));
    if (point >= 0 && state.time !== previousTime) state.rawID = recordID(all[point], point);

    const selected = all.find((record, index) => recordID(record, index) === state.rawID);
    if (!selected || !contains(selected)) {
      const index = all.findIndex(contains);
      state.rawID = index >= 0 ? recordID(all[index], index) : null;
    }

    query('segments').querySelectorAll('[data-segment-id]').forEach(button => {
      const current = button.dataset.segmentId === state.rawID;
      if (button.getAttribute('aria-current') !== String(current)) button.setAttribute('aria-current', String(current));
    });
    const pred = prediction(), xai = explanation(), raw = state.mode === 'raw';
    const shown = (pred?.[state.mode] || []).filter((record, index) => contains(record) && recordID(record, index) === state.rawID);
    const selectedIndex = all.findIndex((record, index) => recordID(record, index) === state.rawID);
    query('segment-heading').textContent = selectedIndex < 0 ? t('segment.no_segments') : t('segment.segment') + ' ' + (selectedIndex + 1) + ' (' + number(all[selectedIndex].start) + '–' + number(all[selectedIndex].end) + ' ' + t('unit.s') + ')';
    const predictionHTML = shown.length ? shown.map(record => {
      const heading = '<p class="studio-baseline">' + escape(summary(record)) + (raw ? '' : '<br>' + record.active_count + ' ' + t('chart.active') + ', ' + record.valid_count + ' ' + t('chart.valid_samples')) + '</p>';
      return heading + Object.entries(record.values).map(([output, value]) => pred.probability
        ? '<div class="studio-probability-row"><span>' + escape(predictionLabel(pred, output)) + '</span><span class="studio-probability-track"><span style="width:' + (Number.isFinite(value) ? value * 100 : 0) + '%"></span></span><strong title="' + number(value, true) + '">' + number(value, true) + '</strong></div>'
        : '<div class="studio-segment-row"><span>' + escape(predictionLabel(pred, output)) + '</span><strong title="' + number(value) + '">' + number(value) + ' ' + escape(unitLabel(pred.unit)) + '</strong></div>').join('');
    }).join('') : '<p class="studio-muted">' + t('segment.no_prediction') + '</p>';
    if (query('current-predictions').innerHTML !== predictionHTML) query('current-predictions').innerHTML = predictionHTML;

    const text = (state.data.texts || []).filter(contains).map(item => item.text || '').filter(Boolean).join('\n');
    if (query('current-text').textContent !== text) query('current-text').textContent = text;

    const rows = Object.entries(xai?.modalities || {}).flatMap(([name, item]) => item[state.mode].filter((record, index) => contains(record) && recordID(record, index) === state.rawID).map(record => ({name, record, value: (!raw || record.status === 'evaluated') ? record.values[xai.output] : null})));
    const scale = Math.max(1e-9, ...rows.map(row => Math.abs(row.value || 0)));
    const xaiHTML = rows.length ? '<p class="studio-baseline">' + escape(xaiLabel(xai)) + '<br>' + escape(unitLabel(xai.unit)) + ', ' + escape(xai.policy) + '</p>' + rows.map(({name, record, value}, index) => {
      const width = Number.isFinite(value) ? Math.abs(value) / scale * 48 : 0;
      const influence = (value >= .005 ? '+' : '') + number(value);
      const baseline = record.baseline?.[xai.output], ablated = record.ablated?.[xai.output];
      const statuses = raw ? [{status: record.status, reason: record.reason}] : record.statuses;
      const details = statuses.map(item => xaiStatus(item.status) + (item.reason ? ': ' + (xaiStatus(item.reason.toLowerCase().replaceAll(' ', '_'), item.reason)) : '')).join('; ');
      return '<div class="studio-delta-row"><span>' + escape(modality(name)) + '</span><span class="studio-delta-track"><span class="studio-delta-fill" style="left:' + (value < 0 ? 50 - width : 50) + '%;width:' + width + '%;background:' + color(name, index) + '"></span></span><strong title="' + influence + '">' + influence + '</strong><span class="studio-delta-status">' + number(record.start) + '–' + number(record.end) + ' ' + t('unit.s') + '<br>' + (raw ? escape(details) : record.valid_count + '/' + record.active_count + ' ' + t('chart.valid_samples') + (details ? '<br>' + escape(details) : '')) + '<br>' + t('chart.baseline') + ' ' + number(baseline) + ', ' + t('chart.ablated') + ' ' + number(ablated) + ' ' + escape(unitLabel(xai.unit)) + '</span></div>';
    }).join('') : '<p class="studio-muted">' + t('segment.no_xai') + '</p>';
    if (query('current-xai').innerHTML !== xaiHTML) query('current-xai').innerHTML = xaiHTML;
}
