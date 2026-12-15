// Render the selected series while retaining viewport and legend state.
function createStudioChartRenderer({
  state, query, prediction, explanation, records, recordID, setRange, update,
  t, predictionLabel, unitLabel, modality, number, token, escape, color
}) {
  const axisTitleFont = {family: 'system-ui, sans-serif', size: 14};
  const axisTitleMeasure = document.createElement('canvas').getContext('2d');
  axisTitleMeasure.font = axisTitleFont.size + 'px ' + axisTitleFont.family;
  const wrapAxisTitle = (title, height, margin) => {
    // The title sits beside the plot, centered on its Y axis.
    const availableWidth = height - Math.abs(margin.t - margin.b) - 6;
    const lines = [];
    for (const word of title.split(' ')) {
      const current = lines.at(-1);
      const candidate = current ? current + ' ' + word : word;
      if (current && axisTitleMeasure.measureText(candidate).width <= availableWidth) {
        lines[lines.length - 1] = candidate;
      } else {
        lines.push(word);
      }
    }

    return lines.map(escape).join('<br>');
  };
  const draw = chart => {
    const revision = chart.drawRevision = (chart.drawRevision || 0) + 1;
    const pred = prediction(), xai = explanation();
    const streams = chart.kind === 'prediction' ? Object.keys(pred?.[state.mode]?.length ? pred.labels : {}).map(output => ({name: predictionLabel(pred, output), output, records: pred[state.mode]})) : Object.entries(xai?.modalities || {}).map(([name, item]) => ({name: modality(name), modality: name, output: xai.output, records: item[state.mode]}));
    const probability = chart.kind === 'prediction' && pred?.probability;
    const unit = unitLabel((chart.kind === 'prediction' ? pred?.unit : xai?.unit) || 'model units');
    const axisTitle = chart.kind === 'prediction'
      ? (pred ? (probability ? t('chart.probability') + ', %' : predictionLabel(pred, Object.keys(pred.labels)[0]) + (pred.unit === 'unit unspecified' ? '' : ', ' + unit)) : t('chart.value'))
      : t('chart.influence');
    const hoverUnit = chart.kind === 'xai' ? t('chart.signed_delta') + ', ' + unit : unit;
    const entries = streams.map((stream, index) => {
      const x = [], y = [], customdata = [], points = [];
      const raw = state.mode === 'raw';
      let previousEnd;
      stream.records.forEach((record, recordIndex) => {
        const value = record.values[stream.output];
        if (!Number.isFinite(value) || state.mode === 'raw' && record.status && record.status !== 'evaluated') return;

        const segmentIndex = records().findIndex((sample, index) => recordID(sample, index) === recordID(record, recordIndex) && sample.start === record.start && sample.end === record.end);
        const segment = segmentIndex >= 0 ? t('segment.segment') + ' ' + (segmentIndex + 1) : t('chart.unlinked_sample');
        const interval = number(record.start) + '–' + number(record.end) + ' ' + t('unit.s');
        const formatted = chart.kind === 'xai' ? t('chart.influence') + ': ' + number(value)
          : probability ? t('chart.probability') + ': ' + number(value, true) : number(value) + ' ' + unit;
        const detail = [record.start, record.end, segment, escape(interval), escape(formatted)];
        if (!raw && record.start === record.end) {
          points.push([record.start, value, detail]);
          return;
        }

        if (!raw && previousEnd !== undefined && previousEnd !== record.start) {
          x.push(null); y.push(null); customdata.push(null);
        }

        x.push(record.start); y.push(value); customdata.push(detail);
        if (record.end !== record.start) {x.push(record.end); y.push(value); customdata.push(detail);}

        if (raw) {
          x.push(null); y.push(null); customdata.push(null);
        }
        previousEnd = record.end;
      });
      // Keep isolated observations out of the step path, even on a shared boundary.
      const markerSize = raw ? 6 : x.map(() => 0);
      for (const [time, value, detail] of points) {
        x.push(null, time); y.push(null, value); customdata.push(null, detail);
        markerSize.push(0, 6);
      }

      const key = (chart.kind === 'prediction' ? query('output').value : query('xai-output').value) + '-' + index;
      return {type: 'scatter', mode: raw || points.length ? 'lines+markers' : 'lines', x, y, customdata, name: stream.name, uid: key, visible: chart.hidden.has(key) ? 'legendonly' : true, connectgaps: false, line: {color: color(stream.modality, index), width: 2, shape: raw ? 'linear' : 'hv', simplify: raw}, marker: {size: markerSize, line: {color: token('surface'), width: 1}}, hovertemplate: '<b>' + escape(stream.name) + '</b><br>%{customdata[2]}<br>%{customdata[3]}<br>%{customdata[4]}<extra></extra>'};
    });
    chart.plot.closest('.studio-chart-section').querySelector('h3').title = chart.kind === 'xai' ? hoverUnit : axisTitle;
    const empty = chart.plot.parentElement.querySelector('.studio-chart-empty');
    empty.hidden = Boolean(streams.length);
    empty.textContent = t(chart.kind === 'prediction' ? 'chart.no_prediction' : 'chart.no_xai');
    const wrap = chart.plot.parentElement;
    chart.width = wrap.clientWidth;
    chart.height = wrap.clientHeight;
    const height = chart.height;
    const margin = {l: 88, r: 20, t: chart.legendSpace ?? 26, b: 36};
    const layout = {autosize: true, height, margin, paper_bgcolor: token('surface'), plot_bgcolor: token('surface'), font: {family: 'system-ui, sans-serif', size: 12, color: token('muted')}, separators: state.language === 'ru' ? ', ' : '.,', hoverlabel: {bgcolor: token('surface'), bordercolor: token('border'), font: {family: 'system-ui, sans-serif', size: 12, color: token('text')}, align: 'left'}, xaxis: {tickformat: '.2~f', range: state.range || [0, state.duration], title: {text: t('chart.time_s'), standoff: 4}, gridcolor: token('border'), zeroline: false, automargin: false}, yaxis: {title: {text: wrapAxisTitle(axisTitle, height, margin), font: axisTitleFont, standoff: 5}, fixedrange: true, automargin: false, gridcolor: token('border'), zeroline: true, zerolinecolor: token('muted'), ...(probability ? {range: [0, 1], tickformat: '.2~%'} : {tickformat: '.2~f', rangemode: chart.kind === 'xai' ? 'tozero' : 'normal'})}, showlegend: true, legend: {orientation: 'h', x: 0, y: 1, yanchor: 'bottom'}, hovermode: 'closest', dragmode: state.drag, uirevision: state.mode + ':' + query(chart.kind === 'prediction' ? 'output' : 'xai-output').value};

    return Plotly.react(chart.plot, entries, layout, {displayModeBar: false, showTips: false, responsive: false, scrollZoom: false}).then(async () => {
      if (chart.drawRevision !== revision || !chart.plot.isConnected) return;

      const legend = chart.plot.querySelector('.legend');
      const legendSpace = legend ? Math.ceil(legend.getBBox().height) + 3 : 6;
      if (legendSpace !== layout.margin.t) {
        chart.legendSpace = legendSpace;
        wrap.style.setProperty('--studio-legend-space', legendSpace + 'px');
        chart.height = wrap.clientHeight;
        await Plotly.relayout(chart.plot, {
          'margin.t': legendSpace,
          height: chart.height,
          'yaxis.title.text': wrapAxisTitle(axisTitle, chart.height, {...margin, t: legendSpace})
        });
        if (chart.drawRevision !== revision || !chart.plot.isConnected) return;
      }

      if (!chart.linked) {
        chart.plot.on('plotly_restyle', () => {
          chart.plot.data.forEach(trace => {
            if (trace.visible === 'legendonly') chart.hidden.add(trace.uid);
            else chart.hidden.delete(trace.uid);
          });
        });
        chart.plot.on('plotly_relayout', event => {
          if (state.relayout) return;

          const range = event['xaxis.range'] || (event['xaxis.range[0]'] != null ? [event['xaxis.range[0]'], event['xaxis.range[1]']] : null);
          if (event['xaxis.autorange']) setRange([0, state.duration]);
          else if (range) setRange(range);
        });
        chart.linked = true;
      }

      update();
    });
  };
  return draw;
}
