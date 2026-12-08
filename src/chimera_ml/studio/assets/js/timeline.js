() => {
  const shell = document.querySelector('.gradio-container');
  if (!shell || shell.__chimeraStudioSync) return;

  const stage = shell.querySelector('.studio-viewport-stage');
  const overviewScreen = shell.querySelector('#studio-screen-overview');
  const analysisScreen = shell.querySelector('#studio-screen-analysis');
  const footer = shell.querySelector('.studio-navigation-footer');
  stage.dataset.screen = 'overview';
  analysisScreen.inert = true;
  const state = shell.__chimeraStudioSync = {charts: [], mode: 'aggregated', range: null, time: 0, rawID: null, follow: true, revision: 0, tab: 'timeline', language: 'en', drag: 'zoom'};
  const ru = {
    'Multimodal model analysis': 'Мультимодальный анализ', 'Inference configuration': 'Конфигурация',
    'Device': 'Устройство', 'Run inference': 'Запустить', 'Ready': 'Готово к запуску', 'Waiting for video': 'Ожидание видео',
    'Running inference…': 'Выполняется распознавание…', 'Inference complete': 'Распознавание завершено', 'Error': 'Ошибка',
    'Previous run active…': 'Предыдущий запуск идёт…', 'Preparing video…': 'Подготовка видео…',
    'Details': 'Подробности', 'Task discovery diagnostics': 'Диагностика обнаружения задач',
    'View analysis': 'К анализу', 'Back to overview': 'К обзору',
    'Source video': 'Исходное видео', 'Timeline': 'Графики', 'Segments': 'Сегменты',
    'Time windows': 'Временные окна', 'Aggregated': 'Агрегированные', 'Raw': 'Исходные', 'Task': 'Задача', 'XAI task': 'Задача XAI', 'XAI output / class': 'Выход / класс XAI',
    'Prediction timeline': 'Динамика предсказаний', 'XAI timeline': 'Динамика XAI', 'Zoom': 'Масштаб', 'Pan': 'Сдвиг',
    'Follow': 'Следовать', 'Reset zoom': 'Сброс масштаба', 'Play': 'Воспроизвести', 'Pause': 'Пауза',
    'Playback position': 'Позиция воспроизведения', 'Visible range': 'Видимый диапазон', 'Video navigation': 'Навигация по видео',
    'Current video frame': 'Текущий кадр видео', 'Analysis view': 'Представление анализа', 'Timeline interaction': 'Управление графиками',
    'Switch color theme': 'Переключить тему', 'Switch language': 'Переключить язык', 'Light theme': 'Светлая тема', 'Dark theme': 'Тёмная тема',
    'Segment': 'Сегмент', 'Unlinked sample': 'Несвязанное наблюдение', 'No segments': 'Нет сегментов', 'No outputs': 'Нет результатов', 'Unavailable': 'Недоступно',
    'No prediction observation at this time for the selected sample.': 'В этом интервале нет предсказания для выбранного сегмента.',
    'No XAI observation at this time for the selected sample.': 'В этом интервале нет XAI для выбранного сегмента.',
    'No final predictions available.': 'Итоговое предсказание пока недоступен.', 'No XAI artifacts available for this inference.': 'Для этого запуска нет XAI.',
    'Gender': 'Пол', 'Age': 'Возраст', 'Emotion': 'Эмоции', 'Sentiment': 'Тональность', 'Ambivalence': 'Амбивалентность',
    'Video-level prediction': 'Предсказание для всего видео', 'Model outputs': 'Выходы модели', 'Prediction scope': 'Область предсказания',
    'Text': 'Текст', 'Transcript': 'Транскрипция', 'Audio': 'Аудио', 'Video': 'Видео', 'Image': 'Изображение', 'Face': 'Лицо', 'Scene': 'Сцена',
    'years': 'лет', 'Probability': 'Вероятность', 'probability': 'вероятность', 'unit unspecified': 'единица не задана', 'model units': 'единицы модели',
    'model units, unspecified': 'единицы модели, не заданы', 'logits': 'логиты',
    'pre-sigmoid age score': 'оценка возраста до сигмоиды', 'Age before sigmoid × 100': 'Возраст до сигмоиды × 100', 'Unit not provided': 'Единица не задана', 'Value': 'Значение',
    'Signed delta': 'Разность со знаком', 'Baseline': 'Исходное', 'Ablated': 'После вмешательства', 'active': 'активных',
    'valid samples': 'валидных наблюдений', 'Evaluated': 'Вычислено', 'Unsupported': 'Не поддерживается',
    'Already missing': 'Уже отсутствует', 'Missing': 'Отсутствует', 'Unknown': 'Неизвестно',
    'Input unavailable': 'Вход недоступен', 'No input': 'Нет входа',
    'No inference tasks installed': 'Нет установленных задач распознавания',
    'Select an inference task': 'Выберите задачу распознавания',
    'Install an example plugin to run inference.': 'Установите плагин примера для запуска распознавания.',
    'Studio Quick Start': 'Быстрый старт Studio',
    'Upload a video to inspect its audio track.': 'Загрузите видео для просмотра аудиодорожки.',
    'No audio available.': 'Аудио недоступно.', 'Time, s': 'Время, с', 's': 'с', 'fps': 'кадр/с',
    'This video has no audio track.': 'В этом видео нет аудиодорожки.',
    'Media duration is unavailable.': 'Длительность видео недоступна.',
    'Camera or microphone access was denied. Allow access in your browser and try again.': 'Доступ к камере или микрофону запрещён. Разрешите доступ в браузере и повторите попытку.',
    'The source audio track could not be decoded.': 'Не удалось декодировать аудиодорожку.',
    'Source audio, mono min/max amplitude envelope': 'Исходное аудио, монофоническая огибающая амплитуды min/max',
    'Drop Video Here': 'Перетащите видео сюда', 'Click to Upload': 'Нажмите для загрузки',
    'Upload': 'Загрузить', 'Clear': 'Очистить', 'Download': 'Скачать', 'Fullscreen': 'На весь экран',
    'ORAGEN — Age & Gender': 'ORAGEN — Возраст и пол', 'Affective States Recognition': 'Распознавание аффективных состояний',
    'Ambivalence Recognition': 'Распознавание амбивалентности', 'XAI without temporal boundaries': 'XAI без временных границ'
  };
  const t = value => {
    const label = value === 'model units · unspecified' ? 'model units, unspecified' : value;
    return state.language === 'ru' ? ru[label] || label : label;
  };
  const token = name => getComputedStyle(shell).getPropertyValue('--studio-' + name).trim();
  const escape = value => String(value ?? '').replace(/[&<>"']/g, char => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[char]));
  const pretty = name => t(String(name).replaceAll('_', ' ').replace(/^./, c => c.toUpperCase()));
  const xaiLabel = label => label === 'Age · before sigmoid × 100' ? t('Age before sigmoid × 100') : label;
  const number = (value, probability = false) => !Number.isFinite(value) ? t('Unavailable') : probability ? (value * 100).toFixed(1) + '%' : value.toLocaleString(state.language, {maximumFractionDigits: 3});
  const modality = name => t(({audio: 'Audio', a_features: 'Audio', video: 'Video', image: 'Image', v_features: 'Video', text: 'Text', t_features: 'Text', face: 'Face', scene: 'Scene'})[name] || pretty(name));
  const color = (name, index) => token(({audio: 'audio', a_features: 'audio', video: 'video', image: 'video', face: 'video', v_features: 'video', text: 'text-modality', t_features: 'text-modality'})[name] || ['audio', 'video', 'text-modality', 'positive', 'danger', 'series-6', 'series-7'][index % 7]);
  const query = name => state.host?.querySelector('[data-studio-' + name + ']') || footer.querySelector('[data-studio-' + name + ']');
  const options = (select, entries) => {
    const signature = JSON.stringify([state.language, entries]);
    if (select.dataset.options === signature) return;

    const previous = select.value;
    select.replaceChildren(...(entries.length ? entries : [['', t('No outputs')]]).map(([value, label]) => new Option(label, String(value))));
    if (entries.some(([value]) => String(value) === previous)) select.value = previous;

    select.disabled = !entries.length;
    select.dataset.options = signature;
  };
  const prediction = () => state.data?.predictions[Number(query('output')?.value)];
  const explanation = () => state.data?.xai[Number(query('xai-output')?.value)];
  const contains = record => record.start === record.end ? Math.abs(state.time - record.start) < 1e-7 : state.time >= record.start && (state.time < record.end || state.time === record.end && record.end === state.data.final_boundary);
  const recordID = (record, index) => state.mode === 'aggregated' ? 'range:' + record.start + ':' + record.end : record.sample_id == null ? 'anonymous:' + index : 'id:' + record.sample_id;
  const records = () => prediction()?.[state.mode] || Object.values(explanation()?.modalities || {})[0]?.[state.mode] || [];
  const summary = record => {
    const pred = prediction();
    const finite = Object.entries(record.values).filter(([, value]) => Number.isFinite(value));
    if (!finite.length) return t('Unavailable');

    const winner = pred?.probability ? finite.reduce((a, b) => b[1] > a[1] ? b : a) : finite[0];
    return pred?.probability ? (pred.labels[winner[0]] || winner[0]) + ' ' + number(winner[1], true) : number(winner[1]) + ' ' + t(pred?.unit || explanation()?.unit || '');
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
      if (Number.isFinite(duration) && duration > 0) media.push(duration.toFixed(2) + ' ' + t('s'));

      if (Number.isFinite(fps) && fps > 0) media.push(String(Number(fps.toFixed(2))) + ' ' + t('fps'));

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
  const localize = () => {
    shell.querySelectorAll('[data-i18n]').forEach(element => {
      const text = t(element.dataset.i18n);
      if (element.textContent !== text) element.textContent = text;
    });
    const reverse = Object.fromEntries(Object.entries(ru).map(([en, translated]) => [translated, en]));
    shell.querySelectorAll('[aria-label], [title]').forEach(element => {
      if (element.closest('.js-plotly-plot')) return;

      for (const attr of ['aria-label', 'title']) {
        const value = element.getAttribute(attr);
        const original = reverse[value] || value;
        if (value && ru[original] && value !== t(original)) element.setAttribute(attr, t(original));
      }
    });
    shell.querySelectorAll('#studio-run, #studio-config span, #studio-device span, #studio-video label, #studio-video span, #studio-video button, .studio-empty-overview, .studio-empty-xai, .studio-overview-card h3, .studio-result-value small, .studio-overview-card > .studio-muted, [role="option"], .studio-xai-overview h3').forEach(element => {
      const walker = document.createTreeWalker(element, NodeFilter.SHOW_TEXT);
      while (walker.nextNode()) {
        const node = walker.currentNode, value = node.textContent.trim();
        const original = reverse[value] || value;
        if (ru[original] && value !== t(original)) node.textContent = node.textContent.replace(value, t(original));
      }
    });
    const language = shell.querySelector('[data-studio-language]');
    if (language.textContent !== state.language.toUpperCase()) language.textContent = state.language.toUpperCase();
    const dark = document.documentElement.classList.contains('dark') || document.body.classList.contains('dark');
    const button = shell.querySelector('[data-studio-theme]');
    button.title = button.ariaLabel = t(dark ? 'Light theme' : 'Dark theme');
    const icon = dark ? '<circle cx="12" cy="12" r="4"/><path d="M12 2v2m0 16v2M2 12h2m16 0h2M5 5l1.5 1.5m11 11L19 19M5 19l1.5-1.5m11-11L19 5"/>' : '<path d="M20 15.5A8.5 8.5 0 0 1 8.5 4 8.5 8.5 0 1 0 20 15.5Z"/>';
    if (button.dataset.dark !== String(dark)) {
      button.innerHTML = '<svg viewBox="0 0 24 24" width="20" height="20" fill="none" stroke="currentColor" stroke-width="1.7" aria-hidden="true">' + icon + '</svg>';
      button.dataset.dark = String(dark);
    }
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
  const navigation = () => {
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
    canvas.setAttribute('aria-valuetext', state.time.toFixed(2) + ' ' + t('s'));
    canvas.title = t(state.data.waveform.status || 'No audio available.');
    const frame = query('frame'), frameContext = frame.getContext('2d');
    const frameWidth = Math.max(1, Math.round(frame.clientWidth * ratio));
    const frameHeight = Math.max(1, Math.round(frame.clientHeight * ratio));
    if (frame.width !== frameWidth || frame.height !== frameHeight) {
      frame.width = frameWidth;
      frame.height = frameHeight;
    }

    if (state.video?.readyState >= 2 && state.video.videoWidth && !state.video.seeking) {
      const scale = Math.min(frame.width / state.video.videoWidth, frame.height / state.video.videoHeight);
      frameContext.clearRect(0, 0, frame.width, frame.height);
      frameContext.drawImage(state.video, (frame.width - state.video.videoWidth * scale) / 2, (frame.height - state.video.videoHeight * scale) / 2, state.video.videoWidth * scale, state.video.videoHeight * scale);
    } else if (!state.video || state.video.readyState < 2) {
      frameContext.clearRect(0, 0, frame.width, frame.height);
    }

    const play = query('play');
    const label = state.video && !state.video.paused ? 'Pause' : 'Play';
    if (play.dataset.icon !== label) {
      play.innerHTML = label === 'Pause' ? '<svg viewBox="0 0 24 24" width="14" height="14" aria-hidden="true"><path fill="currentColor" d="M6 4h4v16H6zm8 0h4v16h-4z"/></svg>' : '<svg viewBox="0 0 24 24" width="14" height="14" aria-hidden="true"><path fill="currentColor" d="M6 4l14 8-14 8z"/></svg>';
      play.dataset.icon = label;
    }
    play.title = play.ariaLabel = t(label);
    play.disabled = !state.video;
  };
  const update = event => {
    const previousTime = state.time;
    state.time = Math.max(0, Number(state.video?.currentTime || 0));
    if (!state.host) return;

    if (event?.type === 'loadedmetadata') updateSummary();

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
    query('current-time').textContent = state.time.toFixed(2) + ' ' + t('s');
    query('range').textContent = range[0].toFixed(2) + '–' + range[1].toFixed(2) + ' ' + t('s') + ', ' + (state.duration / (range[1] - range[0])).toFixed(1) + '×';
    query('pan').value = state.duration > range[1] - range[0] ? range[0] / (state.duration - (range[1] - range[0])) : 0;
    query('pan').disabled = range[1] - range[0] >= state.duration;
    query('range-window').style.left = (state.duration ? range[0] / state.duration * 100 : 0) + '%';
    query('range-window').style.width = (state.duration ? (range[1] - range[0]) / state.duration * 100 : 100) + '%';
    navigation();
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
    query('segment-heading').textContent = selectedIndex < 0 ? t('No segments') : t('Segment') + ' ' + (selectedIndex + 1) + ' (' + all[selectedIndex].start + '–' + all[selectedIndex].end + ' ' + t('s') + ')';
    const predictionHTML = shown.length ? shown.map(record => {
      const heading = '<p class="studio-baseline">' + escape(summary(record)) + (raw ? '' : '<br>' + record.active_count + ' ' + t('active') + ', ' + record.valid_count + ' ' + t('valid samples')) + '</p>';
      return heading + Object.entries(record.values).map(([output, value]) => pred.probability
        ? '<div class="studio-probability-row"><span>' + escape(pred.labels[output]) + '</span><span class="studio-probability-track"><span style="width:' + (Number.isFinite(value) ? value * 100 : 0) + '%"></span></span><strong title="' + value + '">' + number(value, true) + '</strong></div>'
        : '<div class="studio-segment-row"><span>' + escape(t(pred.labels[output])) + '</span><strong title="' + value + '">' + number(value) + ' ' + escape(t(pred.unit)) + '</strong></div>').join('');
    }).join('') : '<p class="studio-muted">' + t('No prediction observation at this time for the selected sample.') + '</p>';
    if (query('current-predictions').innerHTML !== predictionHTML) query('current-predictions').innerHTML = predictionHTML;

    const text = (state.data.texts || []).filter(contains).map(item => item.text || '').filter(Boolean).join('\n');
    if (query('current-text').textContent !== text) query('current-text').textContent = text;

    const rows = Object.entries(xai?.modalities || {}).flatMap(([name, item]) => item[state.mode].filter((record, index) => contains(record) && recordID(record, index) === state.rawID).map(record => ({name, record, value: (!raw || record.status === 'evaluated') ? record.values[xai.output] : null})));
    const scale = Math.max(1e-9, ...rows.map(row => Math.abs(row.value || 0)));
    const xaiHTML = rows.length ? '<p class="studio-baseline">' + escape(xaiLabel(xai.label)) + '<br>' + escape(t(xai.unit)) + ', ' + escape(xai.policy) + '</p>' + rows.map(({name, record, value}, index) => {
      const width = Number.isFinite(value) ? Math.abs(value) / scale * 48 : 0;
      const baseline = record.baseline?.[xai.output], ablated = record.ablated?.[xai.output];
      const statuses = raw ? [{status: record.status, reason: record.reason}] : record.statuses;
      const details = statuses.map(item => pretty(item.status) + (item.reason ? ': ' + t(item.reason) : '')).join('; ');
      return '<div class="studio-delta-row"><span>' + escape(modality(name)) + '</span><span class="studio-delta-track"><span class="studio-delta-fill" style="left:' + (value < 0 ? 50 - width : 50) + '%;width:' + width + '%;background:' + color(name, index) + '"></span></span><strong title="' + value + '">' + (value > 0 ? '+' : '') + number(value) + '</strong><span class="studio-delta-status">' + record.start + '–' + record.end + ' ' + t('s') + '<br>' + (raw ? escape(details) : record.valid_count + '/' + record.active_count + ' ' + t('valid samples') + (details ? '<br>' + escape(details) : '')) + '<br>' + t('Baseline') + ' ' + number(baseline) + ', ' + t('Ablated') + ' ' + number(ablated) + ' ' + escape(t(xai.unit)) + '</span></div>';
    }).join('') : '<p class="studio-muted">' + t('No XAI observation at this time for the selected sample.') + '</p>';
    if (query('current-xai').innerHTML !== xaiHTML) query('current-xai').innerHTML = xaiHTML;
  };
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
    const streams = chart.kind === 'prediction' ? Object.keys(pred?.labels || {}).map(output => ({name: pred.probability ? pred.labels[output] : t(pred.labels[output]), output, records: pred[state.mode]})) : Object.entries(xai?.modalities || {}).map(([name, item]) => ({name: modality(name), modality: name, output: xai.output, records: item[state.mode]}));
    const probability = chart.kind === 'prediction' && pred?.probability;
    const unit = t((chart.kind === 'prediction' ? pred?.unit : xai?.unit) || 'model units');
    const axisTitle = chart.kind === 'prediction'
      ? (pred ? t(probability && pred.label !== 'Gender' ? 'Probability' : pred.label) + ', ' + (probability ? '%' : unit) : t('Value'))
      : t('Signed delta') + ', ' + unit;
    const hoverUnit = chart.kind === 'xai' ? axisTitle : unit;
    const entries = streams.map((stream, index) => {
      const x = [], y = [], customdata = [];
      stream.records.forEach((record, recordIndex) => {
        const value = record.values[stream.output];
        if (!Number.isFinite(value) || state.mode === 'raw' && record.status && record.status !== 'evaluated') return;

        const segmentIndex = records().findIndex((sample, index) => recordID(sample, index) === recordID(record, recordIndex) && sample.start === record.start && sample.end === record.end);
        const detail = [record.start, record.end, (segmentIndex >= 0 ? t('Segment') + ' ' + (segmentIndex + 1) : t('Unlinked sample')) + (state.mode === 'raw' ? '' : ', ' + record.valid_count + '/' + record.active_count + ' ' + t('valid samples'))];
        x.push(record.start); y.push(value); customdata.push(detail);
        if (record.end !== record.start) {x.push(record.end); y.push(value); customdata.push(detail);}

        x.push(null); y.push(null); customdata.push(null);
      });
      const key = (chart.kind === 'prediction' ? query('output').value : query('xai-output').value) + '-' + index;
      return {type: 'scatter', mode: 'lines+markers', x, y, customdata, name: stream.name, uid: key, visible: chart.hidden.has(key) ? 'legendonly' : true, connectgaps: false, line: {color: color(stream.modality, index), width: 2}, marker: {size: 6, line: {color: token('surface'), width: 1}}, hovertemplate: '%{customdata[2]}<br>%{customdata[0]:.6f}–%{customdata[1]:.6f} ' + t('s') + '<br>%{y:' + (probability ? '.1%' : '.6f') + '} ' + escape(probability ? '' : hoverUnit) + '<extra>%{fullData.name}</extra>'};
    });
    chart.plot.closest('.studio-chart-section').querySelector('h3').title = axisTitle;
    const wrap = chart.plot.parentElement;
    chart.width = wrap.clientWidth;
    chart.height = wrap.clientHeight;
    const height = chart.height;
    const margin = {l: 88, r: 20, t: chart.legendSpace ?? 26, b: 36};
    const layout = {autosize: true, height, margin, paper_bgcolor: token('surface'), plot_bgcolor: token('surface'), font: {family: 'system-ui, sans-serif', size: 12, color: token('muted')}, xaxis: {range: state.range || [0, state.duration], title: {text: t('Time, s'), standoff: 4}, gridcolor: token('border'), zeroline: false, automargin: false}, yaxis: {title: {text: wrapAxisTitle(axisTitle, height, margin), font: axisTitleFont, standoff: 5}, fixedrange: true, automargin: false, gridcolor: token('border'), zeroline: true, zerolinecolor: token('muted'), ...(probability ? {range: [0, 1], tickformat: '.0%'} : {rangemode: chart.kind === 'xai' ? 'tozero' : 'normal'})}, showlegend: true, legend: {orientation: 'h', x: 0, y: 1, yanchor: 'bottom'}, hovermode: 'closest', dragmode: state.drag, uirevision: state.mode + ':' + query('output').value + ':' + query('xai-output').value};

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
  const redraw = () => {
    if (!state.host) return;

    const taskNames = state.data.predictions.map(item => t(item.label));
    const taskOptions = taskNames.map((name, index) => {
      if (taskNames.indexOf(name) === taskNames.lastIndexOf(name)) return name;

      const item = state.data.predictions[index];
      return name + ' (' + (item.probability ? '%' : t(item.unit)) + ')';
    });
    options(query('output'), taskOptions.map((name, index) => [
      index, taskOptions.indexOf(name) === taskOptions.lastIndexOf(name) ? name : name + ' #' + (index + 1)
    ]));
    options(query('xai-task'), [...new Set(state.data.xai.map(item => item.task))].map(task => [task, t(task)]));
    options(query('xai-output'), state.data.xai.map((item, index) => [index, state.data.xai.filter(other => other.output === item.output).length > 1 ? xaiLabel(item.label) + ' (' + t(item.unit) + ', ' + item.policy + ')' : xaiLabel(item.label)]).filter(([index]) => state.data.xai[index].task === query('xai-task').value));
    const list = query('segments');
    const scroll = list.scrollTop;
    list.replaceChildren(...records().map((record, index) => {
      const button = document.createElement('button');
      button.type = 'button';
      button.dataset.segmentId = recordID(record, index);
      button.innerHTML = '<strong>' + t('Segment') + ' ' + (index + 1) + '</strong><span>' + escape(summary(record)) + '</span><small>' + record.start + '–' + record.end + ' ' + t('s') + '</small>';
      button.onclick = () => {state.rawID = recordID(record, index); seek(record.start); update();};
      return button;
    }));
    if (!list.children.length) list.textContent = t('No segments');

    list.scrollTop = scroll;
    localize();
    updateSummary();
    if (state.tab === 'timeline') state.charts.forEach(draw);

    update();
  };
  const playback = () => {
    cancelAnimationFrame(state.frame);
    update();
    if (state.video && !state.video.paused) state.frame = requestAnimationFrame(playback);
  };
  const bind = () => {
    localize();
    // Gradio also mounts a <video> for the live webcam preview.
    const video = [...shell.querySelectorAll('#studio-video video[src]')].find(
      element => element.getAttribute('src') && !element.srcObject
    );
    const videoChanged = video !== state.video;
    if (videoChanged) {
      for (const event of ['timeupdate', 'seeking', 'seeked', 'loadeddata', 'loadedmetadata', 'pause', 'ended']) state.video?.removeEventListener(event, update);

      state.video?.removeEventListener('play', playback);
      cancelAnimationFrame(state.frame);
      state.video = video;
      for (const event of ['timeupdate', 'seeking', 'seeked', 'loadeddata', 'loadedmetadata', 'pause', 'ended']) video?.addEventListener(event, update);

      video?.addEventListener('play', playback);
    }

    const host = shell.querySelector('[data-studio-workspace]');
    if (!host) return;

    if (host === state.host && host.dataset.studioWorkspace === state.signature) {
      updateSummary();
      if (videoChanged) update();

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
    state.data = JSON.parse(state.signature);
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
    query('xai-task').onchange = redraw;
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
    waveform.onpointerdown = event => {waveform.setPointerCapture(event.pointerId); scrub(event);};
    waveform.onpointermove = event => {if (waveform.hasPointerCapture(event.pointerId)) scrub(event);};
    waveform.onpointerup = event => {scrub(event); waveform.releasePointerCapture(event.pointerId);};
    waveform.onkeydown = event => {
      if (['ArrowLeft', 'ArrowRight', 'Home', 'End'].includes(event.key)) {
        event.preventDefault();
        seek(event.key === 'Home' ? 0 : event.key === 'End' ? state.duration : state.time + (event.key === 'ArrowRight' ? 1 : -1));
      }
    };
    state.navigationResize = new ResizeObserver(navigation);
    state.navigationResize.observe(waveform);
    query('pan').oninput = event => {
      const width = state.range[1] - state.range[0], start = Number(event.target.value) * (state.duration - width);
      setRange([start, start + width]);
    };
    const pan = query('pan');
    let panOrigin;
    pan.onpointerdown = event => {
      event.preventDefault();
      pan.focus();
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
  shell.addEventListener('click', event => {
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
    const target = toAnalysis ? analysisScreen : overviewScreen;
    target.inert = false;
    target.querySelector('[data-studio-section]').focus({preventScroll: true});
    overviewScreen.inert = toAnalysis;
    analysisScreen.inert = !toAnalysis;
    stage.dataset.screen = button.dataset.studioSection;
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
    notice.dataset.i18n = 'Camera or microphone access was denied. Allow access in your browser and try again.';
    notice.textContent = t(notice.dataset.i18n);
    prompt.append(notice);
  });
  state.observer = new MutationObserver(() => {
    if (queued) return;

    queued = true;
    requestAnimationFrame(() => {queued = false; bind();});
  });
  state.observer.observe(shell, {childList: true, characterData: true, subtree: true, attributes: true, attributeFilter: ['data-studio-workspace', 'src']});
  bind();
}
