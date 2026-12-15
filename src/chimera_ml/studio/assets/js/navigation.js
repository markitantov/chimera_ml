function createStudioNavigation({shell, stage, footer, state, query, token, number, t, waveformTitle, seek, update}) {
  const dialog = stage.querySelector('[data-studio-expanded-frame]');
  const expanded = dialog.querySelector('[data-studio-expanded-canvas]');
  const expandedTime = dialog.querySelector('[data-studio-expanded-time]');
  const closeFrame = dialog.querySelector('[data-studio-frame-close]');
  const frameToggle = footer.querySelector('[data-studio-frame-toggle]');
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
  const bind = () => {
    query('play').onclick = () => {
      if (!state.video) return;

      if (state.video.paused) state.video.play().catch(() => update());
      else state.video.pause();
    };
    const waveform = query('waveform');
    const scrub = event => {
      const rect = waveform.getBoundingClientRect();
      seek((event.clientX - rect.left - waveform.clientLeft) / waveform.clientWidth * state.duration);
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
  };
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
  window.addEventListener('resize', navigation);
  return {navigation, bind, disconnect: () => state.navigationResize?.disconnect()};
}
