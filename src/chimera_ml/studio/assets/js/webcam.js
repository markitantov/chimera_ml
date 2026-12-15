function createStudioWebcam({shell, t}) {
  let webcamRequest;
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
}
