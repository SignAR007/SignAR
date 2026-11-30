(() => {
  const localHosts = ["localhost", "127.0.0.1"];
  const productionApiUrl = "https://signar-feedback-api.visitorcountapi.workers.dev";
  const localWorkerUrl = `http://${window.location.hostname}:8787`;
  const useLocalWorker =
    localHosts.includes(window.location.hostname) &&
    new URLSearchParams(window.location.search).get("feedbackApi") === "local";
  window.SignARFeedbackConfig = {
    apiUrl: useLocalWorker ? localWorkerUrl : productionApiUrl,
  };
})();
