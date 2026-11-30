(() => {
  const localHosts = ["localhost", "127.0.0.1"];
  const productionApiUrl = "https://signar-feedback-api.visitorcountapi.workers.dev";
  window.SignARFeedbackConfig = {
    apiUrl: localHosts.includes(window.location.hostname)
      ? `http://${window.location.hostname}:8787`
      : productionApiUrl,
  };
})();
