// Trnscrb Meet Recorder — content script (injected via "scripting" on
// toolbar click; runs only on the active Meet tab).
//
// Watches for *positive* end cues only. Missing controls (page still
// loading, PiP, hidden tab) do NOT imply the call ended.
//
// Re-implementation of a standard Meet end-detection pattern; see
// background.js for provenance.

(function () {
  "use strict";

  const ENDED_HEADINGS = [
    /^you('ve| have)? left the (meeting|call)\.?!?$/i,
    /^you left the (meeting|call)\.?!?$/i,
    /^the meeting has ended\.?!?$/i,
    /^the call has ended\.?!?$/i,
  ];

  // Firefox exposes the WebExtension API as `browser`; Chromium content
  // scripts have `chrome` (and also `browser` on recent versions).
  const ext = globalThis.browser ?? globalThis.chrome;

  function ended() {
    void ext.runtime
      .sendMessage({ type: "trnscrb_meeting_ended" })
      .catch(() => {});
  }

  function check() {
    const headings = document.querySelectorAll(
      'h1, h2, [role="heading"], [data-test-id="meeting-ended"]'
    );
    for (const node of headings) {
      const text = (node.textContent || "").trim();
      if (!text) continue;
      if (ENDED_HEADINGS.some((re) => re.test(text))) {
        ended();
        return;
      }
    }
  }

  let timer;
  const observer = new MutationObserver(() => {
    if (timer) return;
    timer = setTimeout(() => {
      timer = undefined;
      check();
    }, 150); // the live Meet page mutates many times a second
  });

  function stop() {
    observer.disconnect();
    if (timer) { clearTimeout(timer); timer = undefined; }
  }

  // Re-injection guard: Chrome content scripts re-run on SPA navigations.
  // Stop any prior observer so we never accumulate duplicate watchers.
  if (globalThis.trnscrbMeetingMonitor) {
    globalThis.trnscrbMeetingMonitor.stop?.();
  }

  globalThis.trnscrbMeetingMonitor = {
    restart() {
      stop();
      observer.observe(document.documentElement, {
        childList: true,
        subtree: true,
        characterData: true,
      });
      check();
    },
    stop,
  };

  globalThis.trnscrbMeetingMonitor.restart();
})();