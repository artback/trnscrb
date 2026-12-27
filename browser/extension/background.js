// Trnscrb Meet Recorder — control-only.
//
// This extension never captures audio. It only:
//   1. verifies the active tab is a Google Meet call,
//   2. tells the local trnscrb daemon (through the native-messaging host)
//      to start/stop a meeting session that captures *system audio*
//      on this machine,
//   3. auto-stops when the call ends.
//
// Works in every Chromium browser (Chrome, Edge, Brave, Opera, …) and in
// Firefox (load it as an unlisted add-on). Safari has no native-messaging
// API at all — use the loopback Meet-control page there instead
// (`trnscrb browser meet` → http://127.0.0.1:8765/meet), or the PTT shortcut.
//
// Nothing joins the call and no meeting data leaves the machine.
//
// Provenance note: the control-only design (toolbar + native host + DOM
// call-ended watcher) mirrors the concept used by anarlog's
// browser-meeting-extension (fastrepl/anarlog, MIT community layer). This
// code is a clean re-implementation, not a copy of that project's files.

const HOST_NAME = "so.artback.trnscrb.meeting";
const MENU_STOP = "trnscrb-meeting-stop";

// Firefox exposes the WebExtension API as `browser`; Chromium also exposes
// a `browser` alias, but some builds (old Edge) only have `chrome`.
const api = globalThis.browser ?? globalThis.chrome;

// ---------------------------------------------------------------------------
// Meet URL validation
// ---------------------------------------------------------------------------

/**
 * Returns the normalized call URL if the value is a Google Meet call,
 * else null. Accepts:
 *   https://meet.google.com/abc-defg-hij
 *   https://meet.google.com/meet/abc-defg-hij   (rare deep link)
 */
function meetingUrl(value) {
  if (typeof value !== "string") return null;
  let url;
  try { url = new URL(value); } catch { return null; }
  if (url.origin !== "https://meet.google.com") return null;
  const m = /^\/(?:meet\/)?([a-z]{3}-[a-z]{4}-[a-z]{3})$/.exec(url.pathname);
  return m ? `${url.origin}/${m[1]}` : null;
}

// ---------------------------------------------------------------------------
// Native-messaging link
// ---------------------------------------------------------------------------

const CONNECT_TIMEOUT_MS = 10_000;

function makeController() {
  let link = null; // { port, tabId, state, pausable }

  function transition(next, title) {
    if (link && (next === "done" || next === "error")) {
      quietTab(link.tabId);
    }
    if (next === "done") link = null;
    if (link) link.state = next;
    updateMenu();
    const badge = {
      starting: "…", stopping: "…", leaving: "…", error: "!",
    }[next] || "";
    setBadge(badge);
    const titles = {
      starting: "Starting a recording in Trnscrb…",
      recording: "Trnscrb is recording this call. Stop from the button menu.",
      stopping: "Stopping the recording…",
      leaving: "Letting go of this tab…",
      error: "Trnscrb recording failed",
    };
    setTitle(title || titles[next] || "");
  }

  function quietTab(tabId) {
    if (!Number.isInteger(tabId)) return;
    api.scripting
      .executeScript({
        target: { tabId },
        func: () => {
          globalThis.trnscrbMeetingMonitor?.stop?.();
        },
      })
      .catch(() => {});
  }

  // Inject the call-ended watcher into the active Meet tab. Positive-cue only
  // (a missing control never implies the call ended).
  function primeTab(tabId) {
    if (!Number.isInteger(tabId)) return;
    api.scripting
      .executeScript({
        target: { tabId },
        files: ["content.js"],
      })
      .catch(() => {});
  }

  function connect(tab) {
    return new Promise((resolve) => {
      let settled = false;
      const timer = setTimeout(() => {
        if (settled) return;
        settled = true;
        transition("error", "No reply from Trnscrb — is the trnscrb app running?");
      }, CONNECT_TIMEOUT_MS);

      let port;
      try {
        port = api.runtime.connectNative(HOST_NAME);
      } catch (e) {
        clearTimeout(timer);
        transition("error", `Could not open the Trnscrb host: ${e.message}`);
        return;
      }
      link = { port, tabId: tab.id, state: "starting", pausable: false };
      primeTab(tab.id);

      port.onMessage.addListener((message) => {
        if (!message || typeof message !== "object") return;
        if (message.event === "connected") {
          if (settled) return;
          settled = true;
          clearTimeout(timer);
          transition("starting");
          port.postMessage({ type: "meeting_start", url: meetingUrl(tab.url) ?? tab.url });
        } else if (message.event === "started") {
          link.pausable = message.pausable === true;
          transition("recording");
        } else if (message.event === "ended") {
          transition("done");
        } else if (message.event === "resumed") {
          transition("recording");
        } else if (message.event === "error") {
          transition("error", message.message || "Trnscrb recording failed");
        }
      });

      port.onDisconnect.addListener(() => {
        clearTimeout(timer);
        const err = api.runtime.lastError;
        if (err) {
          const hint = /host not found/i.test(err.message)
            ? "Run `trnscrb browser install` to register the Trnscrb host."
            : err.message;
          transition("error", hint);
        } else if (link && link.state === "recording") {
          // Chrome restarted the service worker mid-recording: the host is
          // gone, so stop from our side.
          void sendStop().catch(() => {});
          transition("done");
        }
      });
    });
  }

  async function sendStop() {
    const port = link?.port;
    if (!port) return false;
    transition("stopping");
    return new Promise((resolve) => {
      const onMsg = (message) => {
        if (message?.event !== "ended") return;
        clearTimeout(timer);
        port.onMessage.removeListener(onMsg);
        transition("done");
        resolve(true);
      };
      const timer = setTimeout(() => {
        port.onMessage.removeListener(onMsg);
        transition("done");
        resolve(false);
      }, CONNECT_TIMEOUT_MS);
      port.onMessage.addListener(onMsg);
      port.postMessage({ type: "meeting_stop" });
    });
  }

  async function toolbar(tab) {
    if (!tab?.url || !meetingUrl(tab.url)) {
      setBadge("!");
      setTitle("Open a Google Meet call, then click Trnscrb to record it.");
      return;
    }
    if (link && link.state === "recording") {
      // Second click on the same tab: stop.
      await sendStop();
      return;
    }
    await connect(tab);
  }

  function stop(tab) {
    void sendStop();
    if (tab?.id) quietTab(tab.id);
  }

  function ended(tab) {
    // The call ended (DOM watcher or navigation): stop the session.
    if (!link || link.state !== "recording") return;
    transition("leaving");
    void sendStop().catch(() => {});
    if (tab?.id) quietTab(tab.id);
  }

  function updateMenu() {
    api.contextMenus
      .update(MENU_STOP, {
        enabled: !!(link && link.state === "recording"),
      })
      .catch(() => {});
  }

  async function setBadge(text) {
    try { await api.action.setBadgeText({ text }); } catch {}
  }
  async function setTitle(title) {
    try { await api.action.setTitle({ title }); } catch {}
  }

  return { toolbar, stop, ended, active: () => !!(link && link.state === "recording") };
}

// ---------------------------------------------------------------------------
// Wiring (service worker)
// ---------------------------------------------------------------------------

const controller = makeController();

api.action.onClicked.addListener((tab) => {
  void controller.toolbar(tab);
});

api.runtime.onInstalled.addListener(() => {
  void api.contextMenus.removeAll().then(() => {
    api.contextMenus.create({
      id: MENU_STOP,
      title: "Stop Trnscrb recording",
      contexts: ["action"],
      enabled: false,
    });
  }).catch(() => {});
});

api.runtime.onMessage.addListener((message, sender) => {
  if (!message || typeof message !== "object") return;
  if (message.type === "trnscrb_meeting_ended") {
    controller.ended({ id: sender.tab?.id });
  }
  if (message.type === "trnscrb_meeting_stop") {
    controller.stop({ id: sender.tab?.id });
  }
});

api.tabs.onUpdated.addListener((tabId, change) => {
  // Navigating away from the call (including the "you left the meeting"
  // reload) should release the recording.
  if (change.status === "loading" || change.url) {
    void api.tabs.get(tabId).then((tab) => {
      if (!meetingUrl(tab?.url)) controller.ended({ id: tabId });
    }).catch(() => {});
  }
});