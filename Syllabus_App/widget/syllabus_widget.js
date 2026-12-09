// Syllabus App — "Due Soon" home-screen widget (Scriptable)
//
// Reads the secret ICS feed for the Google Calendar the Flask app pushes events into
// (Google Calendar → Settings → the calendar → Integrate calendar → "Secret address in
// iCal format") and renders the next few upcoming items. No network calls or code from
// the Flask app are involved — this script is entirely self-contained.
//
// Setup: see widget/README.md.

const KEYCHAIN_KEY = "syllabus_ics_url";
const MAX_ITEMS = 3;

// --- Secret handling -------------------------------------------------------

async function getIcsUrl() {
  if (Keychain.contains(KEYCHAIN_KEY)) {
    return Keychain.get(KEYCHAIN_KEY);
  }

  if (config.runsInWidget) {
    // No UI context available inside an actual home-screen widget; can't prompt.
    return null;
  }

  const alert = new Alert();
  alert.title = "Syllabus Widget Setup";
  alert.message = "Paste the secret ICS URL for your Syllabus Auto-Scheduler calendar " +
    "(Google Calendar → Settings → that calendar → Integrate calendar → " +
    "\"Secret address in iCal format\").";
  alert.addTextField("https://calendar.google.com/calendar/ical/...");
  alert.addAction("Save");
  alert.addCancelAction("Cancel");

  const choice = await alert.presentAlert();
  if (choice === -1) {
    return null; // user cancelled
  }

  const url = alert.textFieldValue(0).trim();
  if (!url) {
    return null;
  }

  Keychain.set(KEYCHAIN_KEY, url);
  return url;
}

// --- Fetch -------------------------------------------------------------

async function fetchIcs(url) {
  const req = new Request(url);
  req.timeoutInterval = 20;
  return await req.loadString();
}

// --- Minimal RFC 5545 (iCalendar) parser --------------------------------

function unfoldLines(icsText) {
  // RFC 5545 §3.1: a line starting with a single space or tab is a continuation
  // of the previous line.
  const rawLines = icsText.split(/\r\n|\n|\r/);
  const lines = [];
  for (const line of rawLines) {
    if ((line.startsWith(" ") || line.startsWith("\t")) && lines.length > 0) {
      lines[lines.length - 1] += line.slice(1);
    } else {
      lines.push(line);
    }
  }
  return lines;
}

function unescapeText(value) {
  return value
    .replace(/\\n/gi, "\n")
    .replace(/\\,/g, ",")
    .replace(/\\;/g, ";")
    .replace(/\\\\/g, "\\");
}

function parseProperty(line) {
  const colonIdx = line.indexOf(":");
  if (colonIdx === -1) {
    return null;
  }
  const head = line.slice(0, colonIdx);
  const value = line.slice(colonIdx + 1);
  const [name, ...paramParts] = head.split(";");
  const params = {};
  for (const part of paramParts) {
    const eqIdx = part.indexOf("=");
    if (eqIdx !== -1) {
      params[part.slice(0, eqIdx)] = part.slice(eqIdx + 1);
    }
  }
  return { name: name.toUpperCase(), params, value };
}

function parseDtstart(prop) {
  const raw = prop.value.trim();
  // All-day: YYYYMMDD
  if (/^\d{8}$/.test(raw)) {
    const year = parseInt(raw.slice(0, 4), 10);
    const month = parseInt(raw.slice(4, 6), 10) - 1;
    const day = parseInt(raw.slice(6, 8), 10);
    return new Date(year, month, day);
  }
  // Date-time: YYYYMMDDTHHMMSS or YYYYMMDDTHHMMSSZ
  const m = raw.match(/^(\d{4})(\d{2})(\d{2})T(\d{2})(\d{2})(\d{2})(Z)?$/);
  if (!m) {
    return null;
  }
  const [, y, mo, d, h, mi, s, z] = m;
  if (z) {
    // UTC instant; JS Date handles the local-timezone conversion for display.
    return new Date(Date.UTC(+y, +mo - 1, +d, +h, +mi, +s));
  }
  // Floating or TZID timestamp: treated as the device's local wall-clock time
  // (documented simplification — see widget/README.md).
  return new Date(+y, +mo - 1, +d, +h, +mi, +s);
}

function parseEvents(icsText) {
  const lines = unfoldLines(icsText);
  const events = [];
  let current = null;

  for (const line of lines) {
    if (line === "BEGIN:VEVENT") {
      current = {};
      continue;
    }
    if (line === "END:VEVENT") {
      if (current && current.dtstart) {
        events.push(current);
      }
      current = null;
      continue;
    }
    if (!current) {
      continue;
    }

    const prop = parseProperty(line);
    if (!prop) {
      continue;
    }

    if (prop.name === "SUMMARY") {
      current.title = unescapeText(prop.value);
    } else if (prop.name === "DESCRIPTION") {
      current.description = unescapeText(prop.value);
    } else if (prop.name === "DTSTART") {
      current.dtstart = parseDtstart(prop);
    }
  }

  return events;
}

// --- Course/type split ---------------------------------------------------

function splitDescription(description) {
  // calendar_sync.py::build_event_body writes exactly "{Type} — {CourseName}".
  if (!description) {
    return { type: null, course: null };
  }
  const parts = description.split(" — ");
  if (parts.length < 2) {
    return { type: null, course: description };
  }
  return { type: parts[0], course: parts.slice(1).join(" — ") };
}

// --- Widget rendering ------------------------------------------------------

function renderMessageWidget(message) {
  const widget = new ListWidget();
  const text = widget.addText(message);
  text.font = Font.systemFont(14);
  text.textColor = Color.gray();
  return widget;
}

function renderDueSoonWidget(events) {
  const widget = new ListWidget();

  const header = widget.addText("Due Soon");
  header.font = Font.boldSystemFont(16);
  widget.addSpacer(8);

  if (events.length === 0) {
    const empty = widget.addText("Nothing due soon.");
    empty.font = Font.systemFont(14);
    empty.textColor = Color.gray();
    return widget;
  }

  events.slice(0, MAX_ITEMS).forEach((event, index) => {
    const stack = widget.addStack();
    stack.layoutVertically();

    const { type, course } = splitDescription(event.description);

    const titleText = stack.addText(event.title || "(untitled)");
    titleText.font = Font.semiboldSystemFont(14);

    if (course) {
      const courseText = stack.addText(type ? `${course} · ${type}` : course);
      courseText.font = Font.systemFont(12);
      courseText.textColor = Color.gray();
    }

    const dateStack = stack.addStack();
    const dateText = dateStack.addDate(event.dtstart);
    dateText.applyRelativeStyle();
    dateText.font = Font.systemFont(12);
    dateText.textColor = Color.gray();

    if (index < Math.min(events.length, MAX_ITEMS) - 1) {
      widget.addSpacer(6);
    }
  });

  return widget;
}

// --- Entry point -----------------------------------------------------------

async function run() {
  const url = await getIcsUrl();
  if (!url) {
    return renderMessageWidget("Open the script in Scriptable to finish setup.");
  }

  let icsText;
  try {
    icsText = await fetchIcs(url);
  } catch (error) {
    return renderMessageWidget("Couldn't load calendar feed.");
  }

  let events;
  try {
    events = parseEvents(icsText);
  } catch (error) {
    return renderMessageWidget("Couldn't parse calendar feed.");
  }

  const now = new Date();
  const upcoming = events
    .filter((e) => e.dtstart && e.dtstart >= now)
    .sort((a, b) => a.dtstart - b.dtstart);

  return renderDueSoonWidget(upcoming);
}

const widget = await run();

if (config.runsInWidget) {
  Script.setWidget(widget);
} else {
  await widget.presentSmall();
}
Script.complete();
