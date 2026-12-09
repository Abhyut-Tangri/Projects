# Syllabus "Due Soon" widget (Scriptable)

A home-screen widget that shows what's due soon, without opening Calendar. It reads the
Google Calendar the Flask app already pushes events into via that calendar's free, secret,
read-only ICS feed — no new server code, no new Google API scopes, nothing added to the
Flask app.

## One-time setup

1. Install **Scriptable** from the App Store (free).
2. Get the secret ICS URL for the "Syllabus Auto-Scheduler" calendar:
   - Open Google Calendar in a browser → hover the calendar in the left sidebar → **⋮** →
     **Settings and sharing**.
   - Scroll to **Integrate calendar** → copy **Secret address in iCal format**.
   - **Never commit this URL to git** — anyone with it can read your calendar. It only
     ever lives in this device's iOS Keychain (see below), never in a tracked file.
3. In Scriptable, tap **+** to create a new script, paste in the contents of
   `syllabus_widget.js`, and rename it (e.g. "Syllabus Due Soon"). Alternatively, if you
   sync Scriptable via iCloud Drive, drop `syllabus_widget.js` into the
   `iCloud Drive/Scriptable/` folder on your Mac and rename it there.
4. Run the script once manually inside the Scriptable app (tap the script, not a widget).
   It has no saved URL yet, so it will prompt for the secret ICS URL from step 2 — paste
   it in and tap **Save**. It's cached in the Keychain from then on. Confirm the preview
   renders real upcoming items (title, course, relative due date) pulled from the calendar
   the Flask app populates.
5. Long-press your home screen → **+** → search for **Scriptable** → add a small or medium
   widget → tap the placeholder widget → choose the "Syllabus Due Soon" script.

## Notes

- iOS controls widget refresh timing (typically every 15–60+ minutes), not the script —
  changes you push from the Flask app / Google Calendar won't show up on the widget
  instantly.
- A bad/unreachable URL renders a graceful error tile rather than crashing or leaving a
  blank widget.
- No upcoming events renders "Nothing due soon."
- To point the widget at a different calendar later, open Scriptable's console for this
  script and run `Keychain.remove("syllabus_ics_url")` once, then re-run the script
  manually to be prompted again.
- This is a personal, single-timezone tool: a floating or `TZID` timestamp in the feed is
  treated as the device's local wall-clock time rather than doing full IANA timezone
  conversion in the widget script. `Z`-suffixed (UTC) timestamps are converted correctly.

## Before committing

Run this from the repo root before ever committing changes to this directory, to confirm
the secret ICS URL never ended up literally in a tracked file:

```
grep -r "calendar.google.com/calendar/ical" widget/
```

It should print nothing.
