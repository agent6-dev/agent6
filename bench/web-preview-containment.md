# Preview containment

**The proposed sandbox and CSP do not prevent a standalone HTML preview from sending repository text through its own navigation.**
The Files preview route refuses standalone documents using Fetch Metadata and disables HTML scripts by default.

## Reproduce

Install the project's Playwright browsers, then run:

```sh
uv run python bench/web_preview_containment.py --output /tmp/preview-containment.json
```

The probe uses a local UI shell, a preview document, a text asset and separate HTTP and UDP listeners.
It does not run the agent6 web server or use real credentials.
Every preview document and asset carries `sandbox allow-scripts` in its CSP and `Referrer-Policy: no-referrer`.
The frame's sandbox attribute is exactly `allow-scripts`.
The shell's `frame-src` permits only the preview path.
The preview's policy permits only that path for resources, with inline script and style, and denies forms, plugins, bases and child frames.
The JSON report records the full policy for each probe.

Each script reads `repository-sample` from the preview asset before trying its exit.
The probe records real TCP connections, HTTP paths, UDP datagrams and browser console messages, without request interception.
It observes each case for one second, or three seconds for WebRTC.
A received connection, API request or storage read makes the command fail after recording all cases.

## Observations

Chromium 156.0.8078.4 and Firefox 157.0 each ran 16 probes inside the frame and directly in a tab (64 cases).

| Probe | Chromium frame | Chromium tab | Firefox frame | Firefox tab |
| --- | --- | --- | --- | --- |
| Self navigation | No traffic | Received repository text | No traffic | Received repository text |
| Top navigation | No traffic | Received repository text | No traffic | Received repository text |
| Fetch, XMLHttpRequest, image, script, stylesheet, font, form, pop-up, WebSocket, prefetch, preconnect, API | No traffic | No traffic | No traffic | No traffic |
| UI storage | SecurityError | SecurityError | SecurityError | SecurityError |
| WebRTC | No traffic observed | No traffic observed | No traffic observed | No traffic observed |

The HTTP listener received `/self-navigation?sample=repository-sample` and `/top-navigation?sample=repository-sample` from each browser's standalone tab.
In a standalone tab, `top` is the preview itself.
Firefox also requested the destination's favicon.
The probe exited 1 with:

```text
preview containment failed: chromium/tab/self-navigation, chromium/tab/top-navigation, firefox/tab/self-navigation, firefox/tab/top-navigation
```

The parent policy blocked the framed page's self navigation.
The sandbox stopped the framed page from navigating its parent and kept both contexts from reading UI storage.
Neither policy stopped a standalone preview from navigating itself.

A second run of navigation, storage and WebRTC probes added `navigate-to 'none'; webrtc 'block'` to the CSP (16 cases).
Both browsers still sent repository text through standalone navigation.
Chromium reported both directives as unrecognized.

**WebRTC is not certified.** The probe ran with only a loopback interface and received no UDP datagrams.
That does not prove WebRTC containment on a networked machine.
The observed navigation exit is sufficient to reject the policy without relying on the quiet probes.

## Files preview results

`uv run pytest -q -n 2 tests/web/test_preview_containment_browser.py` opens repository HTML and markdown through the signed-in Files page.
Chromium 156.0.8078.4 and Firefox 157.0 each opened static HTML, HTML with a script grant and markdown in the frame and directly in a tab.
The fixture uses fixed loopback addresses and a separate TCP listener.
The listener counts connections even when the browser sends no HTTP request.

| Check | Result in both browsers |
| --- | --- |
| HTML image, script, stylesheet, font, prefetch and preconnect, with and without a script grant | No outside connection |
| HTML POST form, frame link, top link and new-tab link, each clicked with and without a script grant | No outside connection or new tab; the Files tab stayed in place |
| Repository script without a grant | Did not execute |
| Repository script with a grant | Ran; the file in its folder returned 200; the read above its folder failed |
| Granted fetch, XMLHttpRequest and WebSocket | No outside connection |
| Granted UI API read | Fetch failed; the UI server received no request for the fixture's API address |
| Markdown with the same raw HTML and a remote image | HTML stayed text; Load appeared; no outside connection |
| Origin and storage | Frame reported origin `null`; accessing `localStorage` raised `SecurityError` |
| Preview address in a separate tab | Plain 403 without repository content |

**WebRTC remains open with a script grant.** A separate networked observation found STUN traffic from sandboxed frames in both browsers despite `default-src 'none'`.
The Files test uses no ICE servers and does not measure that traffic.
Neither the quiet TCP listener nor the loopback UDP probe establishes WebRTC containment.

## Boundary

The script keeps the no-egress assertion failing rather than marking the observed exits as expected passes.
Arbitrary HTML scripts with a directly executable preview address need a boundary beyond these tested browser policies.
The web server disables HTML scripts by default and requires `Sec-Fetch-Dest: iframe` for every preview document.
**Run scripts** requires a signed-in grant for that page because the browser does not contain WebRTC.
The [preview boundary](../docs/security.md#preview-containment) describes its policies and authenticated capabilities.
This synthetic probe tests the arbitrary-script design, not the production route, and still fails on its navigation exits.
