// ------------------------------------------------------------------ sign-in gate
let gateMode = "login";
function gateArt() {
  const W = 800, H = 900, hz = 500;
  let g = `<defs>
    <linearGradient id="sun" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#ffd23f"/><stop offset=".55" stop-color="#ff2fb3"/><stop offset="1" stop-color="#7a1fff"/></linearGradient>
    <mask id="bands"><rect width="${W}" height="${H}" fill="#fff"/>${[0, 1, 2, 3, 4, 5].map(i => `<rect x="0" y="${hz - 150 + i * 26 + i * i * 2}" width="${W}" height="${3 + i * 2.2}" fill="#000"/>`).join("")}</mask>
    <filter id="g" x="-30%" y="-30%" width="160%" height="160%"><feGaussianBlur stdDeviation="3" result="b"/><feMerge><feMergeNode in="b"/><feMergeNode in="SourceGraphic"/></feMerge></filter>
    <clipPath id="sky"><rect width="${W}" height="${hz}"/></clipPath></defs>`;
  g += `<g clip-path="url(#sky)"><circle cx="${W * .56}" cy="${hz}" r="190" fill="url(#sun)" mask="url(#bands)" opacity=".92"/></g>`;
  let seed = 3; const r = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
  for (let i = 0; i < 70; i++) g += `<circle cx="${(r() * W).toFixed(0)}" cy="${(r() * (hz - 60)).toFixed(0)}" r="${(r() * 1.3 + .3).toFixed(1)}" fill="#eeeaff" opacity="${(r() * .6 + .2).toFixed(2)}"/>`;
  g += `<line x1="0" x2="${W}" y1="${hz}" y2="${hz}" stroke="#ff2fb3" stroke-width="2" filter="url(#g)"/>`;
  for (let i = 1; i < 16; i++) { const y = hz + Math.pow(i / 15, 2.1) * (H - hz); g += `<line x1="0" x2="${W}" y1="${y.toFixed(1)}" y2="${y.toFixed(1)}" stroke="#ff2fb3" stroke-opacity="${(.25 + i / 22).toFixed(2)}" stroke-width="1.2"/>`; }
  for (let i = -14; i <= 14; i++) { const x0 = W * .56 + i * 18, x1 = W * .56 + i * 150; g += `<line x1="${x0}" y1="${hz}" x2="${x1}" y2="${H}" stroke="#22e6ff" stroke-opacity=".45" stroke-width="1.1"/>`; }
  $("#gate-art").setAttribute("viewBox", `0 0 ${W} ${H}`); $("#gate-art").setAttribute("preserveAspectRatio", "xMidYMid slice"); $("#gate-art").innerHTML = g;
}
function showGate(status) {
  gateMode = status && !status.configured ? "setup" : "login";
  const setup = gateMode === "setup";
  $("#gate-title").textContent = setup ? "Create the admin account" : "Sign in";
  $("#gate-lede").textContent = setup ? "This gateway has no account yet. Choose a username and password for the console." : "Sign in to manage routing, connectors and keys.";
  $("#gate-code-wrap").hidden = !setup; $("#g-pass2-wrap").hidden = !setup;
  $("#g-pass").autocomplete = setup ? "new-password" : "current-password";
  $("#gate-submit").textContent = setup ? "Create account" : "Sign in";
  $("#gate-error").textContent = "";
  gateArt(); $("#gate").hidden = false;
  (setup ? $("#g-code") : $("#g-user")).focus();
}
async function submitGate(e) {
  e.preventDefault();
  const err = $("#gate-error"), btn = $("#gate-submit"); err.textContent = "";
  const username = $("#g-user").value.trim(), password = $("#g-pass").value;
  if (!username || !password) { err.textContent = "Enter a username and password."; return; }
  if (gateMode === "setup" && password !== $("#g-pass2").value) { err.textContent = "The passwords don't match."; $("#g-pass2").focus(); return; }
  btn.disabled = true;
  try {
    const path = gateMode === "setup" ? "/humboldt/auth/setup" : "/humboldt/auth/login";
    const r = await api("POST", path, {username, password, setup_code: $("#g-code").value.trim()});
    S.username = r.username; $("#g-pass").value = ""; $("#g-pass2").value = "";
    $("#gate").hidden = true; await start();
  } catch (x) { err.textContent = x.message; }
  btn.disabled = false;
}
