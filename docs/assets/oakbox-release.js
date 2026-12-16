// Points the OAK box download links at its newest release.
//
// Every OAK box release so far is marked a pre-release on GitHub, so /releases/latest (which skips
// pre-releases) is a 404. This asks the API for the newest published release instead, and fills in:
//   [data-oakbox-download]  href = the Windows installer, text gains the version
//   [data-oakbox-installer] href = the Windows installer, text left alone
//   [data-oakbox-portable]  href = the portable zip
//   [data-oakbox-release]   href = the release's page
//   [data-oakbox-version]   text = "Version 0.0.2, 21 November 2026"
// Until it answers, or if it can't (offline, rate limit), the links keep the href they were written
// with: the releases page.
(function () {
  var API = 'https://api.github.com/repos/larsiusprime/oakbox/releases?per_page=10';
  var KEY = 'oakbox-release';

  function apply(r) {
    each('[data-oakbox-download]', function (a) {
      if (r.installer) a.href = r.installer;
      if (!a.dataset.label) a.dataset.label = a.textContent.trim();
      a.textContent = a.dataset.label + ' (' + r.version + ')';
    });
    each('[data-oakbox-installer]', function (a) { if (r.installer) a.href = r.installer; });
    each('[data-oakbox-portable]', function (a) { if (r.portable) a.href = r.portable; });
    each('[data-oakbox-release]', function (a) { a.href = r.page; });
    each('[data-oakbox-version]', function (el) {
      var when = new Date(r.published);
      el.textContent = 'Version ' + r.version +
        (isNaN(when) ? '' : ', ' + when.toLocaleDateString(undefined, { day: 'numeric', month: 'long', year: 'numeric' }));
    });
  }

  function each(selector, fn) {
    Array.prototype.forEach.call(document.querySelectorAll(selector), fn);
  }

  function pick(releases) {
    // The API lists newest first. Take the newest that's published and has an installer.
    for (var i = 0; i < releases.length; i++) {
      var rel = releases[i];
      if (rel.draft) continue;
      var installer = asset(rel, /-setup\.exe$/i);
      if (!installer) continue;
      return {
        version: String(rel.tag_name).replace(/^v/, ''),
        published: rel.published_at,
        page: rel.html_url,
        installer: installer,
        portable: asset(rel, /portable\.zip$/i)
      };
    }
    return null;
  }

  function asset(rel, pattern) {
    var found = (rel.assets || []).filter(function (a) { return pattern.test(a.name); })[0];
    return found ? found.browser_download_url : null;
  }

  // One request per visit, not per page: GitHub allows 60 an hour from an address.
  try {
    var saved = JSON.parse(sessionStorage.getItem(KEY));
    if (saved) { apply(saved); return; }
  } catch (e) { /* no storage: just ask */ }

  if (!window.fetch) return;
  fetch(API, { headers: { Accept: 'application/vnd.github+json' } })
    .then(function (res) { return res.ok ? res.json() : Promise.reject(res.status); })
    .then(function (releases) {
      var r = pick(releases);
      if (!r) return;
      apply(r);
      try { sessionStorage.setItem(KEY, JSON.stringify(r)); } catch (e) { /* fine */ }
    })
    .catch(function () { /* the links already go to the releases page */ });
})();
