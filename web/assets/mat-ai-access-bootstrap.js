/* One-click authenticated demo link support.
 * The access token is carried in the URL fragment, which browsers do not send
 * to the server. Store it in the existing page-specific localStorage key and
 * immediately remove it from the address bar.
 */
(() => {
  const prefix = "#access_token=";
  const hash = window.location.hash || "";
  if (!hash.startsWith(prefix)) return;
  let token = "";
  try {
    token = decodeURIComponent(hash.slice(prefix.length).split("&", 1)[0]);
  } catch (_error) {
    return;
  }
  if (!token || token.length > 512 || /[\u0000-\u001f\u007f]/.test(token)) {
    return;
  }
  try {
    localStorage.setItem("materialsAgentStudioApiKey", token);
    localStorage.setItem("materialsChatApiKey", token);
    window.history.replaceState(
      null,
      "",
      window.location.pathname + window.location.search,
    );
  } catch (_error) {
    // Private browsing/storage restrictions leave the manual settings field.
  }
})();

