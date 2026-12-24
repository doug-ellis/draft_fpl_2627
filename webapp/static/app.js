// Keeps entering picks fast: Enter records, the search box gets the keyboard back, and every
// click says which pick it was made for, so the server can ignore clicks on an old screen.
(function () {
  function send(name, data) {
    Shiny.setInputValue(name, data, { priority: "event" });
  }

  document.addEventListener("click", function (event) {
    const button = event.target.closest("[data-event]");
    if (button) {
      const { player, token, number } = button.dataset;
      send(button.dataset.event, { player, token, number });
      return;
    }
    const copy = event.target.closest("[data-copy]");
    if (copy) {
      navigator.clipboard.writeText(document.getElementById(copy.dataset.copy).textContent).then(
        () => { copy.textContent = "Copied"; },
        () => { copy.textContent = "Could not copy: select the text instead"; });
    }
  });

  document.addEventListener("keydown", function (event) {
    const screen = document.querySelector(".draft");
    if (!screen || !screen.offsetParent) return;
    const search = document.getElementById(screen.dataset.search);
    if (event.target === search && event.key === "Enter" && !event.repeat) {
      event.preventDefault();
      const status = screen.querySelector(".status");
      if (search.value.trim() && status.dataset.token) {
        send(screen.dataset.pickEvent, { text: search.value, token: status.dataset.token, number: status.dataset.number });
      }
      return;
    }
    if (event.target === search && event.key === "Escape") {
      clearSearch(search);
      return;
    }
    // Typing anywhere else on the draft screen goes to the search box.
    const busy = event.target.closest("input:not([type=radio]), select, textarea, .modal");
    if (!busy && event.key.length === 1 && event.key !== " " && !event.ctrlKey && !event.metaKey && !event.altKey) {
      search.focus();
    }
  });

  function clearSearch(search) {
    search.value = "";
    search.dispatchEvent(new Event("change", { bubbles: true }));
  }

  document.addEventListener("DOMContentLoaded", function () {
    // When a draft opens, put the cursor in the search box.
    $(document).on("shiny:value", function (event) {
      if (event.name !== "live_draft-page") return;
      setTimeout(function () {
        const screen = document.querySelector(".draft");
        if (screen) document.getElementById(screen.dataset.search).focus();
      }, 0);
    });
    Shiny.addCustomMessageHandler("draft-next", function (message) {
      const search = document.getElementById(message.search);
      if (!search) return;
      clearSearch(search);
      search.focus();
    });
  });
})();
