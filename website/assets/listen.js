// Give every link to a sound file (FLAC) a player, placed before the link
// (results pages, listening sections; docs/design/listening-samples.md V7).
// The Markdown keeps plain links, which GitHub shows and downloads.
document.addEventListener("DOMContentLoaded", () => {
  for (const link of document.querySelectorAll('a[href$=".flac"], a[href$=".wav"]')) {
    const player = document.createElement("audio");
    player.controls = true;
    player.preload = "none";
    player.src = link.href;
    player.className = "listen";
    link.before(player);
  }
});
