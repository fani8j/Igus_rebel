// Scenario for test_frontend_lan.py: what the shell shows about LAN access (side-panel chip, top-bar note) for the overview it was given.
module.exports = async (H) => {
  const { text, go, settle, elements } = H;
  await go('#/datasets');
  await settle(20);
  return { chips: text(elements.chips), chipTitles: elements.chips.children.map((c) => c.attrs.title || ''), noteHidden: !!elements['lan-note'].hidden, note: text(elements['lan-note']) };
};
