// Report observation freshness separately from the direction of market risk.
function showQuality(data, published) {
  const quality = data.quality;
  const day = published?.slice(0, 10);
  const overdue = !day || !Number.isFinite(Date.parse(day)) ||
    Date.now() - Date.parse(day) > 3 * 86400000;
  const label = overdue ? 'Snapshot overdue' : quality?.label || 'Unverified';
  const panel = document.getElementById('inputHealth');
  const issues = quality?.issues || [];
  const summary = document.createElement('summary');
  summary.textContent = 'Data quality · ' + label + (issues.length ? ' · ' + issues.join(', ') : '');
  panel.replaceChildren(summary);
  if (overdue || issues.length) panel.open = true;
  const add = text => {
    const line = document.createElement('div');
    line.textContent = text;
    panel.append(line);
  };
  if (overdue) add('Check the last successful update before interpreting these readings.');
  if (!quality) add('This snapshot predates per-source checks.');
  for (const [key, item] of Object.entries(quality?.inputs || {})) {
    const name = key === 'jgb10' ? 'Japan 10-year yield (monthly)' : key;
    const lag = item.stale_days == null ? '' : ' · lag ' + item.stale_days +
      ' weekdays (limit ' + item.lag_tolerance_bdays + ')';
    add(name + ' · ' + (item.source_date || '—') + ' · ' + item.status + lag);
  }
  if (issues.includes('jgb10')) add('US–Japan yield spread excluded. Other checks remain available.');
  return label;
}

function goldComparison(rows, snapshot) {
  const history = rows.filter(row => row?.spark && row.drivers &&
    /^\d{4}-\d\d-\d\d$/.test(row.updated_at) && row.updated_at < snapshot.updated_at);
  history.push(snapshot);
  const previous = history.at(-2);
  const labels = {return: '3M return', extension: 'Distance to 200DMA', drawdown: '3M drawdown',
    flows: '21D holdings', yields: 'Real yields', correlation: 'Yield correlation'};
  const changes = Object.entries(labels)
    .filter(([key]) => Number.isFinite(snapshot.drivers[key]) && Number.isFinite(previous?.drivers[key]))
    .map(([key, label]) => ({label, delta: snapshot.drivers[key] - previous.drivers[key]}));
  const movers = changes.filter(item => item.delta !== 0)
    .sort((a, b) => Math.abs(b.delta) - Math.abs(a.delta)).slice(0, 3);
  return {history, previous, movers, comparable: changes.length};
}
