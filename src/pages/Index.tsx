import { useCallback, useEffect, useState } from "react";
import { Activity, Camera, ChevronRight, ClipboardList, Download, LayoutGrid, MapPin, RefreshCcw, ScanLine, Search, Users } from "lucide-react";
import CameraWorkspace from "@/attendance/CameraWorkspace";
import RecordsTable from "@/attendance/RecordsTable";
import { dayKey, filterRecords, recentDays, recordsToCsv, type AttendanceRecord } from "@/attendance/records";
import { makeSampleRecords } from "@/attendance/sampleRecords";
import "./dashboard.css";

const sections = [
  { id: "overview", label: "Overview", icon: LayoutGrid },
  { id: "records", label: "Attendance records", icon: ClipboardList },
  { id: "camera", label: "Camera workspace", icon: Camera },
] as const;
type Section = typeof sections[number]["id"];

const sample = makeSampleRecords();
const number = new Intl.NumberFormat();

function exportRecords(records: AttendanceRecord[]) {
  const link = document.createElement("a");
  const url = URL.createObjectURL(new Blob([recordsToCsv(records)], { type: "text/csv;charset=utf-8" }));
  link.href = url;
  link.download = `campus-check-ins-${dayKey(new Date())}.csv`;
  link.click();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export default function Index() {
  const [section, setSection] = useState<Section>("overview");
  const [live, setLive] = useState(false);
  const [liveRecords, setLiveRecords] = useState<AttendanceRecord[]>([]);
  const [network, setNetwork] = useState<"loading" | "ready" | "error">("loading");
  const [query, setQuery] = useState("");
  const [location, setLocation] = useState("");
  const [period, setPeriod] = useState(7);
  const records = live ? liveRecords : sample;

  const refresh = useCallback(async (signal?: AbortSignal) => {
    setNetwork("loading");
    try {
      const response = await fetch("/api/logs", { signal });
      if (!response.ok) throw new Error("Unable to load logs");
      const data = await response.json();
      if (!Array.isArray(data.logs)) throw new Error("Invalid logs");
      setLiveRecords(data.logs);
      setNetwork("ready");
    } catch (error) {
      if (error instanceof Error && error.name === "AbortError") return;
      setLiveRecords([]);
      setNetwork("error");
    }
  }, []);

  useEffect(() => {
    if (!live) return;
    const controller = new AbortController();
    refresh(controller.signal);
    return () => controller.abort();
  }, [live, refresh]);

  const days = recentDays(period);
  const dayCounts = days.map(day => ({ day, count: records.filter(rec => rec.timestamp.slice(0, 10) === dayKey(day)).length }));
  const allowedDays = new Set(days.map(dayKey));
  const current = records.filter(rec => allowedDays.has(rec.timestamp.slice(0, 10)));
  const locations = [...new Set(records.map(record => record.location))].sort();
  const locationCounts = locations.map(name => ({ name, count: current.filter(record => record.location === name).length }))
    .filter(item => item.count > 0).sort((a, b) => b.count - a.count);
  const filtered = filterRecords(records, query, location);
  const maxCount = Math.max(1, ...dayCounts.map(item => item.count));
  const metrics = [
    { title: "Check-ins", value: current.length, icon: Activity, note: "Recorded events" },
    { title: "Students seen", value: new Set(current.map(record => record.person_id)).size, icon: Users, note: "Unique student IDs" },
    { title: "Active locations", value: locationCounts.length, icon: MapPin, note: "Locations with activity" },
  ];

  return <div className="campus-shell">
    <aside className="campus-sidebar">
      <div className="campus-brand"><div className="campus-logo"><ScanLine size={22} /></div><div>Campus Check-In<small>Attendance console</small></div></div>
      <nav aria-label="Attendance workspace">
        {sections.map(({ id, label, icon: Icon }) => <button type="button" key={id} onClick={() => setSection(id)} aria-current={section === id ? "page" : undefined}>
          <Icon size={18} />{label}
        </button>)}
      </nav>
      <div className="mode-selector">
        <label htmlFor="workspace-mode">Data source</label>
        <select id="workspace-mode" value={live ? "live" : "demo"} onChange={event => { setLive(event.target.value === "live"); setLocation(""); }}>
          <option value="demo">Demo records</option><option value="live">Local service</option>
        </select>
      </div>
    </aside>
    <main className="campus-main">
      <header className="campus-topbar"><span>Attendance</span><ChevronRight size={14} /><strong>{sections.find(item => item.id === section)?.label}</strong>
        <span className={`mode-pill ${live && network === "ready" ? "mode-live" : ""}`}><i />{live ? ({ loading: "Connecting", ready: "Local service", error: "Service offline" }[network]) : "Demo data"}</span>
      </header>
      <div className="campus-content">
        <div className="campus-heading"><div>
          <h1>{section === "overview" ? "Attendance overview" : sections.find(item => item.id === section)?.label}</h1>
          <p>{section === "overview" ? "Review check-ins across campus locations." : section === "records" ? "Search, filter, and export individual check-ins." : "Manage enrollment, model training, and local recognition."}</p>
        </div>
        {section === "overview" && <label className="select-period">Date range<select value={period} onChange={event => setPeriod(Number(event.target.value))}><option value={7}>Last 7 days</option><option value={3}>Last 3 days</option></select></label>}
        </div>
        {live && network === "error" && section !== "camera" && <p className="dashboard-notice" role="alert">The local service is offline. Start the Flask server, then <button type="button" onClick={() => refresh()}>retry</button>.</p>}
        {section === "overview" && <>
          <div className="metric-grid">{metrics.map(({ title, value, icon: Icon, note }) => <div key={title} className="dashboard-panel metric-card"><span className="metric-label">{title}</span><span className="metric-icon"><Icon size={17} /></span><strong>{number.format(value)}</strong><small>{note}</small></div>)}</div>
          <div className="chart-grid">
            <section className="dashboard-panel chart-card"><h2>Check-in activity</h2><p>Events recorded per day</p>
              <div className="activity-bars" role="list" aria-label="Daily check-in counts">
                {dayCounts.map(({ day, count }) => <div key={dayKey(day)} role="listitem" className="activity-day" aria-label={`${dayKey(day)}: ${count} check-ins`}>
                  <div className="activity-column"><span>{count}</span><i style={{ height: `${Math.max(2, count / maxCount * 118)}px` }} /></div>
                  <small>{day.toLocaleDateString(undefined, { weekday: "short" })}</small>
                </div>)}
              </div>
            </section>
            <section className="dashboard-panel chart-card"><h2>Activity by location</h2><p>Share of recorded events</p>
              <ul className="location-bars">{locationCounts.map(({ name, count }) => <li key={name}><div><span>{name}</span><strong>{Math.round(count / current.length * 100)}%</strong></div><div className="location-track"><i style={{ width: `${count / current.length * 100}%` }} /></div></li>)}</ul>
              {!locationCounts.length && <p className="dashboard-empty">No location activity in this period.</p>}
            </section>
          </div>
          <section className="dashboard-panel">
            <div className="panel-heading"><div><h2>Recent check-ins</h2><p>The latest records in this date range</p></div><button type="button" className="dashboard-button" onClick={() => setSection("records")}>View all <ChevronRight size={15} /></button></div>
            <RecordsTable records={current.slice(0, 5)} />
          </section>
        </>}
        {section === "records" && <section className="dashboard-panel">
          <div className="panel-heading records-filters">
            <label className="record-search"><Search size={16} /><input aria-label="Search student" placeholder="Search name or ID" value={query} onChange={event => setQuery(event.target.value)} /></label>
            <select aria-label="Filter by location" value={location} onChange={event => setLocation(event.target.value)}><option value="">All locations</option>{locations.map(name => <option key={name}>{name}</option>)}</select>
            {live && <button type="button" className="dashboard-button" disabled={network === "loading"} onClick={() => refresh()}><RefreshCcw size={15} /> Refresh</button>}
            <button type="button" className="dashboard-button primary export-button" disabled={!filtered.length} onClick={() => exportRecords(filtered)}><Download size={16} /> Export CSV</button>
          </div>
          <RecordsTable records={filtered} />
        </section>}
        {section === "camera" && <CameraWorkspace live={live} />}
      </div>
    </main>
  </div>;
}
