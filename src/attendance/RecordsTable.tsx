import type { AttendanceRecord } from "./records";

export default function RecordsTable({ records }: { records: AttendanceRecord[] }) {
  return <div className="records-scroll">
    <table className="records-table">
      <thead><tr><th>Student</th><th>Location</th><th>Check-in</th><th>Match score</th></tr></thead>
      <tbody>{records.map((record, index) => <tr key={`${record.timestamp}-${record.person_id}-${index}`}>
        <td><div className="student-cell"><span className="student-initials" aria-hidden="true">{record.person_name.split(" ").slice(0, 2).map(word => word[0]).join("")}</span><div><strong>{record.person_name}</strong><small>ID {record.person_id}</small></div></div></td>
        <td>{record.location}</td>
        <td className="record-time">{record.timestamp}</td>
        <td>{record.confidence && Number.isFinite(Number(record.confidence)) ? <span className="score-pill">{Math.round(Number(record.confidence) * 100)}%</span> : "—"}</td>
      </tr>)}</tbody>
    </table>
    {records.length === 0 && <p className="dashboard-empty">No check-ins match this view.</p>}
  </div>;
}
