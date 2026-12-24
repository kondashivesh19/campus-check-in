export interface AttendanceRecord {
  timestamp: string;
  person_id: string;
  person_name: string;
  location: string;
  confidence?: string;
}

export function dayKey(date: Date) {
  return [date.getFullYear(), date.getMonth() + 1, date.getDate()]
    .map((value, index) => String(value).padStart(index === 0 ? 4 : 2, "0")).join("-");
}

export function recentDays(count: number) {
  const today = new Date();
  return Array.from({ length: count }, (_, index) =>
    new Date(today.getFullYear(), today.getMonth(), today.getDate() - (count - index - 1)));
}

export function filterRecords(records: AttendanceRecord[], query: string, location: string) {
  const term = query.trim().toLowerCase();
  return records.filter(record =>
    (location === "" || record.location === location)
    && [record.person_id, record.person_name].some(value => value.toLowerCase().includes(term)),
  );
}

function csvCell(value: string) {
  const literal = /^[\s]*[=+\-@\t\r]/.test(value) ? `'${value}` : value;
  return `"${literal.replace(/"/g, '""')}"`;
}

export function recordsToCsv(records: AttendanceRecord[]) {
  return [
    "Timestamp,Student ID,Name,Location,Confidence",
    ...records.map(record => [
      record.timestamp, record.person_id, record.person_name, record.location, record.confidence ?? "",
    ].map(csvCell).join(",")),
  ].join("\r\n");
}
