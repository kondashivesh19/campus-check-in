import { dayKey, recentDays, type AttendanceRecord } from "./records";

const students = ["Avery Chen", "Jordan Reed", "Morgan Lane", "Riley Park", "Sam Rivera", "Taylor Brooks",
  "Jamie Patel", "Alex Tan", "Charlie Martin", "Robin James", "Cameron Fox", "Quinn Hayes"];
const locations = ["Main Entrance", "Library", "Engineering Lab", "Lecture Hall"];

export function makeSampleRecords(): AttendanceRecord[] {
  return recentDays(7).flatMap((date, index) =>
    Array.from({ length: [16, 23, 18, 30, 25, 19, 28][index] }, (_, visit) => {
      const student = visit % students.length;
      const hours = String(8 + Math.floor(visit / 6)).padStart(2, "0");
      const minutes = String((visit * 7) % 60).padStart(2, "0");
      return {
        person_id: String(101 + student),
        person_name: students[student],
        location: locations[(visit + index * 2) % locations.length],
        timestamp: `${dayKey(date)} ${hours}:${minutes}:00`,
        confidence: (0.86 + ((visit * 3 + index) % 13) / 100).toFixed(2),
      };
    }),
  ).sort((left, right) => right.timestamp.localeCompare(left.timestamp));
}
