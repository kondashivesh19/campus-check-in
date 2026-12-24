import { useEffect, useState, type FormEvent } from "react";
import { Camera, Cpu, UserRoundPlus } from "lucide-react";

interface CameraStatus {
  cameraEnabled: boolean;
  modelReady: boolean;
  task: { name: string; state: string; message: string } | null;
}

export default function CameraWorkspace({ live }: { live: boolean }) {
  const [job, setJob] = useState<CameraStatus | null>(null);
  const [message, setMessage] = useState("");
  const [location, setLocation] = useState("Main Entrance");
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    if (!live) return;
    const controller = new AbortController();
    const refresh = () => fetch("/api/status", { signal: controller.signal })
      .then(response => {
        if (!response.ok) throw new Error("Unable to load the camera service");
        return response.json();
      }).then(setJob).catch(error => {
        if (error.name !== "AbortError") setJob(null);
      });
    refresh();
    const timer = window.setInterval(refresh, 2500);
    return () => { controller.abort(); window.clearInterval(timer); };
  }, [live]);

  async function request(path: string, input: Record<string, string> = {}) {
    setBusy(true);
    setMessage("");
    try {
      const response = await fetch(`/api/${path}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(input),
      });
      const data = await response.json();
      setMessage(data.message || "Request complete");
    } catch {
      setMessage("The local camera service did not respond.");
    } finally {
      setBusy(false);
    }
  }

  function collect(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const data = new FormData(event.currentTarget);
    request("collect-faces", { personId: String(data.get("personId")), personName: String(data.get("personName")) });
  }

  const disabled = !job?.cameraEnabled || busy || job.task?.state === "running";
  return <div className="camera-workspace">
    <p className="dashboard-notice" role="status">
      {live ? job?.cameraEnabled ? "Local camera service enabled. Camera windows open on the server computer." : "Camera jobs are unavailable. Start the local service with camera support to use these controls." : "Demo mode uses fictional records. Camera controls are available in local mode."}
    </p>
    {message && <p className="dashboard-notice" role="status">{message}</p>}
    {job?.task && <p className="dashboard-notice" role="status">{job.task.name} · {job.task.message}</p>}
    <div className="camera-grid">
      <form className="dashboard-panel camera-card" onSubmit={collect}>
        <UserRoundPlus size={22} /><h2>Enroll a student</h2>
        <label>Student ID<input name="personId" required inputMode="numeric" pattern="[0-9]{1,12}" placeholder="101" /></label>
        <label>Student name<input name="personName" required maxLength={100} placeholder="Full name" /></label>
        <button className="dashboard-button primary" disabled={disabled} type="submit">Open capture window</button>
      </form>
      <section className="dashboard-panel camera-card">
        <Cpu size={22} /><h2>Train the model</h2><p>Build a new model from the current local enrollment.</p>
        <button className="dashboard-button" type="button" disabled={disabled} onClick={() => request("train-model")}>Start training</button>
      </section>
      <section className="dashboard-panel camera-card">
        <Camera size={22} /><h2>Recognition session</h2>
        <label>Check-in location<input value={location} maxLength={80} onChange={event => setLocation(event.target.value)} /></label>
        <button className="dashboard-button" type="button" disabled={disabled || !job?.modelReady || !location.trim()} onClick={() => request("start-recognition", { location })}>Start recognition</button>
      </section>
    </div>
  </div>;
}
