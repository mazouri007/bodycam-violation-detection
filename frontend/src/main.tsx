import React, { useEffect, useMemo, useRef, useState } from 'react';
import { createRoot } from 'react-dom/client';
import {
  Activity,
  AlertTriangle,
  CheckCircle2,
  Clock3,
  Download,
  FileText,
  ListChecks,
  Play,
  RefreshCw,
  Search,
  Trash2,
  Upload,
  Video
} from 'lucide-react';
import './styles.css';

const API_BASE = import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:8000';

type JobStatus = {
  job_id: string;
  status: 'queued' | 'running' | 'review_ready' | 'fine_running' | 'completed' | 'failed';
  created_at?: string;
  updated_at?: string;
  source_name?: string;
  report_url?: string;
  report_html_url?: string;
  error?: string | null;
  static_conf?: number;
  progress?: {
    stage: string;
    current_clip?: number;
    total_clips?: number | null;
    message?: string;
  };
  risk_stats?: Report['risk_stats'];
  summary?: Report['summary'];
};

type StaticHitFrame = {
  timestamp_sec: number;
  frame_index: number;
  box_count: number;
  max_confidence: number | null;
  image_url: string;
  annotated_url: string;
};

type Segment = {
  clip_id: string;
  index: number;
  start_sec: number;
  end_sec: number;
  duration_sec: number;
  risk_score: number;
  clip_video_url: string;
  static: {
    sampled_frame_count: number;
    hit_frame_count: number;
    total_boxes: number;
    max_confidence: number | null;
    hit_frames: StaticHitFrame[];
  };
  coarse: {
    predicted_label: string;
    scores: Record<string, number>;
    is_violation_candidate: boolean;
  };
  fine?: {
    output_video_url: string;
    result_json_url: string;
    summary: Record<string, unknown>;
    top_labels: { timestamp_sec: number; label: string; score: number }[];
  } | null;
};

type Report = {
  job_id: string;
  status: string;
  summary: {
    source_name: string;
    source_video_url: string;
    duration_sec: number;
    fps: number;
    frame_count: number;
    width: number;
    height: number;
    segment_count: number;
    processed_segment_count: number;
    elapsed_sec: number;
    device: string;
  };
  thresholds: {
    static_conf: number;
    static_sample_fps: number;
    coarse_fight: number;
    clip_seconds: number;
    clip_overlap_seconds: number;
  };
  models: Record<string, string>;
  risk_stats: {
    static_smoking_segments: number;
    dynamic_candidate_segments: number;
    fine_reviewed_segments: number;
    highest_risk_segment?: {
      clip_id: string;
      start_sec: number;
      end_sec: number;
      risk_score: number;
    } | null;
  };
  segments: Segment[];
};

type ViolationEvent = {
  id: string;
  index: number;
  kind: 'smoking' | 'conflict';
  label: string;
  segment: Segment;
};

function apiUrl(path: string) {
  return `${API_BASE}${path}`;
}

function assetUrl(path?: string | null) {
  if (!path) return '';
  if (path.startsWith('http://') || path.startsWith('https://')) return path;
  return `${API_BASE}${path}`;
}

function formatTime(seconds?: number | null) {
  if (seconds === undefined || seconds === null) return '-';
  const minutes = Math.floor(seconds / 60);
  const sec = seconds - minutes * 60;
  return `${String(minutes).padStart(2, '0')}:${sec.toFixed(2).padStart(5, '0')}`;
}

function percent(value?: number | null) {
  if (value === undefined || value === null) return '-';
  return `${(value * 100).toFixed(1)}%`;
}

async function getJson<T>(path: string): Promise<T> {
  const response = await fetch(apiUrl(path));
  if (!response.ok) throw new Error(await response.text());
  return response.json() as Promise<T>;
}

function StatusPill({ status }: { status: JobStatus['status'] }) {
  const map = {
    queued: { icon: Clock3, text: '排队中' },
    running: { icon: Activity, text: '分析中' },
    review_ready: { icon: FileText, text: '初筛完成' },
    fine_running: { icon: Activity, text: '复核中' },
    completed: { icon: CheckCircle2, text: '已完成' },
    failed: { icon: AlertTriangle, text: '失败' }
  };
  const Icon = map[status].icon;
  return (
    <span className={`status ${status}`}>
      <Icon size={14} />
      {map[status].text}
    </span>
  );
}

function violationEvents(report: Report | null): ViolationEvent[] {
  if (!report) return [];
  const events: ViolationEvent[] = [];
  for (const segment of report.segments) {
    if (segment.static.hit_frame_count > 0) {
      events.push({
        id: `${segment.clip_id}:smoking`,
        index: events.length + 1,
        kind: 'smoking',
        label: '抽烟',
        segment
      });
    }
    if (segment.coarse.is_violation_candidate || segment.fine) {
      events.push({
        id: `${segment.clip_id}:conflict`,
        index: events.length + 1,
        kind: 'conflict',
        label: '肢体冲突',
        segment
      });
    }
  }
  return events;
}

function behaviorName(event: ViolationEvent) {
  return `违规行为 ${event.index}`;
}

function behaviorConfidence(event: ViolationEvent) {
  if (event.kind === 'conflict') return event.segment.coarse.scores.fight || 0;
  return event.segment.static.max_confidence || 0;
}

function bestStaticFrame(segment: Segment) {
  return [...segment.static.hit_frames].sort((a, b) => (b.max_confidence || 0) - (a.max_confidence || 0))[0] || null;
}

function eventTimeLabel(event: ViolationEvent) {
  if (event.kind === 'smoking') {
    const timestamp = bestStaticFrame(event.segment)?.timestamp_sec ?? event.segment.start_sec;
    return formatTime(timestamp);
  }
  return `${formatTime(event.segment.start_sec)} - ${formatTime(event.segment.end_sec)}`;
}

const violationActionLabels: Record<string, string> = {
  'fight/hit (a person)': '打斗/击打',
  'grab (a person)': '抓拽',
  'push (another person)': '推搡'
};

function fineViolationActions(segment: Segment | null) {
  if (!segment?.fine?.top_labels?.length) return [];
  const byLabel = new Map<string, { label: string; score: number }>();
  for (const item of segment.fine.top_labels) {
    const mapped = violationActionLabels[item.label];
    if (!mapped || item.score < 0.4) continue;
    const current = byLabel.get(mapped);
    if (!current || item.score > current.score) {
      byLabel.set(mapped, { label: mapped, score: item.score });
    }
  }
  return [...byLabel.values()].sort((a, b) => b.score - a.score);
}

function UploadPanel({
  onCreated,
  selectedJob,
  report,
  onStartFineReview,
  fineStarting,
  activeUploadJobId,
  onFilePicked
}: {
  onCreated: (jobId: string) => void;
  selectedJob: JobStatus | null;
  report: Report | null;
  onStartFineReview: () => Promise<void>;
  fineStarting: boolean;
  activeUploadJobId: string | null;
  onFilePicked: () => void;
}) {
  const [file, setFile] = useState<File | null>(null);
  const [metadata, setMetadata] = useState<{ duration: number; width: number; height: number } | null>(null);
  const [staticConf, setStaticConf] = useState('0.60');
  const [uploading, setUploading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function submit() {
    if (!file) return;
    setUploading(true);
    setError(null);
    try {
      const body = new FormData();
      body.append('file', file);
      body.append('static_conf', staticConf);
      const response = await fetch(apiUrl('/api/jobs'), { method: 'POST', body });
      if (!response.ok) throw new Error(await response.text());
      const payload = (await response.json()) as { job_id: string };
      onCreated(payload.job_id);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setUploading(false);
    }
  }

  const hasPendingUpload = Boolean(file && (!activeUploadJobId || selectedJob?.job_id !== activeUploadJobId));
  const effectiveReport = hasPendingUpload ? null : report;
  const events = violationEvents(effectiveReport);
  const reviewCandidates = events
    .filter((event) => event.kind === 'conflict' && event.segment.coarse.is_violation_candidate && !event.segment.fine)
    .map((event) => event.segment);
  const hasDynamicCandidates = events.some((event) => event.kind === 'conflict' && event.segment.coarse.is_violation_candidate);
  const initialDone =
    !hasPendingUpload &&
    (selectedJob?.status === 'review_ready' || selectedJob?.status === 'fine_running' || selectedJob?.status === 'completed');
  const canStartFineReview =
    Boolean(selectedJob && effectiveReport) &&
    !hasPendingUpload &&
    selectedJob?.status !== 'queued' &&
    selectedJob?.status !== 'running' &&
    selectedJob?.status !== 'fine_running' &&
    reviewCandidates.length > 0;

  return (
    <section className="panel upload-panel">
      <div className="panel-title">
        <Upload size={20} />
        <h2>上传分析</h2>
      </div>
      <label className="dropzone">
        <input
          type="file"
          accept="video/*"
          onChange={(event) => {
            const next = event.target.files?.[0] || null;
            setFile(next);
            setMetadata(null);
            setError(null);
            onFilePicked();
          }}
        />
        <Video size={30} />
        <span>{file ? file.name : '选择一段执法记录仪视频'}</span>
      </label>
      {file && (
        <video
          className="metadata-video"
          src={URL.createObjectURL(file)}
          muted
          onLoadedMetadata={(event) => {
            const video = event.currentTarget;
            setMetadata({ duration: video.duration, width: video.videoWidth, height: video.videoHeight });
          }}
        />
      )}
      <div className="upload-meta">
        <span>处理策略：按时间窗口完成初筛，再按风险时间段复核</span>
        <span>动态违规复核阈值：0.60</span>
        {metadata && <span>视频：{formatTime(metadata.duration)} · {metadata.width}x{metadata.height}</span>}
      </div>
      <label className="field-label">
        静态抽烟阈值
        <select value={staticConf} onChange={(event) => setStaticConf(event.target.value)}>
          <option value="0.40">0.40</option>
          <option value="0.50">0.50</option>
          <option value="0.60">0.60</option>
          <option value="0.70">0.70</option>
        </select>
      </label>
      {error && <div className="error-line">{error}</div>}
      <button className="primary" disabled={!file || uploading} onClick={submit}>
        <Play size={16} />
        {uploading ? '上传中' : initialDone ? '初筛分析已完成' : '启动初筛分析'}
      </button>
      <button className="primary review-action" disabled={!canStartFineReview || fineStarting} onClick={onStartFineReview}>
        <Play size={16} />
        {!report
          ? '等待初筛结果'
          : !hasDynamicCandidates
            ? '无动态违规复核项'
            : reviewCandidates.length === 0
              ? '精细复核已完成'
              : selectedJob?.status === 'fine_running'
                ? '精细复核中'
                : fineStarting
                  ? '提交中'
                  : `执行精细复核（${reviewCandidates.length}项）`}
      </button>
    </section>
  );
}

function JobList({
  jobs,
  selectedJobId,
  onSelect,
  onDelete,
  onRefresh
}: {
  jobs: JobStatus[];
  selectedJobId: string | null;
  onSelect: (jobId: string) => void;
  onDelete: (job: JobStatus) => void;
  onRefresh: () => void;
}) {
  return (
    <section className="panel">
      <div className="panel-title">
        <ListChecks size={20} />
        <h2>任务列表</h2>
        <button className="icon-button" onClick={onRefresh} title="刷新任务">
          <RefreshCw size={16} />
        </button>
      </div>
      <div className="job-list">
        {jobs.length === 0 && <div className="empty">暂无任务</div>}
        {jobs.map((job) => {
          const durationSec = job.summary?.duration_sec;
          const durationText = typeof durationSec === 'number' && Number.isFinite(durationSec)
            ? `时长 ${formatTime(durationSec)}`
            : '时长待生成';
          return (
            <div
              key={job.job_id}
              className={`job-row ${selectedJobId === job.job_id ? 'active' : ''}`}
              onClick={() => onSelect(job.job_id)}
            >
              <div>
                <strong>{job.source_name || job.summary?.source_name || job.job_id}</strong>
                <span>{durationText}</span>
              </div>
              <div className="job-side">
                <StatusPill status={job.status} />
              </div>
              <button
                className="delete-job"
                disabled={job.status === 'queued' || job.status === 'running' || job.status === 'fine_running'}
                onClick={(event) => {
                  event.stopPropagation();
                  onDelete(job);
                }}
                title="删除任务"
              >
                <Trash2 size={15} />
              </button>
            </div>
          );
        })}
      </div>
    </section>
  );
}

function Metric({ label, value }: { label: string; value: string | number }) {
  return (
    <div className="metric">
      <span>{label}</span>
      <strong>{value}</strong>
    </div>
  );
}

function Timeline({ report, selectedId, onSelect }: { report: Report; selectedId: string | null; onSelect: (event: ViolationEvent) => void }) {
  const duration = Math.max(report.summary.duration_sec, 1);
  const events = violationEvents(report);
  return (
    <div className="timeline">
      {events.map((event) => {
        const segment = event.segment;
        const left = (segment.start_sec / duration) * 100;
        const width = Math.max(((segment.end_sec - segment.start_sec) / duration) * 100, 0.7);
        return (
          <button
            key={event.id}
            className={[
              'timeline-segment',
              event.kind === 'conflict' ? 'severity-high' : 'severity-medium',
              selectedId === event.id ? 'selected' : ''
            ].join(' ')}
            style={{ left: `${left}%`, width: `${width}%` }}
            title={`${behaviorName(event)} ${event.label} ${formatTime(segment.start_sec)}-${formatTime(segment.end_sec)}`}
            onClick={() => onSelect(event)}
          />
        );
      })}
    </div>
  );
}

function ReportView({ job, report }: { job: JobStatus | null; report: Report | null }) {
  const [selectedEvent, setSelectedEvent] = useState<ViolationEvent | null>(null);
  const originalVideo = useRef<HTMLVideoElement | null>(null);

  useEffect(() => {
    if (report) {
      const events = violationEvents(report);
      setSelectedEvent(events.find((event) => event.kind === 'conflict') || events[0] || null);
    }
  }, [report?.job_id]);

  if (!job) {
    return (
      <section className="report-placeholder">
        <Search size={32} />
        <span>选择或创建一个任务查看报告</span>
      </section>
    );
  }

  if ((job.status === 'queued' || job.status === 'running') || !report) {
    const total = job.progress?.total_clips || 0;
    const current = job.progress?.current_clip || 0;
    return (
      <section className="panel progress-panel">
        <div className="panel-title">
          <Activity size={20} />
          <h2>{job.source_name || job.job_id}</h2>
          <StatusPill status={job.status} />
        </div>
        <div className="progress-bar">
          <span style={{ width: total ? `${Math.min(100, (current / total) * 100)}%` : '12%' }} />
        </div>
        <div className="progress-meta">
          <span>{job.progress?.message || '等待任务状态'}</span>
          <span>{total ? `${current}/${total}` : job.progress?.stage}</span>
        </div>
        {job.error && <div className="error-line">{job.error}</div>}
      </section>
    );
  }

  const fineProgressClip = job.status === 'fine_running' ? job.progress?.current_clip || 0 : 0;
  const currentJob = job;
  const selectedSegment = selectedEvent?.segment || null;
  const fineVideoUrl = selectedEvent?.kind === 'conflict' ? selectedSegment?.fine?.output_video_url : null;
  const selectedStaticFrame = selectedEvent?.kind === 'smoking' && selectedSegment ? bestStaticFrame(selectedSegment) : null;
  const events = violationEvents(report);
  const fineCandidates = events
    .filter((event) => event.kind === 'conflict' && event.segment.coarse.is_violation_candidate && !event.segment.fine)
    .map((event) => event.segment);

  function selectEvent(event: ViolationEvent) {
    setSelectedEvent(event);
    if (originalVideo.current) {
      originalVideo.current.currentTime = event.segment.start_sec;
    }
  }

  function fineReviewStatus(event: ViolationEvent) {
    const segment = event.segment;
    if (event.kind !== 'conflict') return '无需复核';
    if (!segment.coarse.is_violation_candidate) return '无需复核';
    if (segment.fine) return '已完成';
    if (currentJob.status === 'fine_running') {
      const position = fineCandidates.findIndex((item) => item.clip_id === segment.clip_id) + 1;
      if (position > 0 && position === fineProgressClip) return '复核中';
      if (position > 0) return '等待复核';
    }
    return '待复核';
  }

  return (
    <section className="report-layout">
      <div className="report-header">
        <div>
          <h2>{report.summary.source_name}</h2>
          <span>
            {formatTime(report.summary.duration_sec)} · {report.summary.width}x{report.summary.height} · {report.summary.fps.toFixed(2)} FPS
          </span>
        </div>
        <a className="secondary" href={apiUrl(`/api/jobs/${report.job_id}/report.html`)} target="_blank" rel="noreferrer">
          <Download size={16} />
          导出 HTML
        </a>
      </div>

      <div className="metrics-grid">
        <Metric label="风险行为数量" value={events.length} />
        <Metric label="抽烟风险" value={report.risk_stats.static_smoking_segments} />
        <Metric label="动态违规风险" value={report.risk_stats.dynamic_candidate_segments} />
        <Metric label="已精细复核" value={report.risk_stats.fine_reviewed_segments} />
      </div>

      <Timeline report={report} selectedId={selectedEvent?.id || null} onSelect={selectEvent} />
      {job.status === 'fine_running' && (
        <div className="inline-progress">
          <span>精细复核进行中：{job.progress?.message || '处理中'}</span>
          <strong>{job.progress?.current_clip || 0}/{job.progress?.total_clips || fineCandidates.length}</strong>
        </div>
      )}

      <div className="main-grid">
        <div className="video-stack">
          <div className="video-box">
            <div className="box-title">原始视频</div>
            <video ref={originalVideo} src={assetUrl(report.summary.source_video_url)} controls />
          </div>
          <div className="video-box">
            <div className="box-title">违规画面</div>
            {fineVideoUrl ? (
              <video src={assetUrl(fineVideoUrl)} controls />
            ) : selectedStaticFrame ? (
              <img className="evidence-image" src={assetUrl(selectedStaticFrame.annotated_url)} alt="违规画面" />
            ) : (
              <div className="empty video-empty">当前违规行为暂无复核画面</div>
            )}
          </div>
        </div>

        <aside className="segment-detail">
          {selectedEvent && selectedSegment && (
            <>
              <div className="panel-title compact">
                <FileText size={18} />
                <h3>{behaviorName(selectedEvent)}</h3>
              </div>
              <dl>
                <dt>违规行为</dt>
                <dd>{selectedEvent.label}</dd>
                <dt>{selectedEvent.kind === 'smoking' ? '时刻' : '时间范围'}</dt>
                <dd>{eventTimeLabel(selectedEvent)}</dd>
                <dt>置信度</dt>
                <dd>{percent(behaviorConfidence(selectedEvent))}</dd>
                {selectedEvent.kind === 'conflict' && (
                  <>
                    <dt>复核违规动作</dt>
                    <dd>
                      {fineViolationActions(selectedSegment).length
                        ? fineViolationActions(selectedSegment).map((item) => `${item.label} ${percent(item.score)}`).join('，')
                        : selectedSegment.fine
                          ? '未发现高置信违规动作'
                          : '尚未精细复核'}
                    </dd>
                  </>
                )}
              </dl>
            </>
          )}
        </aside>
      </div>

      <section className="table-section">
        <h3>违规行为</h3>
        <div className="segment-table">
          <table>
            <thead>
              <tr>
                <th>序号</th>
                <th>违规行为</th>
                <th>时间</th>
                <th>置信度</th>
                <th>初筛状态</th>
                <th>精细复核状态</th>
              </tr>
            </thead>
            <tbody>
              {events.length === 0 && (
                <tr>
                  <td colSpan={6} className="empty-cell">未发现达到阈值的违规行为</td>
                </tr>
              )}
              {events.map((event) => {
                const segment = event.segment;
                return (
                <tr key={event.id} onClick={() => selectEvent(event)}>
                  <td>{behaviorName(event)}</td>
                  <td>{event.label}</td>
                  <td>{eventTimeLabel(event)}</td>
                  <td>
                    <div className="score-cell">
                      <span style={{ width: `${Math.min(100, behaviorConfidence(event) * 100)}%` }} />
                      <strong>{percent(behaviorConfidence(event))}</strong>
                    </div>
                  </td>
                  <td><span className="review-state 已完成">已完成</span></td>
                  <td><span className={`review-state ${fineReviewStatus(event)}`}>{fineReviewStatus(event)}</span></td>
                </tr>
              )})}
            </tbody>
          </table>
        </div>
      </section>
    </section>
  );
}

function App() {
  const [jobs, setJobs] = useState<JobStatus[]>([]);
  const [selectedJobId, setSelectedJobId] = useState<string | null>(null);
  const [report, setReport] = useState<Report | null>(null);
  const [fineStarting, setFineStarting] = useState(false);
  const [activeUploadJobId, setActiveUploadJobId] = useState<string | null>(null);
  const hasAutoSelected = useRef(false);
  const selectedJob = useMemo(() => jobs.find((job) => job.job_id === selectedJobId) || null, [jobs, selectedJobId]);

  async function refreshJobs() {
    const next = await getJson<JobStatus[]>('/api/jobs');
    setJobs(next);
    if (!hasAutoSelected.current && !selectedJobId && next.length > 0) {
      hasAutoSelected.current = true;
      setSelectedJobId(next[0].job_id);
    }
  }

  useEffect(() => {
    refreshJobs().catch(() => undefined);
    const timer = window.setInterval(() => {
      refreshJobs().catch(() => undefined);
    }, 2500);
    return () => window.clearInterval(timer);
  }, []);

  useEffect(() => {
    if (!selectedJobId) {
      setReport(null);
      return;
    }
    const job = jobs.find((item) => item.job_id === selectedJobId);
    if (job?.status !== 'completed' && job?.status !== 'review_ready' && job?.status !== 'fine_running') {
      setReport(null);
      return;
    }
    getJson<Report>(`/api/jobs/${selectedJobId}/report`).then(setReport).catch(() => setReport(null));
  }, [selectedJobId, jobs]);

  async function startFineReview() {
    if (!selectedJob || !report) return;
    setFineStarting(true);
    try {
      const response = await fetch(apiUrl(`/api/jobs/${selectedJob.job_id}/fine-review`), { method: 'POST' });
      if (!response.ok) throw new Error(await response.text());
      await refreshJobs();
    } finally {
      setFineStarting(false);
    }
  }

  async function deleteJob(job: JobStatus) {
    const ok = window.confirm(`确认删除任务“${job.source_name || job.summary?.source_name || job.job_id}”？该任务的视频、报告和复核结果文件会一并删除。`);
    if (!ok) return;
    const response = await fetch(apiUrl(`/api/jobs/${job.job_id}`), { method: 'DELETE' });
    if (!response.ok) {
      window.alert(await response.text());
      return;
    }
    if (selectedJobId === job.job_id) {
      setSelectedJobId(null);
      setReport(null);
      hasAutoSelected.current = false;
    }
    if (activeUploadJobId === job.job_id) {
      setActiveUploadJobId(null);
    }
    await refreshJobs();
  }

  return (
    <div className="app">
      <header className="topbar">
        <div>
          <h1>执法记录仪违规动作检测系统</h1>
        </div>
        <StatusPill status={selectedJob?.status || 'queued'} />
      </header>
      <div className="workspace">
        <div className="sidebar">
          <UploadPanel
            selectedJob={selectedJob}
            report={report}
            fineStarting={fineStarting}
            activeUploadJobId={activeUploadJobId}
            onStartFineReview={startFineReview}
            onFilePicked={() => setActiveUploadJobId(null)}
            onCreated={(jobId) => {
              setActiveUploadJobId(jobId);
              setSelectedJobId(jobId);
              refreshJobs().catch(() => undefined);
            }}
          />
          <JobList
            jobs={jobs}
            selectedJobId={selectedJobId}
            onSelect={setSelectedJobId}
            onDelete={deleteJob}
            onRefresh={() => refreshJobs().catch(() => undefined)}
          />
        </div>
        <ReportView job={selectedJob} report={report} />
      </div>
    </div>
  );
}

createRoot(document.getElementById('root')!).render(<App />);
