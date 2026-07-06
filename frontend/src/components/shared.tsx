import { useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  XCircle,
} from "lucide-react";

/* ─── Types ─── */
export type LanguageCode = "en" | "hi" | "ta" | "mixed";

export const LANGUAGE_OPTIONS: Array<{ value: LanguageCode; label: string }> = [
  { value: "en", label: "English" },
  { value: "hi", label: "Hindi" },
  { value: "ta", label: "Tamil" },
  { value: "mixed", label: "Mixed" },
];

export type CriteriaRow = {
  id: string;
  criterion: string;
  description: string;
  marks: number;
};

export type Page =
  | "dashboard"
  | "ocr-lab"
  | "assessment-bundle"
  | "student-upload"
  | "ocr-extraction"
  | "answer-mapping"
  | "ai-grading"
  | "teacher-review"
  | "pipeline-monitor"
  | "feedback";

/* ─── Badge ─── */
type BadgeTone = "green" | "amber" | "red" | "gray" | "blue";
export function Badge({ tone, children }: { tone: BadgeTone; children: React.ReactNode }) {
  return <span className={`badge badge-${tone}`}>{children}</span>;
}

/* ─── PageHeader ─── */
export function PageHeader({
  title,
  subtitle,
  actions,
}: {
  title: string;
  subtitle?: string;
  actions?: React.ReactNode;
}) {
  return (
    <div className="page-header">
      <div>
        <h2>{title}</h2>
        {subtitle && <p>{subtitle}</p>}
      </div>
      {actions && <div className="page-header-actions">{actions}</div>}
    </div>
  );
}

/* ─── StatCard (Metric) ─── */
export function StatCard({ label, value, icon }: { label: string; value: string | number; icon?: React.ReactNode }) {
  return (
    <div className="stat-card">
      {icon && <span className="stat-icon">{icon}</span>}
      <strong>{value}</strong>
      <span>{label}</span>
    </div>
  );
}

/* ─── EmptyState ─── */
export function EmptyState({ title, detail }: { title: string; detail: string }) {
  return (
    <div className="empty-state">
      <strong>{title}</strong>
      <span>{detail}</span>
    </div>
  );
}

/* ─── ProgressBar ─── */
export function ProgressBar({ value, max }: { value: number; max: number }) {
  const pct = Math.min(100, Math.round((value / Math.max(max, 1)) * 100));
  return (
    <div className="progress-bar">
      <span className="progress-bar-fill" style={{ width: `${pct}%` }} />
    </div>
  );
}

/* ─── Status Count ─── */
export function StatusCount({ label, value, tone }: { label: string; value: number; tone: BadgeTone }) {
  return (
    <div className="status-count">
      <Badge tone={tone}>{value}</Badge>
      <span>{label}</span>
    </div>
  );
}

/* ─── CriterionScores ─── */
export function CriterionScores({
  grade,
  rubric,
}: {
  grade?: { criterion_scores?: Array<Record<string, unknown>> };
  rubric?: { marking_criteria?: Array<Record<string, unknown>> };
}) {
  const scoreRows = grade?.criterion_scores ?? [];
  const rubricRows = criteriaToRows(rubric?.marking_criteria ?? []);
  const rows = scoreRows.length ? scoreRows : rubricRows;
  if (rows.length === 0) return <p className="muted">No criterion details available.</p>;
  return (
    <div className="criterion-list">
      {rows.map((row: Record<string, unknown>, index: number) => {
        const criterion = stringFrom(row, ["criterion", "name", "title"]) || `Criterion ${index + 1}`;
        const reason = stringFrom(row, ["reason", "description", "rule"]) || "";
        const awarded = numberFrom(row, ["awarded", "marks_awarded"]);
        const max = numberFrom(row, ["max", "marks", "score"]);
        const tone: BadgeTone = awarded === undefined || max === undefined ? "green" : awarded >= max ? "green" : awarded > 0 ? "amber" : "red";
        return (
          <div className="criterion-score" key={`${criterion}-${index}`}>
            {tone === "green" ? <CheckCircle2 size={17} /> : tone === "amber" ? <AlertTriangle size={17} /> : <XCircle size={17} />}
            <div>
              <strong>{criterion}</strong>
              {reason && <small>{reason}</small>}
            </div>
            {max !== undefined && <Badge tone={tone}>{formatNumber(awarded ?? max)} / {formatNumber(max)}</Badge>}
          </div>
        );
      })}
    </div>
  );
}

/* ─── TextCard ─── */
export function TextCard({ title, text }: { title: string; text: string }) {
  return (
    <div className="text-card">
      <strong>{title}</strong>
      <p>{text}</p>
    </div>
  );
}

/* ─── TextList ─── */
export function TextList({ title, items }: { title: string; items: string[] }) {
  return (
    <div>
      <strong>{title}</strong>
      {items.length ? <ul>{items.map((item) => <li key={item}>{item}</li>)}</ul> : <p className="muted">None recorded.</p>}
    </div>
  );
}

/* ─── Utility functions ─── */
export function formatDuration(value?: number | null) {
  if (value === null || value === undefined) return "n/a";
  if (value < 1000) return `${value} ms`;
  return `${(value / 1000).toFixed(2)} sec`;
}

export function formatPercent(value?: number | null) {
  if (value === null || value === undefined || Number.isNaN(value)) return "n/a";
  return `${Math.round(value * 100)}%`;
}

export function formatNumber(value?: number | null) {
  if (value === null || value === undefined || Number.isNaN(value)) return "0";
  return Number.isInteger(value) ? String(value) : value.toFixed(1);
}

export function formatMarks(value: number) {
  return `${formatNumber(value)} ${value === 1 ? "Mark" : "Marks"}`;
}

export function languageLabel(value?: string | null) {
  return LANGUAGE_OPTIONS.find((option) => option.value === value)?.label ?? (value || "n/a");
}

export function safeNumber(value: unknown) {
  const n = Number(value);
  return Number.isFinite(n) ? n : 0;
}

export function truncate(value: string, length: number) {
  if (value.length <= length) return value;
  return `${value.slice(0, length - 3)}...`;
}

export function difficultyLabel(marks: number) {
  if (marks <= 1) return "Easy";
  if (marks <= 3) return "Moderate";
  return "Challenging";
}

export function makeId() {
  return Math.random().toString(36).slice(2);
}

export function cloneRubric<T>(rubric: T): T {
  return JSON.parse(JSON.stringify(rubric)) as T;
}

export function criteriaToRows(criteria: Array<Record<string, unknown>>): CriteriaRow[] {
  return criteria.map((item, index) => ({
    id: `${index}-${stringFrom(item, ["criterion", "name", "title"]) || makeId()}`,
    criterion: stringFrom(item, ["criterion", "name", "title"]) || `Criterion ${index + 1}`,
    description: stringFrom(item, ["description", "reason", "rule", "what_to_look_for"]) || "",
    marks: numberFrom(item, ["marks", "max", "score"]) ?? 0,
  }));
}

export function rowsToCriteria(rows: CriteriaRow[]): Array<Record<string, unknown>> {
  return rows.map((row) => ({
    criterion: row.criterion,
    description: row.description,
    marks: safeNumber(row.marks),
  }));
}

export function stringFrom(row: Record<string, unknown>, keys: string[]) {
  for (const key of keys) {
    const value = row[key];
    if (value !== undefined && value !== null && String(value).trim()) return String(value);
  }
  return "";
}

export function numberFrom(row: Record<string, unknown>, keys: string[]) {
  for (const key of keys) {
    const value = row[key];
    const n = Number(value);
    if (Number.isFinite(n)) return n;
  }
  return undefined;
}

export function rubricStatus(
  question: { marks: number },
  rubric?: { marking_criteria?: Array<Record<string, unknown>>; model_answer: string; learning_objective: string },
) {
  if (!rubric) return "Not Generated";
  const rows = criteriaToRows(rubric.marking_criteria ?? []);
  const allocated = rows.reduce((sum, row) => sum + safeNumber(row.marks), 0);
  const complete = Boolean(rubric.model_answer.trim() || rubric.learning_objective.trim()) && rows.length > 0 && Math.abs(allocated - question.marks) < 0.001;
  return complete ? "Reviewed" : "Needs Review";
}

export function useRequest() {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  async function run<T>(fn: () => Promise<T>) {
    setBusy(true);
    setError("");
    try {
      return await fn();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Request failed");
      return undefined;
    } finally {
      setBusy(false);
    }
  }
  return { busy, error, run, setError };
}
