import type {
  Assessment,
  AssessmentBundlePreview,
  Grade,
  LessonPlannerPreview,
  PerformanceAnalytics,
  PipelineRun,
  Rubric,
  Submission,
  SubmissionOCRExtraction,
  SubmissionExtraction,
  SubmissionOCRDebug,
  LogFileDetail,
  LogFileSummary,
  OcrLabBatchResult,
} from "../types";

const API_BASE = import.meta.env.VITE_API_BASE ?? "/api";

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API_BASE}${path}`, {
    ...init,
    headers: init?.body instanceof FormData ? init.headers : { "Content-Type": "application/json", ...init?.headers },
  });
  if (!response.ok) {
    const body = await response.json().catch(() => ({ detail: response.statusText }));
    throw new Error(typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail));
  }
  return response.json();
}

export const api = {
  listAssessments: () => request<Assessment[]>("/assessments"),
  uploadAssessment: (form: FormData) => request<{ assessment: Assessment }>("/assessment/upload", { method: "POST", body: form }),
  extractAssessment: (assessmentId: number) => {
    const form = new FormData();
    form.append("assessment_id", String(assessmentId));
    return request<Assessment>("/assessment/extract", { method: "POST", body: form });
  },
  generateRubrics: (assessmentId: number) => {
    const form = new FormData();
    form.append("assessment_id", String(assessmentId));
    return request<{ assessment_id: number; rubrics: Rubric[] }>("/assessment/generate-rubrics", { method: "POST", body: form });
  },
  previewLessonPlanner: (rawJson: string, language?: string) =>
    request<LessonPlannerPreview>("/lesson-planner/preview", { method: "POST", body: JSON.stringify({ raw_json: rawJson, language }) }),
  importLessonPlanner: (rawJson: string, language?: string) =>
    request<Assessment>("/lesson-planner/import", { method: "POST", body: JSON.stringify({ raw_json: rawJson, language }) }),
  previewAssessmentBundle: (rawJson: string, language?: string) =>
    request<AssessmentBundlePreview>("/assessment-bundle/preview", { method: "POST", body: JSON.stringify({ raw_json: rawJson, language }) }),
  importAssessmentBundle: (rawJson: string, language?: string) =>
    request<Assessment>("/assessment-bundle/import", { method: "POST", body: JSON.stringify({ raw_json: rawJson, language }) }),
  getAssessment: (id: number) => request<Assessment>(`/assessment/${id}`),
  getAssessmentFullReview: (id: number) => request<{ assessment: Assessment; questions: Assessment["questions"]; rubrics: Rubric[] }>(`/assessment/${id}/full-review`),
  updateQuestions: (id: number, questions: unknown[]) =>
    request(`/assessment/${id}/questions`, { method: "PUT", body: JSON.stringify({ questions }) }),
  listRubrics: (assessmentId: number) => request<Rubric[]>(`/assessment/${assessmentId}/rubrics`),
  updateRubric: (id: number, rubric: Partial<Rubric>) => request<Rubric>(`/rubric/${id}`, { method: "PUT", body: JSON.stringify(rubric) }),
  uploadSubmission: (form: FormData) => request<Submission>("/submission/upload", { method: "POST", body: form }),
  extractOcrLab: (form: FormData) => request<OcrLabBatchResult>("/ocr-lab/extract", { method: "POST", body: form }),
  extractSubmissionOcr: async (id: number) => {
    try {
      return await request<SubmissionOCRExtraction>(`/submission/${id}/extract`, { method: "POST" });
    } catch (error) {
      if (error instanceof Error && /not found/i.test(error.message) && /submission/i.test(error.message) === false) {
        throw new Error("OCR endpoint not found. Please restart backend or check route.");
      }
      throw error;
    }
  },
  extractAnswers: (id: number) => request<SubmissionExtraction>(`/submission/${id}/extract-answers`, { method: "POST" }),
  mapAnswers: (id: number) => request<SubmissionExtraction>(`/submission/${id}/map`, { method: "POST" }),
  getSubmissionOCRDebug: (id: number) => request<SubmissionOCRDebug>(`/submission/${id}/ocr-debug`),
  gradeSubmission: (submissionId: number, model?: string) => {
    const form = new FormData();
    form.append("submission_id", String(submissionId));
    if (model) form.append("model", model);
    return request<Grade[]>("/submission/grade", { method: "POST", body: form });
  },
  gradeSubmissionById: (submissionId: number, model?: string) => {
    const form = new FormData();
    if (model) form.append("model", model);
    return request<Grade[]>(`/submission/${submissionId}/grade`, { method: "POST", body: form });
  },
  getSubmission: (id: number) => request<Submission>(`/submission/${id}`),
  listPipelineRuns: () => request<PipelineRun[]>("/pipeline-runs"),
  getPipelineRun: (id: number) => request<PipelineRun>(`/pipeline-runs/${id}`),
  getSubmissionPipeline: (id: number) => request<PipelineRun>(`/submission/${id}/pipeline`),
  overrideGrade: (id: number, payload: Partial<Grade>) => request<Grade>(`/grade/${id}/override`, { method: "PUT", body: JSON.stringify(payload) }),
  reviewSubmission: (submissionId: number, payload: { grade_id: number; teacher_override_marks: number; teacher_comments?: string | null; approved?: boolean }) =>
    request<Grade>(`/submission/${submissionId}/review`, { method: "PUT", body: JSON.stringify(payload) }),
  approveSubmission: (id: number, comments: string) => request(`/submission/${id}/approve`, { method: "POST", body: JSON.stringify({ comments }) }),
  analytics: () => request<Record<string, number | null>>("/analytics"),
  performanceAnalytics: () => request<PerformanceAnalytics>("/analytics/performance"),
  listLogs: () => request<LogFileSummary[]>("/logs"),
  getLogFile: (name: string) => request<LogFileDetail>(`/logs/${encodeURIComponent(name)}`),
  feedback: () => request<Array<{ id: number; submission_id: number; comments: string; approved_final_grade: boolean; created_at: string }>>("/feedback"),
};
