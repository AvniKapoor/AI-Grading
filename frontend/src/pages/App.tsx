import { useEffect, useState } from "react";
import {
  BarChart3,
  BookOpen,
  Check,
  CheckCircle2,
  ChevronLeft,
  ChevronRight,
  FileJson,
  FileText,
  GraduationCap,
  Layers,
  ListChecks,
  Menu,
  Save,
  Upload,
  X,
} from "lucide-react";
import { api } from "../services/api";
import type { Answer, Assessment, AssessmentBundlePreview, AssessmentBundleQuestionPreview, Grade, LessonPlannerPreview, LessonPlannerQuestionPreview, OcrLabBatchResult, OcrLabPageResult, OcrLabRun, PerformanceAnalytics, PipelineRun, Rubric, Submission, SubmissionExtraction, SubmissionOCRExtraction } from "../types";
import { Badge, EmptyState, PageHeader, StatCard, formatDuration, formatPercent, formatNumber, languageLabel, truncate, useRequest, CriterionScores, TextCard, TextList } from "../components/shared";
import type { Page, LanguageCode } from "../components/shared";
import { RubricReview } from "./RubricReview";

export function App() {
  const request = useRequest();
  const [page, setPage] = useState<Page>("dashboard");
  const [assessments, setAssessments] = useState<Assessment[]>([]);
  const [assessment, setAssessment] = useState<Assessment | null>(null);
  const [rubrics, setRubrics] = useState<Rubric[]>([]);
  const [submission, setSubmission] = useState<Submission | null>(null);
  const [feedback, setFeedback] = useState<Array<{ id: number; submission_id: number; comments: string }>>([]);
  const [mobileOpen, setMobileOpen] = useState(false);
  const [ocrSummary, setOcrSummary] = useState<SubmissionOCRExtraction | null>(null);
  const [mappingResult, setMappingResult] = useState<SubmissionExtraction | null>(null);
  const [selectedModel, setSelectedModel] = useState("qwen2.5:3b");
  const [ocrLabResult, setOcrLabResult] = useState<OcrLabBatchResult | null>(null);

  async function refreshAssessments() {
    const rows = await request.run(api.listAssessments);
    if (rows) setAssessments(rows);
  }

  async function loadAssessment(id: number) {
    const item = await request.run(() => api.getAssessment(id));
    if (item) {
      setAssessment(item);
      return item;
    }
    return undefined;
  }

  async function loadRubrics(assessmentId: number) {
    const loadedRubrics = await request.run(() => api.listRubrics(assessmentId));
    if (loadedRubrics) setRubrics(loadedRubrics);
  }

  async function loadSubmission(id: number) {
    const row = await request.run(() => api.getSubmission(id));
    if (row) {
      setSubmission(row);
      if (row.assessment_id) {
        await loadAssessment(row.assessment_id);
      }
      return row;
    }
    return undefined;
  }

  function resetSubmissionFlow() {
    setSubmission(null);
    setOcrSummary(null);
    setMappingResult(null);
    setRubrics([]);
    request.setError("");
  }

  async function hydrateCurrentSubmission(rawId: number | undefined) {
    if (!rawId) {
      request.setError("Upload failed. Submission id was not returned.");
      return undefined;
    }
    try {
      const row = await api.getSubmission(rawId);
      setSubmission(row);
      if (row.assessment_id) {
        const item = await loadAssessment(row.assessment_id);
        if (!item) {
          setAssessment(null);
        }
      }
      return row;
    } catch (error) {
      const message = error instanceof Error ? error.message : "Submission was not found. Please upload again.";
      if (/submission not found/i.test(message)) {
        resetSubmissionFlow();
        openPage("student-upload");
        request.setError("Submission was not found. Please upload again.");
        return undefined;
      }
      request.setError(message);
      return undefined;
    }
  }

  function openPage(nextPage: Page) {
    request.setError("");
    setPage(nextPage);
  }

  useEffect(() => { void refreshAssessments(); }, []);
  useEffect(() => { setMobileOpen(false); }, [page]);

  useEffect(() => {
    function handleKey(e: KeyboardEvent) { if (e.key === "Escape") setMobileOpen(false); }
    window.addEventListener("keydown", handleKey);
    return () => window.removeEventListener("keydown", handleKey);
  }, []);

  const navItems: Array<{ page: Page; label: string; icon: React.ReactNode; disabled?: boolean; onClick?: () => void | Promise<void> }> = [
    { page: "dashboard", label: "Dashboard", icon: <BarChart3 size={17} /> },
    { page: "ocr-lab", label: "OCR Lab", icon: <FileText size={17} /> },
    { page: "assessment-bundle", label: "Assessment Bundle Import", icon: <FileJson size={17} /> },
    { page: "student-upload", label: "Student Upload", icon: <Upload size={17} />, disabled: !assessment },
    { page: "ocr-extraction", label: "OCR Extraction", icon: <FileText size={17} />, disabled: !submission },
    { page: "answer-mapping", label: "Answer Mapping", icon: <ListChecks size={17} />, disabled: !submission || ((submission.ocr_results?.length ?? 0) === 0 && (ocrSummary?.pages.length ?? 0) === 0) },
    { page: "ai-grading", label: "AI Grading", icon: <GraduationCap size={17} />, disabled: !submission || (submission.answers?.length ?? 0) === 0 },
    { page: "teacher-review", label: "Teacher Review", icon: <CheckCircle2 size={17} />, disabled: !submission || (submission.grades?.length ?? 0) === 0 },
    { page: "feedback", label: "Final Approval", icon: <Check size={17} />, onClick: async () => { const rows = await request.run(api.feedback); if (rows) setFeedback(rows); } },
  ];

  function sidebarContent() {
    return (
      <nav className="sidebar-nav">
        {navItems.map((item) => (
          <button key={item.page} className={page === item.page ? "nav-active" : ""} disabled={item.disabled}
            onClick={async () => { request.setError(""); await item.onClick?.(); openPage(item.page); }}>
            {item.icon} {item.label}
          </button>
        ))}
      </nav>
    );
  }

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="sidebar-brand">
          <div className="sidebar-brand-icon"><Layers size={22} /></div>
          <h1>AI Grading</h1>
        </div>
        {sidebarContent()}
        <div className="sidebar-footer">
          <span className="avatar">T</span>
          <div className="sidebar-footer-info">
            <strong>Teacher</strong>
            <small>teacher@example.com</small>
          </div>
        </div>
      </aside>

      <button className="mobile-menu-btn" onClick={() => setMobileOpen(true)}>
        <Menu size={18} /> Menu
      </button>

      {mobileOpen && (
        <>
          <div className="mobile-sidebar-overlay" onClick={() => setMobileOpen(false)} />
          <div className="mobile-sidebar">
            <div className="sidebar-brand" style={{ marginBottom: 16 }}>
              <div className="sidebar-brand-icon"><Layers size={22} /></div>
              <h1>AI Grading</h1>
              <button className="btn-icon-sm" onClick={() => setMobileOpen(false)} style={{ marginLeft: "auto" }}><X size={18} /></button>
            </div>
            {sidebarContent()}
          </div>
        </>
      )}

      <section className="workspace">
        {request.error && <div className="alert alert-error">{request.error}</div>}
        {request.busy && <div className="alert alert-info">Working...</div>}

        {page === "dashboard" && <Dashboard assessments={assessments} openAssessment={async (id) => { await loadAssessment(id); openPage("student-upload"); }} />}
        {page === "ocr-lab" && <OCRLabPage request={request} result={ocrLabResult} onCompleted={setOcrLabResult} />}
        {page === "assessment-bundle" && <AssessmentBundleImportPage request={request} onImported={async (created) => { await refreshAssessments(); await loadAssessment(created.id); resetSubmissionFlow(); openPage("student-upload"); }} />}
        {page === "student-upload" && <StudentUploadWizard assessments={assessments} currentAssessment={assessment} request={request} onUploadStart={() => { resetSubmissionFlow(); }} onUploaded={async (created) => { const submissionId = Number((created as Submission & { submission_id?: number }).id ?? (created as Submission & { submission_id?: number }).submission_id ?? 0); if (!submissionId) { request.setError("Upload failed. Submission id was not returned."); return; } const fresh = await hydrateCurrentSubmission(submissionId); if (fresh) openPage("ocr-extraction"); }} />}
        {page === "ocr-extraction" && <OCRExtractionWizard submission={submission} ocrSummary={ocrSummary} request={request} onExtracted={async (result) => { setOcrSummary(result); await hydrateCurrentSubmission(result.submission_id); setOcrSummary(null); }} />}
        {page === "answer-mapping" && <AnswerMappingWizard submission={submission} assessment={assessment} mappingResult={mappingResult} ocrSummary={ocrSummary} request={request} onMapped={async (result) => { setMappingResult(result); await hydrateCurrentSubmission(result.submission_id); }} />}
        {page === "ai-grading" && <AIGradingWizard submission={submission} assessment={assessment} selectedModel={selectedModel} setSelectedModel={setSelectedModel} request={request} onGraded={async () => { if (submission?.id) { await loadRubrics(submission.assessment_id); await hydrateCurrentSubmission(submission.id); } }} />}
        {page === "teacher-review" && <TeacherReviewWizard submission={submission} assessment={assessment} rubrics={rubrics} request={request} onReviewSaved={async () => { if (submission) await loadSubmission(submission.id); }} onNeedRubrics={async () => { if (assessment) await loadRubrics(assessment.id); }} />}
        {page === "feedback" && <FinalApprovalPage submission={submission} assessment={assessment} request={request} feedback={feedback} onApproved={async () => { if (submission) await loadSubmission(submission.id); const rows = await request.run(api.feedback); if (rows) setFeedback(rows); }} />}

        <footer className="workspace-footer">{page === "ocr-lab" ? `OCR Lab${ocrLabResult ? ` | ${ocrLabResult.success_count}/${ocrLabResult.run_count} completed` : ""}` : assessment ? `${assessment.assessment_title ?? assessment.original_filename} | ${assessment.status}` : "No assessment selected"}</footer>
      </section>
    </div>
  );
}

/* ================================
   DASHBOARD
   ================================ */
function Dashboard({ assessments, openAssessment }: { assessments: Assessment[]; openAssessment: (id: number) => void }) {
  return (
    <div>
      <PageHeader title="Dashboard" subtitle="Open an assessment to review questions, rubrics, submissions, and pipeline results." />
      <div className="grid">
        {assessments.map((item) => (
          <button className="card dashboard-card" key={item.id} onClick={() => openAssessment(item.id)}>
            <strong>{item.assessment_title ?? item.original_filename}</strong>
            <span>{item.subject ?? item.unit_title ?? "Subject pending"} | {item.grade ?? item.class_name ?? "Grade pending"} | {item.status}</span>
          </button>
        ))}
        {assessments.length === 0 && <EmptyState title="No assessments yet" detail="Upload an assessment or import a lesson planner JSON to get started." />}
      </div>
    </div>
  );
}

function OCRLabPage({
  request,
  result,
  onCompleted,
}: {
  request: ReturnType<typeof useRequest>;
  result: OcrLabBatchResult | null;
  onCompleted: (result: OcrLabBatchResult | null) => void;
}) {
  const [language, setLanguage] = useState<LanguageCode>("en");
  const [files, setFiles] = useState<File[]>([]);
  const [selectedRunId, setSelectedRunId] = useState("");
  const [sortBy, setSortBy] = useState<"confidence" | "duration" | "filename">("confidence");
  const [filterLanguage, setFilterLanguage] = useState<"all" | LanguageCode>("all");
  const [filterStatus, setFilterStatus] = useState<"all" | "completed" | "failed">("all");
  const [filenameQuery, setFilenameQuery] = useState("");

  async function runOcr() {
    if (files.length === 0) {
      request.setError("Choose at least one answer-sheet file.");
      return;
    }
    const form = new FormData();
    form.append("language", language);
    for (const file of files) form.append("files", file);
    const payload = await request.run(() => api.extractOcrLab(form));
    if (payload) {
      onCompleted(payload);
      setSelectedRunId(payload.runs[0]?.run_id ?? "");
    }
  }

  function clearSession() {
    setFiles([]);
    setSelectedRunId("");
    onCompleted(null);
    request.setError("");
  }

  const runs = result?.runs ?? [];
  const filteredRuns = [...runs]
    .filter((run) => filterLanguage === "all" || run.language === filterLanguage || run.detected_language === filterLanguage)
    .filter((run) => filterStatus === "all" || run.status === filterStatus)
    .filter((run) => run.filename.toLowerCase().includes(filenameQuery.trim().toLowerCase()))
    .sort((a, b) => {
      if (sortBy === "filename") return a.filename.localeCompare(b.filename);
      if (sortBy === "duration") return b.duration_ms - a.duration_ms;
      return (b.ocr_confidence ?? -1) - (a.ocr_confidence ?? -1);
    });
  const selectedRun = filteredRuns.find((run) => run.run_id === selectedRunId) ?? filteredRuns[0] ?? null;

  useEffect(() => {
    if (!selectedRunId && runs[0]?.run_id) setSelectedRunId(runs[0].run_id);
  }, [runs, selectedRunId]);

  return (
    <div>
      <PageHeader
        title="OCR Lab"
        subtitle="Upload multiple answer sheets, run standalone OCR, and compare extraction quality across languages."
        actions={<div className="btn-group">
          <button className="btn btn-outline" onClick={clearSession}>Clear</button>
          <button className="btn" onClick={runOcr} disabled={files.length === 0}><FileText size={16} /> Run OCR</button>
        </div>}
      />

      <section className="panel ocr-lab-panel">
        <div className="upload-box">
          <Upload size={34} />
          <strong>Upload answer sheets</strong>
          <span>PDF, DOCX, PNG, JPG, WEBP, TIFF. Multiple files supported.</span>
          <input type="file" multiple accept=".pdf,.docx,image/png,image/jpeg,image/webp,image/tiff,.tif" onChange={(e) => setFiles(Array.from(e.target.files ?? []))} />
        </div>
        <div className="ocr-lab-config">
          <label className="label">OCR Language</label>
          <select value={language} onChange={(e) => setLanguage(e.target.value as LanguageCode)}>
            {[{ value: "en", label: "English" }, { value: "hi", label: "Hindi" }, { value: "ta", label: "Tamil" }, { value: "mixed", label: "Mixed" }].map((option) => (
              <option key={option.value} value={option.value}>{option.label}</option>
            ))}
          </select>
          <label className="label">Queued Files</label>
          <div className="ocr-lab-file-list">
            {files.length ? files.map((file) => <div key={`${file.name}-${file.size}`}>{file.name}</div>) : <span className="muted">No files selected.</span>}
          </div>
        </div>
      </section>

      <div className="metrics-grid">
        <StatCard label="Runs" value={result?.run_count ?? 0} />
        <StatCard label="Completed" value={result?.success_count ?? 0} />
        <StatCard label="Failed" value={result?.failure_count ?? 0} />
        <StatCard label="Batch Language" value={languageLabel(result?.language ?? language)} />
      </div>

      <section className="split-layout">
        <div className="panel">
          <div className="panel-title-row">
            <h3>Run Summary</h3>
            <div className="ocr-lab-filters">
              <input className="input" placeholder="Filter filename" value={filenameQuery} onChange={(e) => setFilenameQuery(e.target.value)} />
              <select value={filterLanguage} onChange={(e) => setFilterLanguage(e.target.value as "all" | LanguageCode)}>
                <option value="all">All languages</option>
                <option value="en">English</option>
                <option value="hi">Hindi</option>
                <option value="ta">Tamil</option>
                <option value="mixed">Mixed</option>
              </select>
              <select value={filterStatus} onChange={(e) => setFilterStatus(e.target.value as "all" | "completed" | "failed")}>
                <option value="all">All status</option>
                <option value="completed">Completed</option>
                <option value="failed">Failed</option>
              </select>
              <select value={sortBy} onChange={(e) => setSortBy(e.target.value as "confidence" | "duration" | "filename")}>
                <option value="confidence">Sort by confidence</option>
                <option value="duration">Sort by duration</option>
                <option value="filename">Sort by filename</option>
              </select>
            </div>
          </div>
          <div className="table-wrap">
            <table>
              <thead><tr><th>File</th><th>Status</th><th>Pages</th><th>Confidence</th><th>Language</th><th>Duration</th></tr></thead>
              <tbody>
                {filteredRuns.map((run) => (
                  <tr key={run.run_id} className={selectedRun?.run_id === run.run_id ? "selected-row" : ""} onClick={() => setSelectedRunId(run.run_id)}>
                    <td>{truncate(run.filename, 48)}</td>
                    <td><Badge tone={run.status === "completed" ? "green" : "red"}>{run.status}</Badge></td>
                    <td>{run.page_count}</td>
                    <td>{formatPercent(run.ocr_confidence)}</td>
                    <td>{languageLabel(run.detected_language ?? run.language)}</td>
                    <td>{formatDuration(run.duration_ms)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          {filteredRuns.length === 0 && <EmptyState title="No OCR runs yet" detail="Upload one or more answer sheets and run OCR." />}
        </div>

        <div className="panel detail-panel">
          {!selectedRun ? <EmptyState title="No run selected" detail="Choose a completed OCR run to inspect page details." /> : (
            <>
              <div className="panel-title-row">
                <h3>{selectedRun.filename}</h3>
                <Badge tone={selectedRun.status === "completed" ? "green" : "red"}>{selectedRun.status}</Badge>
              </div>
              <p className="muted">
                {languageLabel(selectedRun.detected_language ?? selectedRun.language)} | {selectedRun.page_count} pages | {formatPercent(selectedRun.ocr_confidence)} | {formatDuration(selectedRun.duration_ms)}
              </p>
              {selectedRun.error ? <div className="alert alert-error">{selectedRun.error}</div> : null}
              {selectedRun.pages.map((page) => <OCRLabPageDetail key={`${selectedRun.run_id}-${page.page}`} page={page} />)}
            </>
          )}
        </div>
      </section>
    </div>
  );
}

/* ================================
   ASSESSMENT BUNDLE IMPORT
   ================================ */
function AssessmentBundleImportPage({ request, onImported }: { request: ReturnType<typeof useRequest>; onImported: (a: Assessment) => void }) {
  const [rawJson, setRawJson] = useState("");
  const [preview, setPreview] = useState<AssessmentBundlePreview | null>(null);
  const [localError, setLocalError] = useState("");
  const [selectedQuestionId, setSelectedQuestionId] = useState("");
  const [language, setLanguage] = useState<LanguageCode>("en");

  const selectedQuestion = preview?.questions.find((q) => q.question_id === selectedQuestionId) ?? preview?.questions[0];
  const criteria = selectedQuestion?.rubric?.marking_criteria ?? [];

  async function loadFile(file: File | null) {
    setLocalError(""); setPreview(null);
    if (!file) return;
    try { setRawJson(await file.text()); } catch { setLocalError("Unable to read JSON file."); }
  }
  async function validate() {
    setLocalError(""); setPreview(null);
    if (!rawJson.trim()) { setLocalError("JSON is required."); return; }
    const result = await request.run(() => api.previewAssessmentBundle(rawJson, language));
    if (result) {
      setPreview(result);
      setSelectedQuestionId(result.questions[0]?.question_id ?? "");
    }
  }
  async function doImport() {
    if (!preview || preview.errors.length || !rawJson.trim()) return;
    const created = await request.run(() => api.importAssessmentBundle(rawJson, language));
    if (created) onImported(created);
  }

  return (
    <div>
      <PageHeader title="Assessment Bundle Import" subtitle="Upload one structured JSON bundle, preview validation, then import questions, answer keys, and rubrics."
        actions={<div className="btn-group">
          <button className="btn btn-outline" onClick={() => { setRawJson(""); setPreview(null); setLocalError(""); }}>Clear</button>
          <button className="btn" onClick={validate}><FileJson size={16} /> Validate / Preview</button>
          <button className="btn" disabled={!preview || preview.errors.length > 0} onClick={doImport}><Check size={16} /> Import Assessment</button>
        </div>}
      />
      {localError && <div className="alert alert-error">{localError}</div>}
      {preview?.errors?.length ? <div className="alert alert-error"><strong>Validation errors</strong><ul>{preview.errors.map((e) => <li key={e}>{e}</li>)}</ul></div> : null}
      {preview && !preview.errors.length && <div className="alert alert-success"><CheckCircle2 size={17} /> Bundle is valid and ready to import.</div>}

      <section className="panel import-panel">
        <div className="upload-box">
          <Upload size={34} /><strong>Upload bundle JSON</strong><span>Accepted format: .json</span>
          <input type="file" accept=".json,application/json" onChange={(e) => loadFile(e.target.files?.[0] ?? null)} />
        </div>
        <div>
          <label className="label">Assessment language</label>
          <select value={language} onChange={(e) => setLanguage(e.target.value as LanguageCode)}>
            {[{ value: "en", label: "English" }, { value: "hi", label: "Hindi" }, { value: "ta", label: "Tamil" }, { value: "mixed", label: "Mixed" }].map((o) => <option key={o.value} value={o.value}>{o.label}</option>)}
          </select>
          <label className="label">Paste JSON</label>
          <textarea className="large" placeholder='Paste assessment bundle JSON here...' value={rawJson} onChange={(e) => { setRawJson(e.target.value); setPreview(null); }} />
          <small className="muted">{rawJson.length.toLocaleString()} characters</small>
        </div>
        <aside className="guide-panel">
          <strong>Bundle contents</strong>
          <ul><li>Assessment and session metadata</li><li>MCQ, VSA, SA, and LA questions</li><li>Answer key and model answers</li><li>Rubric criteria, concepts, keywords, guidance</li></ul>
        </aside>
      </section>

      {preview && (
        <>
          <div className="metrics-grid">
            <StatCard label="Assessment" value={stringMeta(preview.metadata.assessment_title) || "Assessment"} icon={<FileText size={18} />} />
            <StatCard label="Questions" value={preview.summary.total_questions} icon={<ListChecks size={18} />} />
            <StatCard label="Total Marks" value={preview.summary.total_marks} icon={<CheckCircle2 size={18} />} />
            <StatCard label="MCQ / VSA / SA / LA" value={`${preview.summary.mcqs}/${preview.summary.very_short_answers}/${preview.summary.short_answers}/${preview.summary.long_answers}`} icon={<BookOpen size={18} />} />
          </div>
          <section className="split-layout">
            <div className="panel">
              <h3>Question Table</h3>
              <div className="table-wrap">
                <table>
                  <thead><tr><th>Order</th><th>ID</th><th>Type</th><th>Marks</th><th>Difficulty</th><th>Question</th></tr></thead>
                  <tbody>
                    {preview.questions.map((q) => (
                      <tr key={q.question_id} className={selectedQuestion?.question_id === q.question_id ? "selected-row" : ""} onClick={() => setSelectedQuestionId(q.question_id)}>
                        <td>{q.order_index}</td><td>{q.question_id}</td><td><Badge tone="green">{q.question_type}</Badge></td><td>{q.marks}</td><td>{q.difficulty || "n/a"}</td><td>{truncate(q.text, 90)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
            <section className="panel detail-panel">
              {!selectedQuestion ? <EmptyState title="No question selected" detail="Validate JSON to preview questions." /> : (
                <>
                  <div className="panel-title-row"><h3>{selectedQuestion.question_id}</h3><Badge tone="green">{selectedQuestion.marks} marks</Badge></div>
                  <p>{selectedQuestion.text}</p>
                  {selectedQuestion.case_study && <TextCard title="Case Study" text={selectedQuestion.case_study} />}
                  {Object.keys(selectedQuestion.options).length > 0 && (
                    <div className="option-list">
                      {Object.entries(selectedQuestion.options).map(([k, v]) => (
                        <div key={k} className={selectedQuestion.correct_option === k ? "option correct-option" : "option"}><span>{k}</span><p>{v}</p>{selectedQuestion.correct_option === k && <Check size={16} />}</div>
                      ))}
                    </div>
                  )}
                  <TextCard title="Model Answer" text={selectedQuestion.model_answer || selectedQuestion.correct_option || "Not provided"} />
                  <div className="card">
                    <div className="card-header"><h3>Rubric Preview</h3><Badge tone="green">{criteria.length}</Badge></div>
                    <div className="card-body"><CriterionScores rubric={{ marking_criteria: criteria }} /></div>
                  </div>
                  <TextList title="Expected Concepts" items={selectedQuestion.rubric.expected_concepts ?? []} />
                  <TextList title="Keywords" items={selectedQuestion.rubric.keywords ?? []} />
                </>
              )}
            </section>
          </section>
        </>
      )}
    </div>
  );
}

function stringMeta(value: unknown) {
  return typeof value === "string" ? value : "";
}

function StudentUploadWizard({
  assessments,
  currentAssessment,
  request,
  onUploadStart,
  onUploaded,
}: {
  assessments: Assessment[];
  currentAssessment: Assessment | null;
  request: ReturnType<typeof useRequest>;
  onUploadStart: () => void;
  onUploaded: (s: Submission) => void;
}) {
  const [assessmentId, setAssessmentId] = useState(currentAssessment?.id ?? 0);
  const [studentName, setStudentName] = useState("");
  const [studentIdentifier, setStudentIdentifier] = useState("");
  const [file, setFile] = useState<File | null>(null);
  const [language, setLanguage] = useState<LanguageCode>((currentAssessment?.language as LanguageCode) ?? "en");

  useEffect(() => {
    if (currentAssessment?.id) setAssessmentId(currentAssessment.id);
    if (currentAssessment?.language) setLanguage(currentAssessment.language);
  }, [currentAssessment]);

  async function upload() {
    if (!assessmentId || !studentName || !file) return;
    onUploadStart();
    const form = new FormData();
    form.append("assessment_id", String(assessmentId));
    form.append("student_name", studentName);
    form.append("student_identifier", studentIdentifier);
    form.append("file", file);
    form.append("language", language);
    const created = await request.run(() => api.uploadSubmission(form));
    if (created) onUploaded(created);
  }

  return (
    <div>
      <PageHeader title="Student Upload" subtitle="Create a submission first. OCR, mapping, and grading stay manual and happen later." />
      <section className="panel">
        <div className="form-grid">
          <select value={assessmentId} onChange={(e) => setAssessmentId(Number(e.target.value))}>
            <option value={0}>Select assessment</option>
            {assessments.map((item) => <option key={item.id} value={item.id}>{item.assessment_title ?? item.original_filename}</option>)}
          </select>
          <input placeholder="Student name" value={studentName} onChange={(e) => setStudentName(e.target.value)} />
          <input placeholder="Student ID (optional)" value={studentIdentifier} onChange={(e) => setStudentIdentifier(e.target.value)} />
          <label><span className="label">Submission language</span>
            <select value={language} onChange={(e) => setLanguage(e.target.value as LanguageCode)}>
              {[{ value: "en", label: "English" }, { value: "hi", label: "Hindi" }, { value: "ta", label: "Tamil" }, { value: "mixed", label: "Mixed" }].map((o) => <option key={o.value} value={o.value}>{o.label}</option>)}
            </select>
          </label>
          <input type="file" accept=".pdf,image/*" onChange={(e) => setFile(e.target.files?.[0] ?? null)} />
        </div>
        <button className="btn" onClick={upload}><Upload size={16} /> Create Submission</button>
      </section>
    </div>
  );
}

function OCRExtractionWizard({
  submission,
  ocrSummary,
  request,
  onExtracted,
}: {
  submission: Submission | null;
  ocrSummary: SubmissionOCRExtraction | null;
  request: ReturnType<typeof useRequest>;
  onExtracted: (result: SubmissionOCRExtraction) => void;
}) {
  async function extract() {
    if (!submission?.id) return;
    const result = await request.run(() => api.extractSubmissionOcr(submission.id));
    if (result) onExtracted(result);
  }

  const livePages = ocrSummary && ocrSummary.submission_id === submission?.id ? ocrSummary.pages : [];
  const persistedPages = submission?.ocr_results ?? [];
  const pageCount = livePages.length || persistedPages.length;

  return (
    <div>
      <PageHeader title="OCR Extraction" subtitle="Run PaddleOCR only after the submission has been created." actions={<button className="btn" disabled={!submission?.id} onClick={extract}><FileText size={16} /> Extract OCR</button>} />
      {!submission ? <EmptyState title="No submission selected" detail="Create a student submission first." /> : (
        <>
          <div className="metrics-grid">
            <StatCard label="Submission" value={submission.id} />
            <StatCard label="Status" value={ocrSummary?.status ?? submission.status} />
            <StatCard label="Pages" value={pageCount} />
            <StatCard label="OCR Confidence" value={formatPercent(ocrSummary?.ocr_confidence ?? average(persistedPages.map((page) => page.confidence)))} />
          </div>
          <OCRReviewPage submission={submission} ocrSummary={ocrSummary} />
        </>
      )}
    </div>
  );
}

function AnswerMappingWizard({
  submission,
  assessment,
  mappingResult,
  ocrSummary,
  request,
  onMapped,
}: {
  submission: Submission | null;
  assessment: Assessment | null;
  mappingResult: SubmissionExtraction | null;
  ocrSummary: SubmissionOCRExtraction | null;
  request: ReturnType<typeof useRequest>;
  onMapped: (result: SubmissionExtraction) => void;
}) {
  async function mapAnswers() {
    if (!submission?.id) return;
    const result = await request.run(() => api.mapAnswers(submission.id));
    if (result) onMapped(result);
  }

  const hasOcr = (submission?.ocr_results?.length ?? 0) > 0 || (ocrSummary?.pages.length ?? 0) > 0;
  const mappingAnswers = mappingResult && mappingResult.submission_id === submission?.id ? mappingResult.answers : [];

  return (
    <div>
      <PageHeader title="Answer Mapping" subtitle="Map OCR text to imported question IDs only after OCR succeeds." actions={<button className="btn" disabled={!submission?.id || !hasOcr} onClick={mapAnswers}><ListChecks size={16} /> Map Answers</button>} />
      <MappingPage answers={submission?.answers ?? []} assessment={assessment} mappingPreview={mappingAnswers} />
    </div>
  );
}

function AIGradingWizard({
  submission,
  assessment,
  selectedModel,
  setSelectedModel,
  request,
  onGraded,
}: {
  submission: Submission | null;
  assessment: Assessment | null;
  selectedModel: string;
  setSelectedModel: (value: string) => void;
  request: ReturnType<typeof useRequest>;
  onGraded: () => void;
}) {
  async function grade() {
    if (!submission?.id || (submission.answers?.length ?? 0) === 0) return;
    const result = await request.run(() => api.gradeSubmissionById(submission.id, selectedModel));
    if (result) onGraded();
  }

  const grades = submission?.grades ?? [];
  const totalAwarded = grades.reduce((sum, grade) => sum + Number(grade.teacher_override_marks ?? grade.awarded_marks ?? 0), 0);
  const totalMarks = grades.reduce((sum, grade) => sum + Number(grade.max_marks ?? 0), 0);

  return (
    <div>
      <PageHeader title="AI Grading" subtitle="Choose a model, then run grading. Nothing happens automatically." actions={<button className="btn" disabled={!submission || (submission.answers?.length ?? 0) === 0} onClick={grade}><GraduationCap size={16} /> Grade</button>} />
      <section className="panel">
        <div className="form-grid compact">
          <select value={selectedModel} onChange={(e) => setSelectedModel(e.target.value)}>
            {["gemma3:4b", "qwen2.5:3b", "qwen2.5:7b-instruct", "qwen3:latest", "llama3:8b"].map((model) => <option key={model} value={model}>{model}</option>)}
          </select>
          <div className="muted">{submission ? `Submission ${submission.id}` : "Create and map a submission first."}</div>
        </div>
      </section>
      {submission && (
        <div className="metrics-grid">
          <StatCard label="Mapped Answers" value={submission.answers?.length ?? 0} />
          <StatCard label="Questions Graded" value={grades.length} />
          <StatCard label="Score" value={`${formatNumber(totalAwarded)} / ${formatNumber(totalMarks)}`} />
          <StatCard label="Assessment" value={assessment?.assessment_title ?? assessment?.original_filename ?? submission.assessment_id} />
        </div>
      )}
      <GradingDetailPage grades={grades} answers={submission?.answers ?? []} assessment={assessment} rubrics={[]} />
    </div>
  );
}

function TeacherReviewWizard({
  submission,
  assessment,
  rubrics,
  request,
  onReviewSaved,
  onNeedRubrics,
}: {
  submission: Submission | null;
  assessment: Assessment | null;
  rubrics: Rubric[];
  request: ReturnType<typeof useRequest>;
  onReviewSaved: () => void;
  onNeedRubrics: () => void;
}) {
  const [questionIndex, setQuestionIndex] = useState(0);
  const [showAllAnswers, setShowAllAnswers] = useState(false);

  useEffect(() => {
    if (submission?.grades?.length && !rubrics.length) void onNeedRubrics();
  }, [submission?.id, submission?.grades?.length, rubrics.length]);

  const answers = submission?.answers ?? [];
  const grades = submission?.grades ?? [];
  const totalAwarded = grades.reduce((sum, grade) => sum + Number(grade.teacher_override_marks ?? grade.awarded_marks ?? 0), 0);
  const totalMax = grades.reduce((sum, grade) => sum + Number(grade.max_marks ?? 0), 0);

  useEffect(() => {
    const firstPending = answers.findIndex((answer) => !grades.find((row) => row.question_id === answer.question_id)?.approved);
    setQuestionIndex(firstPending >= 0 ? firstPending : 0);
  }, [submission?.id, answers.length, grades.length]);

  const currentAnswer = answers[Math.min(questionIndex, Math.max(answers.length - 1, 0))];
  const currentQuestion = assessment?.questions.find((row) => row.id === currentAnswer?.question_id);
  const currentRubric = rubrics.find((row) => row.question_id === currentAnswer?.question_id);
  const currentGrade = grades.find((row) => row.question_id === currentAnswer?.question_id);
  const evidence = currentAnswer?.review_evidence;
  const displayLabel = currentAnswer?.display_number && currentQuestion ? `${currentQuestion.number}` : (currentQuestion?.number ?? "");

  async function saveReview(marks: number, note: string, approved: boolean, goNext = false) {
    if (!submission || !currentGrade) return;
    const saved = await request.run(() => api.reviewSubmission(submission.id, { grade_id: currentGrade.id, teacher_override_marks: marks, teacher_comments: note, approved }));
    if (!saved) return;
    await onReviewSaved();
    if (goNext) setQuestionIndex((value) => Math.min(value + 1, answers.length - 1));
  }

  async function approveAll() {
    if (!submission) return;
    const saved = await request.run(() => api.approveSubmission(submission.id, ""));
    if (!saved) return;
    await onReviewSaved();
  }

  return (
    <div>
      <PageHeader title="Teacher Review" subtitle="Review one question at a time and approve each result before final approval." />
      {!submission || !currentAnswer || !currentQuestion || !currentGrade ? <EmptyState title="No graded submission" detail="Run upload, OCR, mapping, and grading first." /> : (
        <section className="teacher-review-shell">
          <aside className="teacher-review-sidebar">
            <div className="teacher-review-brand">Submission #{submission.id} <Badge tone="green">{submission.status.split("_").join(" ")}</Badge></div>
            <div className="teacher-review-meta">
              <div><span>Student</span><strong>{submission.student_name}</strong></div>
              <div><span>Subject</span><strong>{assessment?.subject ?? assessment?.assessment_title ?? "Assessment"}</strong></div>
            </div>
            <div className="teacher-review-sidebar-header">
              <strong>Questions ({answers.length}/{answers.length})</strong>
            </div>
            {answers.map((answer, index) => {
              const question = assessment?.questions.find((row) => row.id === answer.question_id);
              const grade = grades.find((row) => row.question_id === answer.question_id);
              return (
                <button key={answer.id} className={index === questionIndex ? "teacher-review-question active" : "teacher-review-question"} onClick={() => setQuestionIndex(index)}>
                  <span>{question?.number ?? answer.display_number ?? answer.question_id}</span>
                  <strong>{grade ? `${formatNumber(grade.teacher_override_marks ?? grade.awarded_marks)} / ${formatNumber(grade.max_marks)}` : "Pending"}</strong>
                  <small>{question?.question_type?.toUpperCase() ?? answer.match_tier.toUpperCase()}</small>
                </button>
              );
            })}
            <div className="teacher-review-total">
              <span>Total</span>
              <strong>{formatNumber(totalAwarded)} / {formatNumber(totalMax)}</strong>
            </div>
          </aside>
          <div className="teacher-review-main">
            <div className="teacher-review-toolbar">
              <button className="btn btn-outline btn-sm" onClick={() => window.scrollTo({ top: 0, behavior: "smooth" })}><ChevronLeft size={16} /> Back to Submissions</button>
              <button className="btn btn-outline btn-sm" disabled={questionIndex === 0} onClick={() => setQuestionIndex(questionIndex - 1)}><ChevronLeft size={16} /> Previous</button>
              <select value={questionIndex} onChange={(e) => setQuestionIndex(Number(e.target.value))}>
                {answers.map((answer, index) => {
                  const question = assessment?.questions.find((row) => row.id === answer.question_id);
                  return <option key={answer.id} value={index}>{question?.number ?? answer.display_number ?? `Q${index + 1}`}</option>;
                })}
              </select>
              <button className="btn btn-outline btn-sm" disabled={questionIndex >= answers.length - 1} onClick={() => setQuestionIndex(questionIndex + 1)}>Next <ChevronRight size={16} /></button>
              <div className="teacher-review-toolbar-actions">
                <button className="btn btn-outline btn-sm" onClick={() => setShowAllAnswers(true)}>View All Answers</button>
                <button className="btn btn-sm" onClick={approveAll}><Check size={16} /> Approve All ({answers.length})</button>
              </div>
            </div>
            <div className="teacher-review-question-head">
              <div>
                <h2>{displayLabel}</h2>
                <p>{currentQuestion.text}</p>
              </div>
              <Badge tone="green">{formatNumber(currentGrade.teacher_override_marks ?? currentGrade.awarded_marks)} / {formatNumber(currentGrade.max_marks)}</Badge>
            </div>
            <div className="teacher-review-evidence-grid">
              <ReviewImageCard title="1) Cropped from Answer Sheet" imageUrl={evidence?.crop_image_url ?? evidence?.processed_page_image_url ?? null} meta={`Page ${evidence?.primary_page_number ?? currentAnswer.page_numbers?.[0] ?? "n/a"}${evidence?.line_range?.length === 2 ? ` • Lines ${evidence.line_range[0]}-${evidence.line_range[1]}` : ""}`} />
              <TextCard title="2) Extracted (Raw OCR)" text={evidence?.raw_block_text || currentAnswer.raw_answer_text || "No raw OCR available."} />
              <ReviewCleanedCard title="3) Cleaned (NLP Corrected)" text={evidence?.cleaned_block_text || currentAnswer.answer_text || "No cleaned text available."} corrections={evidence?.cleanup_corrections ?? []} confidence={evidence?.block_confidence ?? currentAnswer.confidence} />
              <TextCard title="4) Model Answer (Expected)" text={currentRubric?.model_answer || "Rubric not available."} />
            </div>
            <div className="teacher-review-lower-grid">
              <div className="card">
                <div className="card-header"><h3>5) Rubric / Marking Scheme</h3><Badge tone="green">Total Marks: {formatNumber(currentGrade.max_marks)}</Badge></div>
                <div className="card-body"><CriterionScores grade={currentGrade} rubric={currentRubric} /></div>
              </div>
              <div className="card">
                <div className="card-header"><h3>6) AI Evaluation</h3><Badge tone="green">Confidence: {formatPercent(currentGrade.confidence_score)}</Badge></div>
                <div className="card-body">
                  <div className="teacher-review-score-box">{formatNumber(currentGrade.teacher_override_marks ?? currentGrade.awarded_marks)} / {formatNumber(currentGrade.max_marks)}</div>
                  <div className="feedback-grid">
                    <TextList title="Strengths" items={currentGrade.strengths} />
                    <TextList title="Weaknesses" items={currentGrade.weaknesses} />
                    <TextList title="Improvement Suggestions" items={currentGrade.suggestions} />
                  </div>
                </div>
              </div>
              <TeacherReviewControls grade={currentGrade} onSave={saveReview} />
            </div>
            <div className="card">
              <div className="card-header"><h3>8) Answer Block Details (Debug)</h3><a className="btn btn-outline btn-sm" href={evidence?.processed_page_image_url ?? "#"} target="_blank" rel="noreferrer">View OCR Block</a></div>
              <div className="card-body teacher-review-debug-grid">
                <div><span>Detected Anchor</span><strong>{evidence?.anchor || "—"}</strong></div>
                <div><span>Page Numbers</span><strong>{(evidence?.page_numbers ?? currentAnswer.page_numbers)?.join(", ") || "n/a"}</strong></div>
                <div><span>Lines</span><strong>{evidence?.line_range?.length === 2 ? `${evidence.line_range[0]} - ${evidence.line_range[1]}` : "n/a"}</strong></div>
                <div><span>Block Confidence</span><strong>{formatPercent(evidence?.block_confidence ?? currentAnswer.confidence)}</strong></div>
                <div><span>Mapping Method</span><strong>{evidence?.mapping_method || currentAnswer.match_tier || "missing"}</strong></div>
                <div><span>Mapping Reason</span><strong>{evidence?.mapping_reason || currentAnswer.mapping_reason || "—"}</strong></div>
              </div>
            </div>
          </div>
        </section>
      )}
      {showAllAnswers && submission && (
        <div className="review-modal-backdrop" onClick={() => setShowAllAnswers(false)}>
          <div className="review-modal" onClick={(e) => e.stopPropagation()}>
            <div className="panel-title-row"><h3>All Answers</h3><button className="btn btn-outline btn-sm" onClick={() => setShowAllAnswers(false)}><X size={16} /></button></div>
            <div className="review-modal-list">
              {answers.map((answer) => {
                const question = assessment?.questions.find((row) => row.id === answer.question_id);
                const grade = grades.find((row) => row.question_id === answer.question_id);
                const rubric = rubrics.find((row) => row.question_id === answer.question_id);
                return (
                  <div key={answer.id} className="review-modal-item">
                    <strong>{question?.number ?? answer.display_number ?? answer.question_id} • {formatNumber(grade?.teacher_override_marks ?? grade?.awarded_marks ?? 0)} / {formatNumber(grade?.max_marks ?? 0)}</strong>
                    <p>{question?.text}</p>
                    <p><strong>Raw:</strong> {answer.raw_answer_text || "—"}</p>
                    <p><strong>Cleaned:</strong> {answer.answer_text || "—"}</p>
                    <p><strong>Model:</strong> {rubric?.model_answer || "—"}</p>
                  </div>
                );
              })}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

function TeacherReviewControls({ grade, onSave }: { grade: Grade; onSave: (marks: number, note: string, approved: boolean, goNext?: boolean) => void }) {
  const [marks, setMarks] = useState(grade.teacher_override_marks ?? grade.awarded_marks);
  const [note, setNote] = useState(grade.teacher_comments ?? "");
  useEffect(() => {
    setMarks(grade.teacher_override_marks ?? grade.awarded_marks);
    setNote(grade.teacher_comments ?? "");
  }, [grade]);
  return (
    <div className="card">
      <div className="card-header"><h3>7) Teacher Override</h3></div>
      <div className="card-body">
        <div className="teacher-review-override">
          <label><span className="label">Override Marks</span><input type="number" min={0} max={grade.max_marks} step={0.5} value={marks} onChange={(e) => setMarks(Number(e.target.value))} /></label>
          <label><span className="label">Comments (Optional)</span><textarea value={note} onChange={(e) => setNote(e.target.value)} /></label>
        </div>
        <div className="bottom-actions">
          <button className="btn btn-outline" onClick={() => onSave(marks, note, false)}><Check size={16} /> Save</button>
          <button className="btn" onClick={() => onSave(marks, note, true, true)}><CheckCircle2 size={16} /> Approve Question</button>
        </div>
      </div>
    </div>
  );
}

function ReviewImageCard({ title, imageUrl, meta }: { title: string; imageUrl: string | null; meta: string }) {
  return (
    <div className="card">
      <div className="card-header"><h3>{title}</h3></div>
      <div className="card-body">
        {imageUrl ? <img className="teacher-review-image" src={imageUrl} alt={title} /> : <div className="teacher-review-image-empty">No crop/debug evidence available.</div>}
        <div className="teacher-review-image-meta">{meta}</div>
      </div>
    </div>
  );
}

function ReviewCleanedCard({ title, text, corrections, confidence }: { title: string; text: string; corrections: Array<Record<string, unknown>>; confidence: number }) {
  return (
    <div className="card">
      <div className="card-header"><h3>{title}</h3></div>
      <div className="card-body">
        <p className="teacher-review-cleaned-text">{text}</p>
        <div className="teacher-review-chip-row">
          <Badge tone="green">Cleaning Confidence: {formatPercent(confidence)}</Badge>
          <Badge tone="gray">Corrections ({corrections.length})</Badge>
        </div>
      </div>
    </div>
  );
}

function FinalApprovalPage({
  submission,
  assessment,
  request,
  feedback,
  onApproved,
}: {
  submission: Submission | null;
  assessment: Assessment | null;
  request: ReturnType<typeof useRequest>;
  feedback: Array<{ id: number; submission_id: number; comments: string }>;
  onApproved: () => void;
}) {
  const [comments, setComments] = useState("");
  async function approve() {
    if (!submission) return;
    const result = await request.run(() => api.approveSubmission(submission.id, comments));
    if (result) await onApproved();
  }
  return (
    <div>
      <PageHeader title="Final Approval" subtitle="Approve only after grading and teacher review are complete." actions={<button className="btn" disabled={!submission || (submission.grades?.length ?? 0) === 0} onClick={approve}><Check size={16} /> Final Approval</button>} />
      {submission ? (
        <>
          <div className="metrics-grid">
            <StatCard label="Submission" value={submission.id} />
            <StatCard label="Assessment" value={assessment?.assessment_title ?? assessment?.original_filename ?? submission.assessment_id} />
            <StatCard label="Status" value={submission.status} />
            <StatCard label="Questions Reviewed" value={submission.grades?.length ?? 0} />
          </div>
          <section className="panel">
            <label className="label">Final teacher comments</label>
            <textarea placeholder="Add final approval notes..." value={comments} onChange={(e) => setComments(e.target.value)} />
          </section>
        </>
      ) : <EmptyState title="No submission selected" detail="Create and review a submission first." />}
      <FeedbackPage feedback={feedback} />
    </div>
  );
}

/* ================================
   ASSESSMENT UPLOAD
   ================================ */
function AssessmentUploadPage({ request, onCompleted }: { request: ReturnType<typeof useRequest>; onCompleted: (id: number) => void }) {
  const [file, setFile] = useState<File | null>(null);
  const [title, setTitle] = useState("");
  const [subject, setSubject] = useState("");
  const [grade, setGrade] = useState("");
  const [language, setLanguage] = useState<LanguageCode>("en");

  async function upload() {
    if (!file) return;
    const form = new FormData();
    form.append("file", file);
    if (title) form.append("title", title);
    if (subject) form.append("subject", subject);
    if (grade) form.append("grade", grade);
    form.append("language", language);
    const created = await request.run(() => api.uploadAssessment(form));
    if (!created) return;
    const extracted = await request.run(() => api.extractAssessment(created.assessment.id));
    if (extracted) onCompleted(extracted.id);
  }

  return (
    <div>
      <PageHeader title="Assessment Upload" subtitle="Upload an assessment document and run OCR-based question extraction." />
      <section className="panel">
        <div className="form-grid">
          <input placeholder="Title" value={title} onChange={(e) => setTitle(e.target.value)} />
          <input placeholder="Subject" value={subject} onChange={(e) => setSubject(e.target.value)} />
          <input placeholder="Grade / class" value={grade} onChange={(e) => setGrade(e.target.value)} />
          <label>
            <span className="label">Assessment language</span>
            <select value={language} onChange={(e) => setLanguage(e.target.value as LanguageCode)}>
              {[{ value: "en", label: "English" }, { value: "hi", label: "Hindi" }, { value: "ta", label: "Tamil" }, { value: "mixed", label: "Mixed" }].map((o) => <option key={o.value} value={o.value}>{o.label}</option>)}
            </select>
          </label>
          <input type="file" accept=".pdf,.docx,image/*" onChange={(e) => setFile(e.target.files?.[0] ?? null)} />
        </div>
        <button className="btn" onClick={upload}><Upload size={16} /> Upload and Extract Questions</button>
      </section>
    </div>
  );
}

/* ================================
   LESSON PLANNER IMPORT
   ================================ */
function LpImportPage({ request, onImported }: { request: ReturnType<typeof useRequest>; onImported: (a: Assessment) => void }) {
  const [rawJson, setRawJson] = useState("");
  const [preview, setPreview] = useState<LessonPlannerPreview | null>(null);
  const [localError, setLocalError] = useState("");
  const [selectedSection, setSelectedSection] = useState(0);
  const [selectedQuestionId, setSelectedQuestionId] = useState("");
  const [language, setLanguage] = useState<LanguageCode>("en");

  const allQuestions = preview?.sections.flatMap((s) => s.questions.map((q) => ({ ...q, sectionName: s.name }))) ?? [];
  const selectedQuestion = allQuestions.find((q) => q.question_id === selectedQuestionId) ?? allQuestions[0];

  async function loadFile(file: File | null) {
    setLocalError(""); setPreview(null);
    if (!file) return;
    try { setRawJson(await file.text()); } catch { setLocalError("Unable to read JSON file."); }
  }
  async function validate() {
    setLocalError(""); setPreview(null);
    if (!rawJson.trim()) { setLocalError("JSON is required."); return; }
    const result = await request.run(() => api.previewLessonPlanner(rawJson, language));
    if (result) { setPreview(result); setSelectedSection(0); setSelectedQuestionId(result.sections[0]?.questions[0]?.question_id ?? ""); }
  }
  async function doImport() {
    if (!preview || !rawJson.trim()) return;
    const created = await request.run(() => api.importLessonPlanner(rawJson, language));
    if (created) onImported(created);
  }

  return (
    <div>
      <PageHeader title="Lesson Planner Import" subtitle="Import assessments generated by Lesson Planner in JSON format."
        actions={<div className="btn-group">
          <button className="btn btn-outline" onClick={() => { setRawJson(""); setPreview(null); }}>Clear</button>
          <button className="btn" onClick={validate}><FileJson size={16} /> Validate and Preview</button>
          <button className="btn" disabled={!preview} onClick={doImport}><Check size={16} /> Import</button>
        </div>}
      />
      {localError && <div className="alert alert-error">{localError}</div>}
      <section className="panel import-panel">
        <div className="upload-box">
          <Upload size={34} /><strong>Upload JSON file</strong><span>Accepted format: .json</span>
          <input type="file" accept=".json,application/json" onChange={(e) => loadFile(e.target.files?.[0] ?? null)} />
        </div>
        <div>
          <label className="label">Assessment language</label>
          <select value={language} onChange={(e) => setLanguage(e.target.value as LanguageCode)}>
            {[{ value: "en", label: "English" }, { value: "hi", label: "Hindi" }, { value: "ta", label: "Tamil" }, { value: "mixed", label: "Mixed" }].map((o) => <option key={o.value} value={o.value}>{o.label}</option>)}
          </select>
          <label className="label">Paste JSON</label>
          <textarea className="large" placeholder='Paste your JSON content here...' value={rawJson} onChange={(e) => { setRawJson(e.target.value); setPreview(null); }} />
          <small className="muted">{rawJson.length.toLocaleString()} characters</small>
        </div>
        <aside className="guide-panel">
          <strong>JSON Format Guide</strong>
          <ul><li>Export from Lesson Planner</li><li>Sections with questions</li><li>Options, marks, answer keys</li><li>Board, class, unit, chapter metadata</li></ul>
        </aside>
      </section>
      {preview && (
        <>
          <div className="alert alert-success"><CheckCircle2 size={17} /> JSON is valid and normalized by the backend.</div>
          <div className="metrics-grid">
            <StatCard label="Board" value={preview.metadata.board ?? "n/a"} icon={<BookOpen size={18} />} />
            <StatCard label="Class" value={preview.metadata.class_name ?? "n/a"} icon={<GraduationCap size={18} />} />
            <StatCard label="Unit" value={preview.metadata.unit_title ?? preview.metadata.unit_id ?? "n/a"} icon={<Layers size={18} />} />
            <StatCard label="Assessment" value={preview.metadata.assessment_title ?? "Assessment"} icon={<FileText size={18} />} />
            <StatCard label="Questions" value={preview.summary.total_questions} icon={<ListChecks size={18} />} />
            <StatCard label="Total Marks" value={preview.summary.total_marks} icon={<CheckCircle2 size={18} />} />
          </div>
          <section className="split-layout">
            <div className="panel">
              <h3>Assessment Preview</h3>
              <div className="tab-row">
                {preview.sections.map((section, i) => (
                  <button key={section.name} className={selectedSection === i ? "tab-active" : "btn btn-outline btn-sm"} onClick={() => { setSelectedSection(i); setSelectedQuestionId(section.questions[0]?.question_id ?? ""); }}>
                    {section.title ?? `Section ${section.name}`} ({section.total_questions})
                  </button>
                ))}
              </div>
              <div className="table-wrap">
                <table>
                  <thead><tr><th>#</th><th>ID</th><th>Type</th><th>Marks</th><th>Preview</th></tr></thead>
                  <tbody>
                    {preview.sections[selectedSection]?.questions.map((q, i) => (
                      <tr key={q.question_id} className={selectedQuestion?.question_id === q.question_id ? "selected-row" : ""} onClick={() => setSelectedQuestionId(q.question_id)}>
                        <td>{i + 1}</td><td>{q.number}</td><td><Badge tone="green">{q.question_type}</Badge></td><td>{q.marks}</td><td>{truncate(q.text, 80)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
            <LPQuestionDetail question={selectedQuestion} />
          </section>
        </>
      )}
    </div>
  );
}

function LPQuestionDetail({ question }: { question?: LessonPlannerQuestionPreview & { sectionName?: string } }) {
  if (!question) return <EmptyState title="No question selected" detail="Validate JSON to preview normalized questions." />;
  return (
    <section className="panel detail-panel">
      <div className="panel-title-row"><h3>Question Details: {question.number}</h3><Badge tone="green">{question.question_type}</Badge></div>
      <dl className="detail-list">
        <div><dt>Section</dt><dd>{question.sectionName ?? "n/a"}</dd></div>
        <div><dt>Marks</dt><dd>{question.marks}</dd></div>
        <div><dt>Question</dt><dd>{question.text}</dd></div>
      </dl>
      {question.case_study && <><label className="label">Case Study</label><p>{question.case_study}</p></>}
      {Object.keys(question.options).length > 0 && (
        <><label className="label">Options</label>
          <div className="option-list">
            {Object.entries(question.options).map(([k, v]) => (
              <div key={k} className={question.correct_option === k ? "option correct-option" : "option"}><span>{k}</span><p>{v}</p>{question.correct_option === k && <Check size={16} />}</div>
            ))}
          </div>
        </>
      )}
      <label className="label">Answer Key</label>
      <p>{question.correct_option ? `${question.correct_option}: ` : ""}{question.model_answer || "Not provided"}</p>
    </section>
  );
}

/* ================================
   QUESTION REVIEW
   ================================ */
function QuestionReviewPage({ assessment, request, onSaved }: { assessment: Assessment; request: ReturnType<typeof useRequest>; onSaved: () => void }) {
  const [questions, setQuestions] = useState(assessment.questions);
  useEffect(() => { setQuestions(assessment.questions); }, [assessment]);

  async function save() {
    const payload = questions.map((q, i) => ({ number: q.number, text: q.text, marks: q.marks, question_type: q.question_type, section_id: q.section_id ?? null, parent_question_id: q.parent_question_id ?? null, options_json: q.options_json ?? {}, correct_option: q.correct_option ?? null, case_study: q.case_study ?? null, order_index: i + 1 }));
    const saved = await request.run(() => api.updateQuestions(assessment.id, payload));
    if (saved) onSaved();
  }

  return (
    <div>
      <PageHeader title="Teacher Question Review" subtitle="Review extracted questions before rubric generation." actions={<button className="btn" onClick={save}><Check size={16} /> Save Reviewed Questions</button>} />
      {questions.map((q, i) => (
        <section className="panel" key={q.id}>
          <div className="editor-row">
            <input value={q.number} onChange={(e) => setQuestions(questions.map((x, j) => j === i ? { ...x, number: e.target.value } : x))} />
            <textarea value={q.text} onChange={(e) => setQuestions(questions.map((x, j) => j === i ? { ...x, text: e.target.value } : x))} />
            <input type="number" value={q.marks} onChange={(e) => setQuestions(questions.map((x, j) => j === i ? { ...x, marks: Number(e.target.value) } : x))} />
          </div>
        </section>
      ))}
    </div>
  );
}

/* ================================
   STUDENT UPLOAD
   ================================ */
function StudentUploadPage({ assessments, request, onUploaded }: { assessments: Assessment[]; request: ReturnType<typeof useRequest>; onUploaded: (s: Submission) => void }) {
  const [assessmentId, setAssessmentId] = useState(0);
  const [studentName, setStudentName] = useState("");
  const [studentIdentifier, setStudentIdentifier] = useState("");
  const [file, setFile] = useState<File | null>(null);
  const [language, setLanguage] = useState<LanguageCode>("en");
  useEffect(() => { const a = assessments.find((x) => x.id === assessmentId); if (a?.language) setLanguage(a.language); }, [assessmentId, assessments]);

  async function upload() {
    if (!assessmentId || !studentName || !file) return;
    const form = new FormData();
    form.append("assessment_id", String(assessmentId));
    form.append("student_name", studentName);
    form.append("student_identifier", studentIdentifier);
    form.append("file", file);
    form.append("language", language);
    const created = await request.run(() => api.uploadSubmission(form));
    if (created) onUploaded(created);
  }

  return (
    <div>
      <PageHeader title="Student Answer Upload" subtitle="Upload a student answer sheet for OCR extraction and grading." />
      <section className="panel">
        <div className="form-grid">
          <select value={assessmentId} onChange={(e) => setAssessmentId(Number(e.target.value))}>
            <option value={0}>Select assessment</option>
            {assessments.map((a) => <option key={a.id} value={a.id}>{a.assessment_title ?? a.original_filename}</option>)}
          </select>
          <input placeholder="Student name" value={studentName} onChange={(e) => setStudentName(e.target.value)} />
          <input placeholder="Student ID" value={studentIdentifier} onChange={(e) => setStudentIdentifier(e.target.value)} />
          <label><span className="label">Submission language</span>
            <select value={language} onChange={(e) => setLanguage(e.target.value as LanguageCode)}>
              {[{ value: "en", label: "English" }, { value: "hi", label: "Hindi" }, { value: "ta", label: "Tamil" }, { value: "mixed", label: "Mixed" }].map((o) => <option key={o.value} value={o.value}>{o.label}</option>)}
            </select>
          </label>
          <input type="file" accept=".pdf,.docx,image/*" onChange={(e) => setFile(e.target.files?.[0] ?? null)} />
        </div>
        <button className="btn" onClick={upload}><Upload size={16} /> Upload Student Answer Sheet</button>
      </section>
    </div>
  );
}

/* ================================
   GRADING PAGE
   ================================ */
type ReviewTab = "overview" | "ocr" | "mapping" | "grading" | "pipeline" | "logs";

function GradingPage({ submission, assessment, rubrics, setSubmission, loadAssessment, request }: {
  submission: Submission | null;
  assessment: Assessment | null;
  rubrics: Rubric[];
  setSubmission: (s: Submission) => void;
  loadAssessment: (id: number) => Promise<Assessment | undefined>;
  request: ReturnType<typeof useRequest>;
}) {
  const [submissionId, setSubmissionId] = useState(submission?.id ? String(submission.id) : "");
  const [comments, setComments] = useState("");
  const [stepMessage, setStepMessage] = useState("");
  const [extractionError, setExtractionError] = useState("");
  const [gradingError, setGradingError] = useState("");
  const [activeTab, setActiveTab] = useState<ReviewTab>("overview");
  const [questionIndex, setQuestionIndex] = useState(0);
  const [search, setSearch] = useState("");
  const [pipeline, setPipeline] = useState<PipelineRun | null>(null);
  const [flagged, setFlagged] = useState<Set<number>>(new Set());
  const [gradingModel, setGradingModel] = useState("qwen2.5:3b");

  useEffect(() => { setSubmissionId(submission?.id ? String(submission.id) : ""); }, [submission]);
  useEffect(() => { setStepMessage(""); setExtractionError(""); setGradingError(""); }, [submissionId]);
  useEffect(() => { if (submission?.id) loadPipeline(submission.id); else setPipeline(null); }, [submission?.id]);
  useEffect(() => { setQuestionIndex(0); }, [search, submission?.id]);

  async function loadPipeline(id: number) { try { setPipeline(await api.getSubmissionPipeline(id)); } catch { setPipeline(null); } }
  async function load() {
    const id = Number(submissionId);
    if (!id) return;
    const row = await request.run(() => api.getSubmission(id));
    if (row) { setSubmission(row); await loadAssessment(row.assessment_id); await loadPipeline(row.id); }
  }
  async function extractAnswers() {
    const id = Number(submissionId);
    if (!id) return;
    setExtractionError(""); setGradingError(""); setStepMessage("Running OCR and answer mapping...");
    try { await api.extractAnswers(id); } catch (err) { setExtractionError(err instanceof Error ? err.message : "Extraction failed"); setStepMessage("Extraction failed"); return; }
    await load(); setStepMessage("Answers extracted");
  }
  async function gradeSubmission() {
    const id = Number(submissionId);
    if (!id || answers.length === 0) return;
    setExtractionError(""); setGradingError(""); setStepMessage("Grading answers...");
    try { await api.gradeSubmission(id, gradingModel); } catch (err) { setGradingError(err instanceof Error ? err.message : "Grading failed"); setStepMessage(""); return; }
    await load(); setStepMessage("Grades generated");
  }
  async function saveOverride(grade: Grade, marks: number, note: string, goNext = false) {
    await request.run(() => api.overrideGrade(grade.id, { teacher_override_marks: marks, teacher_comments: note, approved: true }));
    await load();
    if (goNext) setQuestionIndex((v) => Math.min(v + 1, answers.length - 1));
  }

  const answers = submission?.answers ?? [];
  const grades = submission?.grades ?? [];
  const summary = {
    awardedMarks: grades.reduce((s, g) => s + Number(g.teacher_override_marks ?? g.awarded_marks ?? 0), 0),
    maxMarks: grades.reduce((s, g) => s + Number(g.max_marks ?? 0), 0),
    ocrConfidence: average((submission?.ocr_results ?? []).map((p) => p.confidence)),
    mappingConfidence: average(answers.map((a) => a.confidence)),
    gradingConfidence: average(grades.map((g) => g.confidence_score)),
    pipelineDuration: pipeline?.total_duration_ms ?? null,
  };
  const filteredAnswers = answers.filter((a) => {
    const q = assessment?.questions.find((x) => x.id === a.question_id);
    return `${q?.number ?? ""} ${q?.text ?? ""} ${a.answer_text}`.toLowerCase().includes(search.toLowerCase());
  });
  const visibleAnswers = filteredAnswers.length ? filteredAnswers : answers;
  const currentAnswer = visibleAnswers[Math.min(questionIndex, Math.max(visibleAnswers.length - 1, 0))];
  const currentQuestion = assessment?.questions.find((x) => x.id === currentAnswer?.question_id);
  const currentRubric = rubrics.find((x) => x.question_id === currentAnswer?.question_id);
  const currentGrade = grades.find((x) => x.question_id === currentAnswer?.question_id);
  const hasSubmission = Number(submissionId) > 0;
  const hasMappedAnswers = answers.length > 0;
  const hasGrades = grades.length > 0;

  const TAB_ITEMS: Array<{ key: ReviewTab; label: string }> = [
    { key: "overview", label: "Overview" },
    { key: "ocr", label: "OCR Review" },
    { key: "mapping", label: "Answer Mapping" },
    { key: "grading", label: "Grading" },
    { key: "pipeline", label: "Pipeline" },
    { key: "logs", label: "Logs" },
  ];

  return (
    <div>
      <PageHeader title="Grading Review" subtitle="Review AI graded answers and provide final teacher approval."
        actions={<div className="btn-group">
          <button className="btn btn-outline" disabled title="Report export not available"><FileText size={16} /> Export</button>
          <button className="btn" disabled={!submission || !hasGrades} onClick={() => submission && request.run(() => api.approveSubmission(submission.id, comments))}><Check size={16} /> Approve All</button>
        </div>}
      />

      <div className="panel">
        <div className="form-grid compact">
          <input placeholder="Submission ID" value={submissionId} onChange={(e) => setSubmissionId(e.target.value)} />
          <select value={gradingModel} onChange={(e) => setGradingModel(e.target.value)}>
            {["qwen2.5:3b", "qwen2.5:7b-instruct", "gemma3:4b", "llama3:8b", "qwen3:latest"].map((model) => <option key={model} value={model}>{model}</option>)}
          </select>
          <button className="btn" onClick={load}>Load</button>
          <button className="btn" disabled={!hasSubmission} onClick={extractAnswers}>Extract Answers</button>
          <button className="btn" disabled={!hasSubmission || !hasMappedAnswers} onClick={gradeSubmission}>{hasGrades ? "Re-grade" : "Grade"}</button>
        </div>
        {stepMessage && <div className="alert alert-info" style={{ marginTop: 8 }}>{stepMessage}</div>}
        {extractionError && <div className="alert alert-error" style={{ marginTop: 8 }}><strong>Extraction failed:</strong> {extractionError}</div>}
        {gradingError && <div className="alert alert-error" style={{ marginTop: 8 }}><strong>Grading failed:</strong> {gradingError}</div>}
      </div>

      {submission && (
        <div className="summary-grid">
          <div className="card">
            <div className="card-header"><h3>Submission #{submission.id}</h3><Badge tone={submission.status === "approved" ? "green" : submission.status === "graded" ? "amber" : "gray"}>{submission.status}</Badge></div>
            <div className="card-body">
              <dl className="meta-list-2col">
                <div><dt>Student</dt><dd>{submission.student_name}</dd></div>
                <div><dt>Assessment</dt><dd>{assessment?.assessment_title ?? assessment?.original_filename ?? submission.assessment_id}</dd></div>
                <div><dt>Language</dt><dd>{languageLabel(submission.detected_language ?? submission.language)}</dd></div>
                <div><dt>Total</dt><dd>{formatNumber(summary.awardedMarks)} / {formatNumber(summary.maxMarks)}</dd></div>
              </dl>
            </div>
          </div>
          <StatCard label="OCR Confidence" value={formatPercent(summary.ocrConfidence)} icon={<FileText size={18} />} />
          <StatCard label="Mapping Confidence" value={formatPercent(summary.mappingConfidence)} icon={<FileText size={18} />} />
          <StatCard label="Grading Confidence" value={formatPercent(summary.gradingConfidence)} icon={<FileText size={18} />} />
          <StatCard label="Duration" value={formatDuration(summary.pipelineDuration)} icon={<FileText size={18} />} />
        </div>
      )}

      <div className="tab-strip">
        {TAB_ITEMS.map((t) => (
          <button key={t.key} className={activeTab === t.key ? "tab-active" : ""} onClick={() => setActiveTab(t.key)}>{t.label}</button>
        ))}
      </div>

      {activeTab === "overview" && (
        <section className="review-shell">
          <aside className="question-list-panel">
            <div className="panel-title-row"><h3>Questions</h3><Badge tone="green">{answers.length}</Badge></div>
            <div className="search-box"><input placeholder="Search questions..." value={search} onChange={(e) => setSearch(e.target.value)} /></div>
            {answers.map((a) => {
              const q = assessment?.questions.find((x) => x.id === a.question_id);
              const g = grades.find((x) => x.question_id === a.question_id);
              return (
                <button key={a.id} className={currentAnswer?.id === a.id ? "question-list-item active" : "question-list-item"} onClick={() => setQuestionIndex(visibleAnswers.findIndex((x) => x.id === a.id))}>
                  <span>Q{q?.number ?? a.question_id}</span>
                  <strong>{g ? `${formatNumber(g.teacher_override_marks ?? g.awarded_marks)} / ${formatNumber(g.max_marks)}` : "Pending"}</strong>
                  <small>{truncate(q?.text ?? a.answer_text, 48)}</small>
                  <em>{a.match_tier || "missing"} | {formatPercent(a.confidence)}{flagged.has(a.id) ? " | flagged" : ""}</em>
                </button>
              );
            })}
            {answers.length === 0 && <EmptyState title="No mapped answers" detail="Run answer extraction first." />}
          </aside>

          <div className="review-main">
            {!currentAnswer || !currentQuestion ? (
              <EmptyState title="No question selected" detail="Load a submission and run extraction." />
            ) : (
              <>
                <div className="review-toolbar">
                  <button className="btn btn-outline btn-sm" disabled={questionIndex === 0} onClick={() => setQuestionIndex(questionIndex - 1)}><ChevronLeft size={16} /> Previous</button>
                  <strong>Question {currentQuestion.number}</strong>
                  <button className="btn btn-outline btn-sm" disabled={questionIndex >= visibleAnswers.length - 1} onClick={() => setQuestionIndex(questionIndex + 1)}>Next <ChevronRight size={16} /></button>
                </div>
                <div className="card">
                  <div className="card-body">
                    <div className="panel-title-row"><h3>Question</h3><Badge tone="green">Mapping: {formatPercent(currentAnswer.confidence)}</Badge></div>
                    <p>{currentQuestion.text}</p>
                    <div className="answer-compare">
                      <TextCard title="Cleaned Student Answer" text={currentAnswer.answer_text || "No answer mapped."} />
                      <TextCard title="Raw Student Answer" text={currentAnswer.raw_answer_text || currentAnswer.answer_text || "No raw answer available."} />
                    </div>
                    <div className="answer-compare">
                      <TextCard title="Model Answer" text={currentRubric?.model_answer || "Rubric not generated."} />
                      <TextCard title="Mapping Note" text={currentAnswer.mapping_reason || "No mapping note."} />
                    </div>
                  </div>
                </div>
                <div className="card">
                  <div className="card-header"><h3>Rubric & Criterion Scores</h3>{currentGrade && <Badge tone="green">{formatNumber(currentGrade.teacher_override_marks ?? currentGrade.awarded_marks)} / {formatNumber(currentGrade.max_marks)}</Badge>}</div>
                  <div className="card-body"><CriterionScores grade={currentGrade} rubric={currentRubric} /></div>
                </div>
                <div className="card">
                  <div className="card-header"><h3>AI Feedback</h3><Badge tone={currentGrade ? "green" : "gray"}>{currentGrade ? formatPercent(currentGrade.confidence_score) : "Not graded"}</Badge></div>
                  <div className="card-body">
                    {currentGrade ? (
                      <div className="feedback-grid">
                        <TextList title="Strengths" items={currentGrade.strengths} />
                        <TextList title="Weaknesses" items={currentGrade.weaknesses} />
                        <TextList title="Suggestions" items={currentGrade.suggestions} />
                      </div>
                    ) : <p className="muted">Run grading to view AI feedback.</p>}
                  </div>
                </div>
                {currentGrade && <TeacherOverridePanel grade={currentGrade} flagged={flagged.has(currentAnswer.id)} onToggleFlag={() => { const n = new Set(flagged); if (n.has(currentAnswer.id)) n.delete(currentAnswer.id); else n.add(currentAnswer.id); setFlagged(n); }} onSave={(marks, note, goNext) => saveOverride(currentGrade, marks, note, goNext)} />}
              </>
            )}
          </div>
        </section>
      )}

      {activeTab === "ocr" && <OCRReviewPage submission={submission} />}
      {activeTab === "mapping" && <MappingPage answers={answers} assessment={assessment} />}
      {activeTab === "grading" && <GradingDetailPage grades={grades} answers={answers} assessment={assessment} rubrics={rubrics} />}
      {activeTab === "pipeline" && <PipelineDetailCard pipeline={pipeline} />}
      {activeTab === "logs" && <PipelineLogs pipeline={pipeline} />}

      <div className="panel">
        <label className="label">Final teacher comments</label>
        <textarea placeholder="Add final approval notes..." value={comments} onChange={(e) => setComments(e.target.value)} />
      </div>
    </div>
  );
}

function TeacherOverridePanel({ grade, flagged, onToggleFlag, onSave }: { grade: Grade; flagged: boolean; onToggleFlag: () => void; onSave: (marks: number, note: string, goNext: boolean) => void }) {
  const [marks, setMarks] = useState(grade.teacher_override_marks ?? grade.awarded_marks);
  const [note, setNote] = useState(grade.teacher_comments ?? "");
  useEffect(() => { setMarks(grade.teacher_override_marks ?? grade.awarded_marks); setNote(grade.teacher_comments ?? ""); }, [grade]);
  return (
    <div className="card">
      <div className="card-header"><h3>Teacher Override</h3><button className={`btn btn-outline btn-sm ${flagged ? "btn-danger" : ""}`} onClick={onToggleFlag}><FlagIcon /> {flagged ? "Flagged" : "Flag for Review"}</button></div>
      <div className="card-body">
        <div className="form-grid" style={{ gridTemplateColumns: "1fr 1fr" }}>
          <label><span className="label">Override Marks</span><input type="number" min={0} max={grade.max_marks} step={0.5} value={marks} onChange={(e) => setMarks(Number(e.target.value))} /></label>
          <label><span className="label">Notes</span><textarea placeholder="Add note for moderation" value={note} onChange={(e) => setNote(e.target.value)} /></label>
        </div>
        <div className="bottom-actions">
          <button className="btn btn-outline" onClick={() => onSave(marks, note, false)}><Save size={16} /> Save</button>
          <button className="btn" onClick={() => onSave(marks, note, true)}><Check size={16} /> Save and Next</button>
        </div>
      </div>
    </div>
  );
}

function FlagIcon() { return <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"><path d="M4 15s1-1 4-1 5 2 8 2 4-1 4-1V3s-1 1-4 1-5-2-8-2-4 1-4 1z"/><line x1="4" y1="22" x2="4" y2="15"/></svg>; }

function dedupeOcrPages<T extends { page: number }>(pages: T[]) {
  const unique = new Map<number, T>();
  for (const page of pages) {
    if (!unique.has(page.page)) unique.set(page.page, page);
  }
  return Array.from(unique.values()).sort((a, b) => a.page - b.page);
}

function getPreferredOcrText(page: Pick<OcrLabPageResult, "projected_cleaned_text" | "cleaned_text" | "ocr_text">) {
  return page.projected_cleaned_text || page.cleaned_text || page.ocr_text || "";
}

function prettyJson(value: unknown) {
  try {
    return JSON.stringify(value ?? {}, null, 2);
  } catch {
    return "{}";
  }
}

function readLayoutLines(page: Pick<OcrLabPageResult, "layout_page" | "reconstructed_lines">) {
  const layoutPage = page.layout_page;
  const layoutLines = Array.isArray(layoutPage?.lines) ? layoutPage.lines : [];
  const source = layoutLines.length > 0 ? layoutLines : (page.reconstructed_lines ?? []);
  return source
    .map((line, index) => {
      const rawBox = Array.isArray((line as Record<string, unknown>).bbox) ? ((line as Record<string, unknown>).bbox as unknown[]) : [];
      const bbox = rawBox.map((value) => Number(value)).filter((value) => Number.isFinite(value));
      return {
        id: Number((line as Record<string, unknown>).id ?? index + 1),
        text: String((line as Record<string, unknown>).text ?? "").trim(),
        bbox: bbox.length >= 4 ? bbox.slice(0, 4) : [0, 0, 0, 0],
        readingOrder: Number((line as Record<string, unknown>).reading_order ?? index + 1),
        avgHeight: Number((line as Record<string, unknown>).avg_height ?? 0),
      };
    })
    .filter((line) => line.text);
}

function renderLayoutPreservedText(page: Pick<OcrLabPageResult, "layout_page" | "reconstructed_lines" | "projected_cleaned_text" | "cleaned_text" | "ocr_text">) {
  const lines = readLayoutLines(page);
  if (lines.length === 0) return getPreferredOcrText(page) || "No OCR text available.";

  const sorted = [...lines].sort((a, b) => {
    if (a.readingOrder !== b.readingOrder) return a.readingOrder - b.readingOrder;
    if (a.bbox[1] !== b.bbox[1]) return a.bbox[1] - b.bbox[1];
    return a.bbox[0] - b.bbox[0];
  });
  const leftEdges = sorted.map((line) => line.bbox[0]).filter((value) => Number.isFinite(value));
  const minLeft = leftEdges.length > 0 ? Math.min(...leftEdges) : 0;
  const pageRight = sorted.reduce((max, line) => Math.max(max, line.bbox[2]), 0);
  const avgHeight = sorted.reduce((sum, line) => sum + Math.max(line.avgHeight || (line.bbox[3] - line.bbox[1]), 1), 0) / Math.max(sorted.length, 1);
  const approxCharUnit = Math.max(8, (pageRight - minLeft) / 72);

  const rendered: string[] = [];
  let previousBottom = 0;
  for (const [index, line] of sorted.entries()) {
    const top = line.bbox[1];
    const bottom = line.bbox[3];
    const verticalGap = index === 0 ? 0 : Math.max(0, top - previousBottom);
    if (index > 0 && verticalGap > avgHeight * 0.9) {
      rendered.push("");
    }
    if (index > 0 && verticalGap > avgHeight * 1.8) {
      rendered.push("");
    }
    const indentSpaces = Math.max(0, Math.min(28, Math.round((line.bbox[0] - minLeft) / approxCharUnit)));
    rendered.push(`${" ".repeat(indentSpaces)}${line.text}`);
    previousBottom = bottom;
  }
  return rendered.join("\n").trim() || getPreferredOcrText(page) || "No OCR text available.";
}

function LayoutTextCard({ title, text }: { title: string; text: string }) {
  return (
    <div className="text-card">
      <strong>{title}</strong>
      <pre>{text}</pre>
    </div>
  );
}

function OCRLabPageDetail({ page }: { page: OcrLabPageResult }) {
  const renderedText = getPreferredOcrText(page) || renderLayoutPreservedText(page);
  return (
    <article className="review-block">
      <div className="panel-title-row"><h3>Page {page.page}</h3><Badge tone="blue">{formatPercent(page.average_confidence)}</Badge></div>
      <p className="muted">
        Engine: {page.ocr_engine || page.selected_variant || page.preprocessing} | Rotation: {page.rotation || 0}° | {page.text_length} chars | OCR Lang: {languageLabel(page.detected_language ?? page.selected_language)}
      </p>
      <div className="ocr-debug-grid">
        <div>
          <strong>Original</strong>
          {page.original_image_url ? <img className="ocr-debug-image" src={page.original_image_url} alt={`Original page ${page.page}`} /> : null}
          <small className="muted">{page.original_image_path || "Original image unavailable."}</small>
        </div>
        <div>
          <strong>Selected</strong>
          {page.processed_image_url ? <img className="ocr-debug-image" src={page.processed_image_url} alt={`Processed page ${page.page}`} /> : null}
          <small className="muted">{page.processed_image_path || "Processed image unavailable."}</small>
        </div>
      </div>
      <LayoutTextCard title="Extracted Text" text={renderedText} />
      {page.structured_json ? <LayoutTextCard title="Structured JSON" text={prettyJson(page.structured_json)} /> : null}
    </article>
  );
}

function OCRReviewPage({ submission, ocrSummary }: { submission: Submission | null; ocrSummary?: SubmissionOCRExtraction | null }) {
  const livePages = dedupeOcrPages(ocrSummary && ocrSummary.submission_id === submission?.id ? ocrSummary.pages : []);
  const persistedPages = dedupeOcrPages(
    (submission?.ocr_results ?? []).map((page) => {
      const layout = (page.layout_json ?? {}) as Record<string, unknown>;
      return {
        page: page.page_number,
        ocr_text: String(layout.raw_text ?? page.text),
        cleaned_text: String(layout.cleaned_text ?? page.text),
        text_length: page.text.length,
        average_confidence: page.confidence,
        preprocessing: String(layout.preprocessing ?? "unknown"),
        rotation: Number(layout.rotation ?? 0),
        selected_variant: String(layout.selected_variant ?? layout.preprocessing ?? "unknown"),
        detected_anchors: Array.isArray(layout.detected_anchors) ? (layout.detected_anchors as string[]) : [],
        original_image_url: submission ? `/api/submission/${submission.id}/ocr-debug-image?page=${page.page_number}&kind=source` : null,
        processed_image_url: submission ? `/api/submission/${submission.id}/ocr-debug-image?page=${page.page_number}&kind=processed` : null,
        original_image_path: String(layout.source_image_path ?? ""),
        processed_image_path: String(layout.processed_image_path ?? ""),
        variants: Array.isArray(layout.ocr_runs) ? (layout.ocr_runs as Array<Record<string, unknown>>) : [],
        answer_blocks: Array.isArray(layout.answer_blocks) ? (layout.answer_blocks as Array<Record<string, unknown>>) : [],
        raw_answer_blocks: Array.isArray(layout.raw_answer_blocks) ? (layout.raw_answer_blocks as Array<Record<string, unknown>>) : [],
        cleanup_corrections: Array.isArray(layout.cleanup_corrections) ? (layout.cleanup_corrections as Array<Record<string, unknown>>) : [],
        reconstructed_lines: Array.isArray(layout.reconstructed_lines) ? (layout.reconstructed_lines as Array<Record<string, unknown>>) : [],
        layout_blocks: Array.isArray(layout.layout_blocks) ? (layout.layout_blocks as Array<Record<string, unknown>>) : [],
        layout_page: typeof layout.layout_page === "object" && layout.layout_page ? (layout.layout_page as Record<string, unknown>) : {},
        projected_raw_text: typeof layout.projected_raw_text === "string" ? layout.projected_raw_text : null,
        projected_cleaned_text: typeof layout.projected_cleaned_text === "string" ? layout.projected_cleaned_text : null,
        layout_metrics: typeof layout.layout_metrics === "object" && layout.layout_metrics ? (layout.layout_metrics as Record<string, unknown>) : {},
      };
    }),
  );
  const displayPages = livePages.length > 0 ? livePages : persistedPages;
  if (!submission) return <EmptyState title="No submission loaded" detail="Load a submission to inspect OCR output." />;
  return (
    <div className="panel">
      <h3>OCR Review</h3>
      {displayPages.map((page) => (
        <article className="review-block" key={`ocr-${page.page}`}>
          <div className="panel-title-row"><h3>Page {page.page}</h3><Badge tone="green">{formatPercent(page.average_confidence)}</Badge></div>
          <p className="muted">Prep: {page.preprocessing} | Variant: {page.selected_variant || page.preprocessing} | Rotation: {page.rotation || 0}° | {page.text_length} chars</p>
          <div className="ocr-debug-grid">
            <div>
              <strong>Original</strong>
              {page.original_image_url ? <img className="ocr-debug-image" src={page.original_image_url} alt={`Original page ${page.page}`} /> : null}
              <small className="muted">{page.original_image_path || "Original image unavailable."}</small>
            </div>
            <div>
              <strong>Selected</strong>
              {page.processed_image_url ? <img className="ocr-debug-image" src={page.processed_image_url} alt={`Processed page ${page.page}`} /> : null}
              <small className="muted">{page.processed_image_path || "Processed image unavailable."}</small>
            </div>
          </div>
          <p className="muted">Detected anchors: {(page.detected_anchors ?? []).join(", ") || "none"}</p>
          <div className="answer-compare">
            <TextCard title="Raw OCR Text" text={page.ocr_text || "No OCR text detected."} />
            <TextCard title="Cleaned OCR Text" text={(page.cleaned_text as string) || "No cleaned OCR text available."} />
          </div>
          {Array.isArray(page.variants) && page.variants.length > 0 ? (
            <div className="table-wrap">
              <table>
                <thead><tr><th>Variant</th><th>Confidence</th><th>Chars</th><th>Anchors</th><th>Language</th><th>Image</th></tr></thead>
                <tbody>
                  {page.variants.map((variant, index) => (
                    <tr key={`${page.page}-${index}`}>
                      <td>{String(variant.preprocessing ?? "unknown")}</td>
                      <td>{formatPercent(Number(variant.confidence ?? 0))}</td>
                      <td>{Number(variant.text_length ?? 0)}</td>
                      <td>{Array.isArray(variant.detected_anchors) ? (variant.detected_anchors as Array<unknown>).join(", ") : "—"}</td>
                      <td>{String(variant.selected_language ?? "n/a")}</td>
                      <td>{truncate(String(variant.processed_image_path ?? "—"), 60)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : null}
          {Array.isArray(page.cleanup_corrections) && page.cleanup_corrections.length > 0 ? (
            <div className="table-wrap">
              <table>
                <thead><tr><th>Original</th><th>Corrected</th><th>Similarity</th><th>Source</th></tr></thead>
                <tbody>
                  {page.cleanup_corrections.map((correction, index) => (
                    <tr key={`${page.page}-cleanup-${index}`}>
                      <td>{String(correction.original ?? "—")}</td>
                      <td>{String(correction.corrected ?? "—")}</td>
                      <td>{String(correction.similarity ?? "—")}</td>
                      <td>{String(correction.source ?? "—")}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : null}
          {Array.isArray(page.answer_blocks) && page.answer_blocks.length > 0 ? (
            <div className="table-wrap">
              <table>
                <thead><tr><th>Answer</th><th>Pages</th><th>Confidence</th><th>Reason</th><th>Preview</th></tr></thead>
                <tbody>
                  {page.answer_blocks.map((block, index) => (
                    <tr key={`${page.page}-block-${index}`}>
                      <td>{String(block.display_number ?? "—")}</td>
                      <td>{Array.isArray(block.page_numbers) ? (block.page_numbers as Array<unknown>).join(", ") : "—"}</td>
                      <td>{formatPercent(Number(block.confidence ?? 0))}</td>
                      <td>{String(block.extraction_reason ?? "—")}</td>
                      <td>{truncate(String(block.answer_text ?? "—"), 140)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : null}
          {page.average_confidence < 0.5 ? <div className="alert alert-error">Low-confidence OCR. Top-of-page answers may need a clearer scan.</div> : null}
          {page.page === 1 && !/^\s*(?:answer|ans|question|q)?\s*1[\)\].:\-\s]/im.test(page.ocr_text || "") ? <div className="alert alert-info">Question 1 anchor was not detected on page 1. Check the original and selected images.</div> : null}
        </article>
      ))}
      {displayPages.length === 0 && <EmptyState title="No OCR results" detail="Run answer extraction first." />}
    </div>
  );
}

function MappingPage({ answers, assessment, mappingPreview = [] }: { answers: Answer[]; assessment: Assessment | null; mappingPreview?: SubmissionExtraction["answers"] }) {
  const hasPersisted = answers.length > 0;
  return (
    <div className="panel">
      <h3>Answer Mapping</h3>
      <div className="table-wrap">
        <table>
          <thead><tr><th>Question</th><th>Tier</th><th>Confidence</th><th>Pages</th><th>Reason</th><th>Answer</th></tr></thead>
          <tbody>
            {(hasPersisted ? answers : mappingPreview).map((a) => {
              if ("mapping_confidence" in a) {
                return (
                  <tr key={`${a.submission_id}-${a.question_id}`}>
                    <td>Q{a.display_number ?? a.question_number ?? a.question_id}</td>
                    <td>{a.match_tier || "missing"}</td>
                    <td>{formatPercent(a.confidence ?? a.mapping_confidence)}</td>
                    <td>{(a.page_numbers ?? a.page_references ?? []).join(", ") || "n/a"}</td>
                    <td>{a.mapping_reason || "—"}</td>
                    <td>{truncate(a.answer_text || "—", 120)}{a.raw_answer_text && a.raw_answer_text !== a.answer_text ? ` | raw: ${truncate(a.raw_answer_text, 60)}` : ""}</td>
                  </tr>
                );
              }
              const q = assessment?.questions.find((x) => x.id === a.question_id);
              return (<tr key={a.id}><td>Q{q?.number ?? a.question_id}</td><td>{a.match_tier || "missing"}</td><td>{formatPercent(a.confidence)}</td><td>{a.page_numbers?.join(", ") || "n/a"}</td><td>{a.mapping_reason || "—"}</td><td>{truncate(a.answer_text || "—", 120)}{a.raw_answer_text && a.raw_answer_text !== a.answer_text ? ` | raw: ${truncate(a.raw_answer_text, 60)}` : ""}</td></tr>);
            })}
          </tbody>
        </table>
      </div>
      {!hasPersisted && mappingPreview.length === 0 && <EmptyState title="No mappings" detail="Run extraction first." />}
    </div>
  );
}

function GradingDetailPage({ grades, answers, assessment, rubrics }: { grades: Grade[]; answers: Answer[]; assessment: Assessment | null; rubrics: Rubric[] }) {
  return (
    <div className="panel">
      <h3>Grading Detail</h3>
      {grades.map((g) => {
        const q = assessment?.questions.find((x) => x.id === g.question_id);
        const a = answers.find((x) => x.id === g.answer_id);
        const r = rubrics.find((x) => x.question_id === g.question_id);
        return (
          <article className="review-block" key={g.id}>
            <div className="panel-title-row"><h3>Q{q?.number ?? g.question_id}</h3><Badge tone="green">{formatNumber(g.teacher_override_marks ?? g.awarded_marks)} / {formatNumber(g.max_marks)}</Badge></div>
            <p>{q?.text}</p>
            <TextCard title="Student Answer" text={a?.answer_text || "No answer mapped."} />
            <CriterionScores grade={g} rubric={r} />
          </article>
        );
      })}
      {grades.length === 0 && <EmptyState title="No grades" detail="Run grading first." />}
    </div>
  );
}

function PipelineDetailCard({ pipeline }: { pipeline: PipelineRun | null }) {
  if (!pipeline) return <EmptyState title="No pipeline data" detail="Pipeline metadata appears after processing." />;
  return (
    <div className="panel">
      <div className="panel-title-row"><h3>Pipeline Status</h3><Badge tone={pipeline.status === "completed" ? "green" : pipeline.status === "failed" ? "red" : "amber"}>{pipeline.status}</Badge></div>
      <div className="metrics-grid">
        <StatCard label="Total Time" value={formatDuration(pipeline.total_duration_ms)} icon={<FileText size={18} />} />
        <StatCard label="OCR Model" value={pipeline.ocr_model ?? "n/a"} />
        <StatCard label="LLM Model" value={pipeline.llm_model ?? "n/a"} />
        <StatCard label="Confidence" value={formatPercent(pipeline.overall_confidence)} />
      </div>
      {pipeline.error_message && <div className="alert alert-error">{pipeline.error_message}</div>}
      <PipelineLogs pipeline={pipeline} />
    </div>
  );
}

function PipelineLogs({ pipeline }: { pipeline: PipelineRun | null }) {
  const rows = pipeline?.stage_logs ?? [];
  if (!pipeline || rows.length === 0) return <EmptyState title="No logs available" detail="Pipeline logs appear after processing." />;
  return (
    <div className="table-wrap">
      <table>
        <thead><tr><th>Stage</th><th>Status</th><th>Duration</th><th>Model</th><th>Confidence</th></tr></thead>
        <tbody>
          {rows.map((s) => (
            <tr key={s.id}><td>{s.stage}</td><td>{s.status}</td><td>{formatDuration(s.duration_ms)}</td><td>{s.model ?? "n/a"}</td><td>{formatPercent(s.confidence)}</td></tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

/* ================================
   ANALYTICS
   ================================ */
function AnalyticsPage({ data }: { data: Record<string, number | null> }) {
  return (
    <div>
      <PageHeader title="Analytics" />
      <div className="metrics-grid">{Object.entries(data).map(([k, v]) => <StatCard key={k} label={k} value={v ?? "n/a"} />)}</div>
    </div>
  );
}

/* ================================
   FEEDBACK
   ================================ */
function FeedbackPage({ feedback }: { feedback: Array<{ id: number; submission_id: number; comments: string }> }) {
  return (
    <div>
      <PageHeader title="Final Approval History" />
      {feedback.map((f) => <section className="panel" key={f.id}><strong>Submission {f.submission_id}</strong><p>{f.comments || "Approved without comments"}</p></section>)}
      {feedback.length === 0 && <EmptyState title="No approvals yet" detail="Approved submissions will appear here." />}
    </div>
  );
}

/* ================================
   HELPERS
   ================================ */
function average(values: Array<number | null | undefined>) {
  const present = values.filter((v): v is number => v !== null && v !== undefined && Number.isFinite(v));
  return present.length ? present.reduce((s, v) => s + v, 0) / present.length : null;
}
