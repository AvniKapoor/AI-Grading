import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  BookOpen,
  Check,
  CheckCircle2,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  ListChecks,
  Pencil,
  Plus,
  RotateCcw,
  Save,
  Search,
  Sparkles,
  Trash2,
} from "lucide-react";
import { api } from "../services/api";
import type { Assessment, Rubric } from "../types";
import {
  Badge,
  EmptyState,
  PageHeader,
  cloneRubric,
  criteriaToRows,
  difficultyLabel,
  formatMarks,
  formatNumber,
  makeId,
  rowsToCriteria,
  rubricStatus,
} from "../components/shared";
import type { CriteriaRow } from "../components/shared";

type RubricFilter = "all" | "reviewed" | "needs-review" | "not-generated";

type RubricReviewProps = {
  assessment: Assessment;
  rubrics: Rubric[];
  setRubrics: (rubrics: Rubric[]) => void;
  request: { busy: boolean; error: string; run: <T>(fn: () => Promise<T>) => Promise<T | undefined> };
};

export function RubricReview({ assessment, rubrics, setRubrics, request }: RubricReviewProps) {
  const [index, setIndex] = useState(0);
  const [draft, setDraft] = useState<Rubric | null>(null);
  const [searchQuery, setSearchQuery] = useState("");
  const [filter, setFilter] = useState<RubricFilter>("all");
  const [expandedSection, setExpandedSection] = useState<string>("rubric");
  const [lastSaved, setLastSaved] = useState<string | null>(null);
  const [hasUnsaved, setHasUnsaved] = useState(false);
  const [rightDrawerOpen, setRightDrawerOpen] = useState(false);
  const autoSaveRef = useRef<ReturnType<typeof setInterval> | null>(null);

  const questions = useMemo(() => [...assessment.questions].sort((a, b) => a.order_index - b.order_index), [assessment.questions]);

  const filteredQuestions = useMemo(() => {
    return questions.filter((q) => {
      if (searchQuery && !q.text.toLowerCase().includes(searchQuery.toLowerCase()) && !q.number.toLowerCase().includes(searchQuery.toLowerCase())) return false;
      const rub = rubrics.find((r) => r.question_id === q.id);
      const status = rubricStatus(q, rub);
      if (filter === "reviewed" && status !== "Reviewed") return false;
      if (filter === "needs-review" && status !== "Needs Review") return false;
      if (filter === "not-generated" && status !== "Not Generated") return false;
      return true;
    });
  }, [questions, rubrics, searchQuery, filter]);

  const safeIndex = Math.min(index, Math.max(filteredQuestions.length - 1, 0));
  const currentQuestion = filteredQuestions[safeIndex];
  const currentRubric = rubrics.find((r) => r.question_id === currentQuestion?.id) ?? null;
  const rows = useMemo(() => criteriaToRows(draft?.marking_criteria ?? []), [draft]);
  const allocated = rows.reduce((sum, r) => sum + Number(r.marks || 0), 0);
  const expectedMarks = currentQuestion?.marks ?? draft?.total_marks ?? 0;
  const marksMatch = Math.abs(allocated - expectedMarks) < 0.001;

  const progress = useMemo(() => {
    return questions.reduce(
      (acc, q) => {
        const status = rubricStatus(q, rubrics.find((r) => r.question_id === q.id));
        if (status === "Reviewed") acc.reviewed++;
        else if (status === "Needs Review") acc.needsReview++;
        else acc.notGenerated++;
        return acc;
      },
      { reviewed: 0, needsReview: 0, notGenerated: 0 },
    );
  }, [questions, rubrics]);

  useEffect(() => {
    setDraft(currentRubric ? cloneRubric(currentRubric) : null);
    setHasUnsaved(false);
  }, [currentRubric?.id, currentQuestion?.id]);

  // Auto-save
  useEffect(() => {
    if (autoSaveRef.current) clearInterval(autoSaveRef.current);
    autoSaveRef.current = setInterval(async () => {
      if (hasUnsaved && draft && currentQuestion) await doSave(false);
    }, 10000);
    return () => { if (autoSaveRef.current) clearInterval(autoSaveRef.current); };
  }, [hasUnsaved, draft, currentQuestion]);

  // Keyboard shortcuts
  useEffect(() => {
    function handleKey(e: KeyboardEvent) {
      const tag = (e.target as HTMLElement).tagName;
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
      if (e.key === "ArrowLeft") { e.preventDefault(); setIndex((v) => Math.max(0, v - 1)); }
      if (e.key === "ArrowRight") { e.preventDefault(); setIndex((v) => Math.min(filteredQuestions.length - 1, v + 1)); }
      if ((e.ctrlKey || e.metaKey) && e.key === "s") { e.preventDefault(); doSave(false); }
      if ((e.ctrlKey || e.metaKey) && e.shiftKey && e.key === "S") { e.preventDefault(); generate(); }
    }
    window.addEventListener("keydown", handleKey);
    return () => window.removeEventListener("keydown", handleKey);
  }, [draft, currentQuestion, filteredQuestions.length]);

  async function generate() {
    const result = await request.run(() => api.generateRubrics(assessment.id));
    if (result) setRubrics(result.rubrics);
  }

  const doSave = useCallback(async (goNext: boolean) => {
    if (!draft || !currentQuestion) return;
    const payload = { ...draft, marking_criteria: rowsToCriteria(rows), total_marks: currentQuestion.marks };
    const saved = await request.run(() => api.updateRubric(draft.id, payload));
    if (saved) {
      setRubrics(rubrics.map((r) => r.id === saved.id ? saved : r));
      setDraft(saved);
      setLastSaved(new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }));
      setHasUnsaved(false);
      if (goNext) setIndex((v) => Math.min(v + 1, filteredQuestions.length - 1));
    }
  }, [draft, currentQuestion, rows, rubrics, filteredQuestions.length]);

  function updateDraft(partial: Partial<Rubric>) {
    if (!draft) return;
    setDraft({ ...draft, ...partial });
    setHasUnsaved(true);
  }

  function setRows(next: CriteriaRow[]) {
    updateDraft({ marking_criteria: rowsToCriteria(next) });
  }

  if (questions.length === 0) return <EmptyState title="No questions available" detail="Review questions before generating rubrics." />;

  if (!currentQuestion) {
    return (
      <div>
        <PageHeader title="Teacher Rubric Review" subtitle={assessment.assessment_title ?? assessment.original_filename}
          actions={<button className="btn" onClick={generate}><Sparkles size={16} /> Generate with AI</button>} />
        {renderStatusBar()}
        <EmptyState title="No questions match filter" detail="Try changing filter or search." />
      </div>
    );
  }

  function renderStatusBar() {
    return (
      <div className="status-bar">
        <div className="status-bar-progress">
          <strong>Rubrics Progress</strong>
          <div className="progress-bar">
            <span className="progress-bar-fill" style={{ width: `${(progress.reviewed / Math.max(questions.length, 1)) * 100}%` }} />
          </div>
          <small>{progress.reviewed} / {questions.length} ({Math.round((progress.reviewed / Math.max(questions.length, 1)) * 100)}%)</small>
        </div>
        <div className="status-counts">
          {([
            ["green", progress.reviewed, "Reviewed"],
            ["amber", progress.needsReview, "Needs Review"],
            ["gray", progress.notGenerated, "Not Generated"],
          ] as const).map(([tone, val, label]) => (
            <div className="status-count-item" key={label}>
              <Badge tone={tone}>{val}</Badge>
              <span>{label}</span>
            </div>
          ))}
        </div>
      </div>
    );
  }

  return (
    <div>
      <PageHeader title="Teacher Rubric Review" subtitle={assessment.assessment_title ?? assessment.original_filename}
        actions={
          <div className="btn-group">
            <button className="btn btn-outline" onClick={generate}><Sparkles size={16} /> Regenerate with AI</button>
            <button className="btn btn-outline" disabled={!currentRubric} onClick={() => currentRubric && setDraft(cloneRubric(currentRubric))}>
              <RotateCcw size={16} /> Reset to AI Version
            </button>
          </div>
        }
      />

      {renderStatusBar()}

      <div className="save-indicator">
        <span className={`save-dot ${hasUnsaved ? "unsaved" : "saved"}`} />
        {hasUnsaved ? "Unsaved changes" : lastSaved ? `Saved ${lastSaved}` : "All changes saved"}
      </div>

      {/* Three-column layout */}
      <div className="review-three-col">
        {/* LEFT: Navigation */}
        <div className="review-left-panel">
          <div className="card">
            <div className="card-body compact">
              <div className="search-box review-left-search">
                <Search size={15} />
                <input placeholder="Search questions..." value={searchQuery} onChange={(e) => { setSearchQuery(e.target.value); setIndex(0); }} />
              </div>

              <div className="review-filters">
                {(["all", "reviewed", "needs-review", "not-generated"] as RubricFilter[]).map((f) => (
                  <button key={f} className={`review-filter-btn ${filter === f ? "active" : ""}`} onClick={() => { setFilter(f); setIndex(0); }}>
                    {f === "all" ? "All" : f === "reviewed" ? "Reviewed" : f === "needs-review" ? "Needs Review" : "Not Generated"}
                  </button>
                ))}
              </div>

              <div className="question-nav-list">
                {filteredQuestions.map((q, i) => {
                  const rub = rubrics.find((r) => r.question_id === q.id);
                  const status = rubricStatus(q, rub);
                  return (
                    <button key={q.id} className={`question-nav-item ${i === safeIndex ? "active" : ""}`} onClick={() => setIndex(i)}>
                      <span className="q-number">Q{q.number}</span>
                      <span className="q-marks">{formatMarks(q.marks)}</span>
                      <span className="q-type">{q.question_type}</span>
                      <span className="q-status">
                        <Badge tone={status === "Reviewed" ? "green" : status === "Needs Review" ? "amber" : "gray"}>
                          {status === "Reviewed" ? "✓" : status === "Needs Review" ? "!" : "—"}
                        </Badge>
                      </span>
                    </button>
                  );
                })}
                {filteredQuestions.length === 0 && (
                  <div className="muted" style={{ padding: 16, textAlign: "center", fontSize: 13 }}>No questions match filter.</div>
                )}
              </div>
            </div>
          </div>
        </div>

        {/* CENTER: Main Review */}
        <div className="review-center">
          <div className="review-toolbar">
            <button className="btn btn-outline btn-sm" disabled={safeIndex === 0} onClick={() => setIndex(safeIndex - 1)}>
              <ChevronLeft size={16} /> Previous
            </button>
            <span className="review-toolbar-center">Question {safeIndex + 1} <small>of {filteredQuestions.length}</small></span>
            <button className="btn btn-outline btn-sm" disabled={safeIndex >= filteredQuestions.length - 1} onClick={() => setIndex(safeIndex + 1)}>
              Next <ChevronRight size={16} />
            </button>
          </div>

          <div className="question-info-bar">
            <span className="question-info-tag">Q{currentQuestion.number}</span>
            <span className="question-info-tag">{formatMarks(currentQuestion.marks)}</span>
            <span className="question-info-tag">{currentQuestion.question_type}</span>
            <span className="question-info-tag">{difficultyLabel(currentQuestion.marks)}</span>
            <span className="question-info-tag">{currentRubric ? (marksMatch ? "✓ Valid" : "⚠ Needs Adjustment") : "Not Generated"}</span>
          </div>

          <div className="card">
            <div className="card-body">
              <p style={{ lineHeight: 1.7, whiteSpace: "pre-wrap" }}>{currentQuestion.text}</p>
              {currentQuestion.case_study && (
                <div className="case-study-box">
                  <strong className="label">Case Study</strong>
                  <p>{currentQuestion.case_study}</p>
                </div>
              )}
            </div>
          </div>

          {!draft ? (
            <div className="card">
              <div className="card-body" style={{ textAlign: "center", padding: 32 }}>
                <Sparkles size={32} className="muted-icon" />
                <strong>No rubric generated</strong>
                <p className="muted" style={{ marginTop: 4 }}>Generate rubrics with AI first.</p>
                <button className="btn" onClick={generate} style={{ marginTop: 12 }}><Sparkles size={16} /> Generate Rubrics</button>
              </div>
            </div>
          ) : (
            <>
              {/* Collapsible: Learning Objectives */}
              <CollapsibleSection title="Learning Objectives" icon={<CheckCircle2 size={16} />} isOpen={expandedSection === "learning-objectives"} onToggle={() => setExpandedSection(expandedSection === "learning-objectives" ? "" : "learning-objectives")}>
                <textarea className="textarea" value={draft.learning_objective} onChange={(e) => updateDraft({ learning_objective: e.target.value })} placeholder="Enter learning objectives..." rows={4} />
              </CollapsibleSection>

              {/* Collapsible: Model Answer */}
              <CollapsibleSection title="Model Answer" icon={<BookOpen size={16} />} isOpen={expandedSection === "model-answer"} onToggle={() => setExpandedSection(expandedSection === "model-answer" ? "" : "model-answer")}>
                <textarea className="textarea" value={draft.model_answer} onChange={(e) => updateDraft({ model_answer: e.target.value })} placeholder="Enter model answer..." rows={6} />
              </CollapsibleSection>

              {/* Collapsible: Rubric */}
              <CollapsibleSection title="Marking Criteria" icon={<ListChecks size={16} />} isOpen={expandedSection === "rubric"} onToggle={() => setExpandedSection(expandedSection === "rubric" ? "" : "rubric")}>
                <div className="rubric-editor">
                  <div className="rubric-editor-header">
                    <span>Criterion</span><span>Description</span><span>Marks</span><span />
                  </div>
                  {rows.map((row) => (
                    <div className="rubric-editor-row" key={row.id}>
                      <input value={row.criterion} onChange={(e) => setRows(rows.map((r) => r.id === row.id ? { ...r, criterion: e.target.value } : r))} placeholder="Criterion name" />
                      <input value={row.description} onChange={(e) => setRows(rows.map((r) => r.id === row.id ? { ...r, description: e.target.value } : r))} placeholder="What to look for" />
                      <input type="number" min={0} step={0.5} value={row.marks} onChange={(e) => setRows(rows.map((r) => r.id === row.id ? { ...r, marks: Number(e.target.value) } : r))} />
                      <div className="rubric-actions">
                        <button className="btn-icon-sm" title="Delete" onClick={() => setRows(rows.filter((r) => r.id !== row.id))}><Trash2 size={14} /></button>
                      </div>
                    </div>
                  ))}
                  {rows.length === 0 && <div className="muted" style={{ textAlign: "center", padding: 16 }}>No marking criteria yet.</div>}
                  <button className="rubric-add-btn" onClick={() => setRows([...rows, { id: makeId(), criterion: "", description: "", marks: 1 }])}>
                    <Plus size={14} /> Add Criterion
                  </button>
                </div>

                <div className="validation-badge-row">
                  <div className="fact"><span>Question Marks</span><strong>{expectedMarks}</strong></div>
                  <div className="fact"><span>Rubric Total</span><strong>{formatNumber(allocated)}</strong></div>
                  <Badge tone={marksMatch ? "green" : "red"}>
                    {marksMatch ? `✓ Valid (${formatNumber(allocated)} = ${formatNumber(expectedMarks)})` : `✗ Incorrect (${formatNumber(allocated)} ≠ ${formatNumber(expectedMarks)})`}
                  </Badge>
                </div>
              </CollapsibleSection>

              {/* Collapsible: Notes */}
              <CollapsibleSection title="Teacher Notes" icon={<Pencil size={16} />} isOpen={expandedSection === "notes"} onToggle={() => setExpandedSection(expandedSection === "notes" ? "" : "notes")}>
                <textarea className="textarea" placeholder="Add private notes..." rows={3} />
              </CollapsibleSection>

              <div className="bottom-actions" style={{ padding: "4px 0" }}>
                <button className="btn btn-outline" onClick={() => doSave(false)}><Save size={16} /> Save</button>
                <button className="btn" onClick={() => doSave(true)}><Check size={16} /> Save and Next</button>
              </div>
            </>
          )}
        </div>

        {/* RIGHT: Metadata */}
        <div className="review-right-panel">
          <div className="card">
            <div className="card-header"><h3>Question Details</h3></div>
            <div className="meta-list">
              <MetaRow label="AI Confidence" value={draft ? `${Math.min(100, Math.round((rows.filter((r) => r.description.trim()).length / Math.max(rows.length, 1)) * 100))}%` : "N/A"} />
              <MetaRow label="Difficulty" value={difficultyLabel(expectedMarks)} />
              <MetaRow label="Type" value={currentQuestion.question_type} />
              <MetaRow label="Chapter" value={(assessment.chapter ?? []).join(", ") || "—"} />
              <MetaRow label="Status" value={
                <Badge tone={currentRubric ? (marksMatch ? "green" : "amber") : "gray"}>
                  {currentRubric ? (marksMatch ? "Reviewed" : "Needs Review") : "Not Generated"}
                </Badge>
              } />
            </div>
          </div>

          <div className="card">
            <div className="right-panel-actions">
              {draft ? (
                <>
                  <button className="btn" onClick={() => doSave(false)}><Save size={16} /> Save</button>
                  <button className="btn" onClick={() => doSave(true)}><Check size={16} /> Save & Next</button>
                  <button className="btn btn-outline" disabled={safeIndex === 0} onClick={() => setIndex(safeIndex - 1)}><ChevronLeft size={16} /> Previous</button>
                  <button className="btn btn-outline" disabled={safeIndex >= filteredQuestions.length - 1} onClick={() => setIndex(safeIndex + 1)}>Next <ChevronRight size={16} /></button>
                  <button className="btn btn-outline" onClick={generate}><Sparkles size={16} /> Regenerate AI</button>
                  <button className="btn btn-outline" disabled={!currentRubric} onClick={() => currentRubric && setDraft(cloneRubric(currentRubric))}>
                    <RotateCcw size={16} /> Reset
                  </button>
                </>
              ) : (
                <button className="btn" onClick={generate}><Sparkles size={16} /> Generate</button>
              )}
            </div>
            <div className="shortcuts-hint">
              <span><kbd>←</kbd> <kbd>→</kbd> Navigate</span>
              <span><kbd>⌘S</kbd> Save</span>
              <span><kbd>⇧⌘R</kbd> Regenerate</span>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}

function CollapsibleSection({ title, icon, isOpen, onToggle, children }: { title: string; icon: React.ReactNode; isOpen: boolean; onToggle: () => void; children: React.ReactNode }) {
  return (
    <div className={`collapsible-section ${isOpen ? "active" : ""}`}>
      <div className="collapsible-header" onClick={onToggle}>
        <h3>{icon} {title}</h3>
        <ChevronDown size={16} className={`chevron ${isOpen ? "open" : ""}`} />
      </div>
      {isOpen && <div className="collapsible-body">{children}</div>}
    </div>
  );
}

function MetaRow({ label, value }: { label: string; value: React.ReactNode }) {
  return (
    <div className="meta-row">
      <span className="meta-label">{label}</span>
      <span className="meta-value">{value}</span>
    </div>
  );
}