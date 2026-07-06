export type LanguageCode = "en" | "hi" | "ta" | "mixed";

export type Question = {
  id: number;
  assessment_id: number;
  section_id?: number | null;
  parent_question_id?: number | null;
  number: string;
  text: string;
  marks: number;
  question_type: string;
  options_json?: Record<string, string>;
  correct_option?: string | null;
  case_study?: string | null;
  order_index: number;
};

export type OCRResult = {
  id: number;
  page_number: number;
  text: string;
  confidence: number;
  orientation_degrees: number;
  layout_json: Record<string, unknown>;
  tables_json: Array<Record<string, unknown>>;
};

export type Assessment = {
  id: number;
  assessment_title?: string | null;
  subject?: string | null;
  grade?: string | null;
  source_type?: string;
  board?: string | null;
  class_name?: string | null;
  unit_id?: string | null;
  unit_title?: string | null;
  chapter?: string[];
  total_marks?: number | null;
  instructions?: string | null;
  original_file_path: string;
  original_filename: string;
  status: string;
  extracted_text: string;
  extracted_json: Record<string, unknown>;
  language: LanguageCode;
  detected_language?: LanguageCode | null;
  created_at: string;
  questions: Question[];
  ocr_results: OCRResult[];
};

export type Rubric = {
  id: number;
  question_id: number;
  learning_objective: string;
  keywords: string[];
  expected_concepts: string[];
  marking_criteria: Array<Record<string, unknown>>;
  partial_marking: Array<Record<string, unknown>>;
  model_answer: string;
  total_marks: number;
};

export type Submission = {
  id: number;
  assessment_id: number;
  student_name: string;
  student_identifier?: string | null;
  original_file_path: string;
  original_filename: string;
  status: string;
  extracted_text: string;
  language: LanguageCode;
  detected_language?: LanguageCode | null;
  created_at: string;
  answers?: Answer[];
  grades?: Grade[];
  ocr_results?: OCRResult[];
};

export type Answer = {
  id: number;
  submission_id: number;
  question_id: number;
  display_number?: string | null;
  raw_answer_text: string;
  answer_text: string;
  confidence: number;
  page_numbers: number[];
  match_tier: string;
  mapping_reason: string;
  review_evidence?: {
    anchor?: string;
    page_numbers?: number[];
    primary_page_number?: number | null;
    block_confidence?: number;
    line_range?: number[];
    mapping_method?: string;
    mapping_reason?: string;
    crop_image_url?: string | null;
    crop_image_path?: string | null;
    processed_page_image_url?: string | null;
    processed_page_image_path?: string | null;
    raw_block_text?: string;
    cleaned_block_text?: string;
    cleanup_corrections?: Array<Record<string, unknown>>;
    bounding_box?: number[] | null;
  } | null;
  question?: Question;
};

export type SubmissionExtraction = {
  submission_id: number;
  status: string;
  answers: Array<{
    id: number;
    submission_id: number;
    question_id: number;
    question_number: string;
    display_number?: string;
    question_text: string;
    raw_answer_text?: string;
    answer_text: string;
    confidence?: number;
    mapping_confidence: number;
    page_numbers?: number[];
    page_references: number[];
    match_tier: string;
    mapping_reason: string;
  }>;
};

export type SubmissionOCRExtraction = {
  submission_id: number;
  status: string;
  page_count: number;
  ocr_confidence: number;
  duration_ms: number;
  pages: Array<{
    page: number;
    ocr_text: string;
    cleaned_text?: string;
    text_length: number;
    average_confidence: number;
    preprocessing: string;
    rotation?: number;
    selected_variant?: string | null;
    detected_anchors?: string[];
    original_image_url?: string | null;
    processed_image_url?: string | null;
    original_image_path?: string | null;
    processed_image_path?: string | null;
    variants?: Array<Record<string, unknown>>;
    answer_blocks?: Array<Record<string, unknown>>;
    raw_answer_blocks?: Array<Record<string, unknown>>;
    cleanup_corrections?: Array<Record<string, unknown>>;
    reconstructed_lines?: Array<Record<string, unknown>>;
    layout_blocks?: Array<Record<string, unknown>>;
    layout_page?: Record<string, unknown>;
    projected_raw_text?: string | null;
    projected_cleaned_text?: string | null;
    layout_metrics?: Record<string, unknown>;
    merged_blocks?: Array<Record<string, unknown>>;
    region_runs?: Array<Record<string, unknown>>;
    merge_diagnostics?: Record<string, unknown>;
    region_coverage?: Record<string, unknown>;
    vision_assist_used?: boolean;
    vision_regions?: Array<Record<string, unknown>>;
    vision_merge_diagnostics?: Record<string, unknown>;
    timing_breakdown?: Record<string, unknown>;
    candidate_run_count?: number;
    fallback_used?: boolean;
    diagram_regions?: Array<Record<string, unknown>>;
  }>;
};

export type SubmissionOCRDebug = {
  submission_id: number;
  pages: Array<{
    page: number;
    ocr_text: string;
    cleaned_text?: string;
    text_length: number;
    average_confidence: number;
    preprocessing: string;
    rotation?: number;
    selected_variant?: string | null;
    detected_anchors?: string[];
    original_image_url?: string | null;
    processed_image_url?: string | null;
    original_image_path?: string | null;
    processed_image_path?: string | null;
    variants?: Array<Record<string, unknown>>;
    answer_blocks?: Array<Record<string, unknown>>;
    raw_answer_blocks?: Array<Record<string, unknown>>;
    cleanup_corrections?: Array<Record<string, unknown>>;
    reconstructed_lines?: Array<Record<string, unknown>>;
    layout_blocks?: Array<Record<string, unknown>>;
    layout_page?: Record<string, unknown>;
    projected_raw_text?: string | null;
    projected_cleaned_text?: string | null;
    layout_metrics?: Record<string, unknown>;
    merged_blocks?: Array<Record<string, unknown>>;
    region_runs?: Array<Record<string, unknown>>;
    merge_diagnostics?: Record<string, unknown>;
    region_coverage?: Record<string, unknown>;
    vision_assist_used?: boolean;
    vision_regions?: Array<Record<string, unknown>>;
    vision_merge_diagnostics?: Record<string, unknown>;
  }>;
};

export type OcrLabPageResult = {
  page: number;
  ocr_text: string;
  cleaned_text?: string;
  text_length: number;
  average_confidence: number;
  preprocessing: string;
  rotation?: number;
  selected_variant?: string | null;
  detected_anchors?: string[];
  original_image_url?: string | null;
  processed_image_url?: string | null;
  original_image_path?: string | null;
  processed_image_path?: string | null;
  variants?: Array<Record<string, unknown>>;
  answer_blocks?: Array<Record<string, unknown>>;
  raw_answer_blocks?: Array<Record<string, unknown>>;
  cleanup_corrections?: Array<Record<string, unknown>>;
  merged_anchors?: Array<Record<string, unknown>>;
  repaired_anchors?: Array<Record<string, unknown>>;
  rejected_anchors?: Array<Record<string, unknown>>;
  reconstructed_lines?: Array<Record<string, unknown>>;
  layout_blocks?: Array<Record<string, unknown>>;
  layout_page?: Record<string, unknown>;
  projected_raw_text?: string | null;
  projected_cleaned_text?: string | null;
  layout_metrics?: Record<string, unknown>;
  merged_blocks?: Array<Record<string, unknown>>;
  region_runs?: Array<Record<string, unknown>>;
  merge_diagnostics?: Record<string, unknown>;
  region_coverage?: Record<string, unknown>;
  vision_assist_used?: boolean;
  vision_regions?: Array<Record<string, unknown>>;
  vision_merge_diagnostics?: Record<string, unknown>;
  timing_breakdown?: Record<string, unknown>;
  candidate_run_count?: number;
  fallback_used?: boolean;
  diagram_regions?: Array<Record<string, unknown>>;
  selected_language?: string | null;
  detected_language?: string | null;
  structured_json?: Record<string, unknown>;
  questions?: Array<Record<string, unknown>>;
  answers?: Array<Record<string, unknown>>;
  tables?: Array<Record<string, unknown>>;
  equations?: Array<Record<string, unknown>>;
  chemical_equations?: Array<Record<string, unknown>>;
  scientific_notation?: Array<Record<string, unknown>>;
  diagrams?: Array<Record<string, unknown>>;
  crop_regions?: Array<Record<string, unknown>>;
  ocr_engine?: string | null;
};

export type OcrLabRun = {
  run_id: string;
  filename: string;
  status: string;
  language: LanguageCode;
  detected_language?: LanguageCode | null;
  page_count: number;
  ocr_confidence?: number | null;
  duration_ms: number;
  error?: string | null;
  pages: OcrLabPageResult[];
};

export type OcrLabBatchResult = {
  status: string;
  language: LanguageCode;
  run_count: number;
  success_count: number;
  failure_count: number;
  runs: OcrLabRun[];
};

export type Grade = {
  id: number;
  submission_id: number;
  question_id: number;
  answer_id: number;
  awarded_marks: number;
  max_marks: number;
  criterion_scores: Array<Record<string, unknown>>;
  strengths: string[];
  weaknesses: string[];
  suggestions: string[];
  confidence_score: number;
  teacher_override_marks?: number | null;
  teacher_comments?: string | null;
  approved: boolean;
};

export type LessonPlannerQuestionPreview = {
  question_id: string;
  number: string;
  text: string;
  marks: number;
  question_type: string;
  options: Record<string, string>;
  correct_option?: string | null;
  model_answer: string;
  case_study?: string | null;
};

export type LessonPlannerPreview = {
  metadata: {
    board?: string | null;
    class_name?: string | null;
    unit_id?: string | null;
    unit_title?: string | null;
    chapter: string[];
    assessment_title?: string | null;
    language: LanguageCode;
  };
  sections: Array<{
    name: string;
    title?: string | null;
    question_type?: string | null;
    total_questions: number;
    total_marks: number;
    questions: LessonPlannerQuestionPreview[];
  }>;
  summary: {
    total_questions: number;
    mcqs: number;
    short_answers: number;
    long_answers: number;
    total_marks: number;
  };
};

export type AssessmentBundleQuestionPreview = {
  question_id: string;
  section: string;
  text: string;
  marks: number;
  question_type: string;
  options: Record<string, string>;
  correct_option?: string | null;
  model_answer: string;
  case_study?: string | null;
  learning_outcomes: string[];
  topic_coverage: string[];
  difficulty: string;
  bloom_level: string;
  rubric: {
    marking_criteria?: Array<Record<string, unknown>>;
    expected_concepts?: string[];
    keywords?: string[];
    total_marks?: number;
    [key: string]: unknown;
  };
  order_index: number;
};

export type AssessmentBundlePreview = {
  metadata: Record<string, unknown>;
  sections: Array<{
    name: string;
    title?: string | null;
    question_type?: string | null;
    total_questions: number;
    total_marks: number;
    questions: AssessmentBundleQuestionPreview[];
  }>;
  questions: AssessmentBundleQuestionPreview[];
  answer_key: Array<Record<string, unknown>>;
  rubrics: Array<Record<string, unknown>>;
  general_marking_guidance: string[];
  summary: {
    total_questions: number;
    mcqs: number;
    very_short_answers: number;
    short_answers: number;
    long_answers: number;
    total_marks: number;
    valid: boolean;
  };
  errors: string[];
};

export type PipelineStageLog = {
  id: number;
  stage: string;
  model?: string | null;
  status: string;
  started_at: string;
  finished_at?: string | null;
  duration_ms?: number | null;
  confidence?: number | null;
  metadata_json: Record<string, unknown>;
  error_message?: string | null;
};

export type PipelineRun = {
  id: number;
  submission_id: number;
  assessment_id: number;
  submission_name: string;
  assessment_title: string;
  status: string;
  started_at: string;
  finished_at?: string | null;
  total_duration_ms?: number | null;
  overall_confidence?: number | null;
  ocr_model?: string | null;
  llm_model?: string | null;
  error_message?: string | null;
  ocr_time_ms?: number | null;
  mapping_time_ms?: number | null;
  grading_time_ms?: number | null;
  stage_logs?: PipelineStageLog[];
};

export type PerformanceAnalytics = {
  average_ocr_time_ms?: number | null;
  average_mapping_time_ms?: number | null;
  average_grading_time_ms?: number | null;
  average_pipeline_time_ms?: number | null;
  success_rate?: number | null;
  failure_rate?: number | null;
  ocr_confidence?: number | null;
  mapping_confidence?: number | null;
  grading_confidence?: number | null;
  slowest_submissions: PipelineRun[];
  fastest_submissions: PipelineRun[];
  recent_failures: PipelineRun[];
};

export type LogFileSummary = {
  name: string;
  size_bytes: number;
  modified_at: string;
};

export type LogFileDetail = {
  name: string;
  size_bytes: number;
  modified_at: string;
  content: string;
  download_url: string;
};
