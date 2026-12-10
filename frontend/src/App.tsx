import { lazy, Suspense, useEffect, useMemo, useState } from "react";
import {
  Pulse,
  ArrowDown,
  ArrowRight,
  ArrowUpRight,
  ArrowClockwise,
  Atom,
  BookOpen,
  ChartLine,
  ChartBar,
  CheckCircle,
  CircleNotch,
  Database,
  Download,
  Eye,
  Flask,
  FolderOpen,
  Gear,
  GraduationCap,
  Heartbeat,
  Images,
  Info,
  StackSimple,
  Link,
  Microscope,
  Play,
  ShieldCheck,
  SlidersHorizontal,
  Stack,
  Terminal,
  Warning,
  Waveform,
  X,
} from "@phosphor-icons/react";
import Chart from "./Chart";
import DetectionView from "./DetectionView";
import { api, downloadJSON, number } from "./api";
const VolumeViewer = lazy(() => import("./VolumeViewer"));
const nav = [
  { id: "overview", label: "Research overview", icon: Flask },
  { id: "classical", label: "Classical machine learning", icon: ChartLine },
  { id: "mammography", label: "Mammography", icon: Images },
  { id: "ultrasound", label: "Ultrasound", icon: Waveform },
  { id: "pathology", label: "Histopathology laboratory", icon: Microscope },
  { id: "mri", label: "MRI & 3D visualization", icon: StackSimple },
  { id: "fusion", label: "Multimodal intelligence", icon: Atom },
  { id: "training", label: "Model training", icon: SlidersHorizontal },
  { id: "explain", label: "Explainable AI", icon: Eye },
  { id: "evaluation", label: "Scientific evaluation", icon: ChartBar },
];
const titles: Record<string, [string, string]> = {
  overview: [
    "Research overview",
    "A clear view of your data, experiments, and evidence.",
  ],
  classical: [
    "Classical machine learning",
    "Interpretable baselines on fine-needle aspirate measurements.",
  ],
  mammography: [
    "Mammography analysis",
    "Lesion classification, localization, and multi-view research.",
  ],
  ultrasound: [
    "Ultrasound analysis",
    "Inspect public BUSI samples and measured model outputs.",
  ],
  pathology: [
    "Histopathology laboratory",
    "Patient-grouped tissue and magnification experiments.",
  ],
  mri: [
    "MRI & 3D visualization",
    "Explore spatial data with explicit geometry and provenance.",
  ],
  fusion: [
    "Multimodal intelligence",
    "Paired imaging and clinical data, from the same patient.",
  ],
  training: [
    "Model training",
    "Run local experiments and inspect real learning curves.",
  ],
  explain: [
    "Explainable AI",
    "Inspect model attributions, uncertainty, and their limitations.",
  ],
  evaluation: [
    "Scientific evaluation",
    "Measured performance, calibration, and validation boundaries.",
  ],
};
function Pill({
  children,
  tone = "",
}: {
  children: React.ReactNode;
  tone?: string;
}) {
  return (
    <span className={"pill " + tone}>
      <span className="status-dot" />
      {children}
    </span>
  );
}
function Panel({
  title,
  subtitle,
  action,
  children,
  className = "",
}: {
  title: string;
  subtitle?: string;
  action?: React.ReactNode;
  children: React.ReactNode;
  className?: string;
}) {
  return (
    <section className={"panel " + className}>
      <div className="panel-heading">
        <div>
          <h2>{title}</h2>
          {subtitle && <p>{subtitle}</p>}
        </div>
        {action}
      </div>
      {children}
    </section>
  );
}
function Empty({
  title,
  detail,
  command,
}: {
  title: string;
  detail: string;
  command?: string;
}) {
  return (
    <div className="empty">
      <FolderOpen size={32} />
      <h3>{title}</h3>
      <p>{detail}</p>
      {command && <code>{command}</code>}
    </div>
  );
}
function App() {
  const [page, setPage] = useState(location.hash.slice(1) || "overview");
  const [data, setData] = useState<any>(null);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const [notice, setNotice] = useState("");
  async function refresh() {
    setBusy(true);
    try {
      const [health, datasets, models, experiments, samples, jobs] =
        await Promise.all(
          [
            "health",
            "datasets",
            "models",
            "experiments",
            "research-samples",
            "jobs",
          ].map((p) => api(p)),
        );
      setData({ health, datasets, models, experiments, samples, jobs });
      setError("");
    } catch (e) {
      setError(String(e));
    } finally {
      setBusy(false);
    }
  }
  useEffect(() => {
    refresh();
    const timer = setInterval(refresh, 15000);
    const onHash = () => {
      const target = location.hash.slice(1) || "overview";
      if (nav.some((item) => item.id === target)) setPage(target);
    };
    window.addEventListener("hashchange", onHash);
    return () => {
      clearInterval(timer);
      window.removeEventListener("hashchange", onHash);
    };
  }, []);
  function go(id: string) {
    location.hash = id;
    setPage(id);
    window.scrollTo(0, 0);
  }
  const info = titles[page] || titles.overview;
  return (
    <div className="shell">
      <a href="#content" className="skip">
        Skip to content
      </a>
      <aside className="sidebar">
        <a className="brand" href="#overview" onClick={() => go("overview")}>
          <span className="brand-mark">
            <Heartbeat size={25} weight="bold" />
          </span>
          <span>
            BreastCancer<span className="brand-ai"> AI</span>
            <small>RESEARCH WORKSPACE</small>
          </span>
        </a>
        <div className="workspace-switch">
          <div className="workspace-icon">
            <Flask size={17} />
          </div>
          <span>
            Local laboratory<small>Personal workspace</small>
          </span>
          <Pill tone="mint">Local</Pill>
        </div>
        <p className="nav-group">WORKSPACE</p>
        <nav aria-label="Research modules">
          {nav.map((item, i) => (
            <div key={item.id}>
              {i === 2 && <p className="nav-group">IMAGING LABORATORIES</p>}
              {i === 7 && <p className="nav-group">EXPERIMENTS & EVIDENCE</p>}
              <button
                aria-label={item.label}
                onClick={() => go(item.id)}
                className={"nav-item " + (page === item.id ? "selected" : "")}
                aria-current={page === item.id ? "page" : undefined}
              >
                <item.icon
                  size={19}
                  weight={page === item.id ? "fill" : "regular"}
                />
                <span>{item.label}</span>
                {page === item.id && <span className="nav-active" />}
              </button>
            </div>
          ))}
        </nav>
        <div className="sidebar-bottom">
          <div className="research-seal">
            <ShieldCheck size={20} />
            <div>
              Research comes first
              <small>Evidence. Provenance. Reproducibility.</small>
            </div>
          </div>
          <a href="http://127.0.0.1:8018/docs" target="_blank" rel="noreferrer">
            <BookOpen size={17} />
            API documentation
            <ArrowUpRight size={14} />
          </a>
          <div className="profile">
            <span className="avatar">RL</span>
            <div>
              Research laboratory<small>Local processing enabled</small>
            </div>
            <Gear size={17} />
          </div>
        </div>
      </aside>
      <div className="main-wrap">
        <header className="topbar">
          <div className="breadcrumbs">
            <Flask size={17} />
            <span>Workspace</span>
            <span>/</span>
            <strong>{info[0]}</strong>
          </div>
          <div className="topbar-right">
            <Pill tone={data ? "mint" : "amber"}>
              {data
                ? data.health.device.toUpperCase() + " connected"
                : "Connecting"}
            </Pill>
            <span className="version">v0.1.0</span>
            <button
              className="icon-button"
              onClick={refresh}
              aria-label="Refresh research data"
            >
              <ArrowClockwise size={18} className={busy ? "spin" : ""} />
            </button>
          </div>
        </header>
        <main id="content">
          <div className="page-heading">
            <div>
              <h1>{info[0]}</h1>
              <p>{info[1]}</p>
            </div>
            <div className="heading-actions">
              <button
                className="button secondary"
                disabled={!data}
                onClick={() =>
                  downloadJSON("breastcancer-ai-results.json", data)
                }
              >
                <Download size={16} />
                Export results
              </button>
              <button className="button primary" onClick={() => go("training")}>
                <Play size={15} weight="fill" />
                Run experiment
              </button>
            </div>
          </div>
          <div className="research-banner">
            <ShieldCheck size={16} />
            <span>
              FOR RESEARCH AND EDUCATIONAL USE ONLY — NOT FOR CLINICAL
              DIAGNOSIS.
            </span>
            <span className="banner-detail">
              Public research data · Local processing
            </span>
          </div>
          {error && (
            <div role="alert" className="error">
              <Warning size={19} />
              <span>{error}. Start the local API, then retry.</span>
              <button onClick={refresh}>Retry</button>
            </div>
          )}
          {notice && (
            <div role="status" className="notice">
              {notice}
              <button
                aria-label="Dismiss notification"
                onClick={() => setNotice("")}
              >
                <X size={16} />
              </button>
            </div>
          )}
          {!data ? (
            <div className="loading">
              <CircleNotch className="spin" size={28} />
              <p>Connecting to your local research service…</p>
            </div>
          ) : (
            <>
              {page === "overview" && <Overview data={data} go={go} />}
              {page === "classical" && <Classical data={data} />}
              {["ultrasound", "mammography", "pathology"].includes(page) && (
                <ImagingLab data={data} modality={page} />
              )}
              {page === "mri" && <MRI data={data} />}
              {page === "fusion" && <Fusion data={data} />}
              {page === "training" && (
                <Training data={data} refresh={refresh} notify={setNotice} />
              )}
              {page === "explain" && <Explain data={data} />}
              {page === "evaluation" && <Evaluation data={data} />}
            </>
          )}
          <footer>
            <span>
              <GraduationCap size={15} />
              BreastCancer AI · Open research workbench
            </span>
            <span>
              No clinical validation · No uploaded patient data retained
            </span>
          </footer>
        </main>
      </div>
    </div>
  );
}
function Overview({ data, go }: { data: any; go: (id: string) => void }) {
  const complete = data.experiments.filter(
    (e: any) => e.status === "completed",
  );
  const available = data.datasets.filter((d: any) => d.actual_samples > 0);
  const representative =
    data.samples.find((s: any) => s.class_name === "malignant") ||
    data.samples[0];
  return (
    <>
      <div className="overview-strip">
        <div>
          <Database size={20} />
          <strong>
            {available.length}
            <span>/ {data.datasets.length}</span>
          </strong>
          <p>
            Datasets available<small>Verified local acquisitions</small>
          </p>
        </div>
        <div>
          <Stack size={20} />
          <strong>{data.models.length}</strong>
          <p>
            Trained models<small>Saved, inspectable artifacts</small>
          </p>
        </div>
        <div>
          <Flask size={20} />
          <strong>{complete.length}</strong>
          <p>
            Completed experiments<small>Reproducible run records</small>
          </p>
        </div>
        <div>
          <ShieldCheck size={20} />
          <strong>Local</strong>
          <p>
            Processing environment
            <small>
              {data.health.device.toUpperCase()} ·{" "}
              {number(data.health.memory.rss_mb, 0)} MB process memory
            </small>
          </p>
        </div>
      </div>
      <div className="overview-grid">
        <Panel
          title="Your research, grounded in data"
          subtitle="Dataset coverage"
          action={
            <span className="muted small">
              {available.length} ready to explore
            </span>
          }
          className="dataset-panel"
        >
          <div className="dataset-table">
            <div className="dataset-row table-label">
              <span>DATASET</span>
              <span>MODALITY</span>
              <span>LOCAL SAMPLES</span>
              <span>STATUS</span>
            </div>
            {data.datasets.map((d: any) => (
              <div className="dataset-row" key={d.id}>
                <div className="dataset-title">
                  <span
                    className={
                      "dataset-symbol " + (d.actual_samples ? "ready" : "")
                    }
                  >
                    <Database size={16} />
                  </span>
                  <a href={d.url} target="_blank" rel="noreferrer">
                    {d.name}
                    <ArrowUpRight size={12} />
                  </a>
                </div>
                <span className="muted">
                  {d.modalities.replace(";", " + ")}
                </span>
                <span className="numeric">{d.actual_samples || "—"}</span>
                <Pill tone={d.actual_samples ? "mint" : "neutral"}>
                  {d.actual_samples
                    ? "Available"
                    : d.access === "credentialed"
                      ? "Access required"
                      : "Not acquired"}
                </Pill>
              </div>
            ))}
          </div>
          <div className="panel-note">
            <Info size={15} />
            Counts reflect local files, not the full source collections.
          </div>
        </Panel>
        <Panel
          title="Public sample explorer"
          subtitle="BUSI · Ultrasound"
          action={<Pill tone="amber">Research sample</Pill>}
          className="sample-panel"
        >
          {representative ? (
            <>
              <div className="sample-preview">
                <img
                  src={representative.image_url}
                  alt="Public BUSI ultrasound research sample"
                />
                <div className="image-corner">
                  BUSI / {representative.sample_id}
                </div>
                <span className="image-scale">
                  Source image · No inferred dimensions
                </span>
              </div>
              <div className="sample-meta">
                <span>
                  Source annotation
                  <strong className="capitalize">
                    {representative.class_name}
                  </strong>
                </span>
                <span>
                  Patient identifiers<strong>Unavailable</strong>
                </span>
              </div>
              <button className="text-button" onClick={() => go("ultrasound")}>
                Open ultrasound laboratory
                <ArrowRight size={16} />
              </button>
            </>
          ) : (
            <Empty
              title="No approved samples yet"
              detail="Acquire a small public dataset subset to inspect source images."
            />
          )}
        </Panel>
      </div>
      <Panel
        title="Experiment ledger"
        subtitle="Real training runs. Explicit validation boundaries."
        action={
          <button className="text-button" onClick={() => go("evaluation")}>
            Scientific evaluation
            <ArrowUpRight size={16} />
          </button>
        }
      >
        <Leaderboard models={data.models.slice(0, 7)} />
      </Panel>
      <div className="bottom-grid">
        <Panel
          title="From source to evidence"
          subtitle="The reproducible research workflow"
        >
          <div className="workflow">
            {[
              {
                icon: Database,
                title: "Acquire",
                text: "Source terms & checksums",
              },
              {
                icon: ShieldCheck,
                title: "Audit & split",
                text: "Patients & duplicate groups",
              },
              {
                icon: Pulse,
                title: "Train & calibrate",
                text: "Validation-only selection",
              },
              {
                icon: ChartLine,
                title: "Evaluate",
                text: "Held-out measurements",
              },
            ].map((s, i) => (
              <div key={s.title}>
                <span className="workflow-icon">
                  <s.icon size={21} />
                </span>
                <h3>{s.title}</h3>
                <p>{s.text}</p>
                {i < 3 && <ArrowRight className="workflow-arrow" size={16} />}
              </div>
            ))}
          </div>
        </Panel>
        <Panel title="Know the boundaries" className="boundaries">
          <p>
            Imaging subset runs are development experiments. They do not
            establish clinical performance.
          </p>
          <a href="#evaluation" onClick={() => go("evaluation")}>
            Review validation limitations
            <ArrowUpRight size={15} />
          </a>
        </Panel>
      </div>
    </>
  );
}
function Leaderboard({
  models,
  onSelect,
  selected,
}: {
  models: any[];
  onSelect?: (m: any) => void;
  selected?: string;
}) {
  const [sort, setSort] = useState("name");
  const sorted = useMemo(
    () =>
      [...models].sort((a, b) =>
        sort === "name"
          ? a.name.localeCompare(b.name)
          : (b.metrics[sort] ?? -1) - (a.metrics[sort] ?? -1),
      ),
    [models, sort],
  );
  return (
    <div className="table-scroll">
      <table>
        <thead>
          <tr>
            {[
              ["name", "MODEL / ARCHITECTURE"],
              ["dataset", "DATASET"],
              ["roc_auc", "ROC-AUC"],
              ["balanced_accuracy", "BAL. ACCURACY"],
              ["f1", "F1 SCORE"],
              ["dice", "FG DICE"],
            ].map(([key, label]) => (
              <th key={key}>
                <button onClick={() => setSort(key)}>
                  {label}
                  {sort === key && <ArrowDown size={11} />}
                </button>
              </th>
            ))}
            <th>ARTIFACT</th>
          </tr>
        </thead>
        <tbody>
          {sorted.map((m: any) => (
            <tr
              key={m.id}
              className={selected === m.id ? "chosen" : ""}
              onClick={() => onSelect?.(m)}
            >
              <td>
                {onSelect ? (
                  <button className="model-name" onClick={() => onSelect(m)}>
                    <span className="model-icon">
                      <Stack size={15} />
                    </span>
                    {m.name}
                  </button>
                ) : (
                  <span className="model-name">
                    <span className="model-icon">
                      <Stack size={15} />
                    </span>
                    {m.name}
                  </span>
                )}
                <small className="model-family">
                  {m.family} · {m.task}
                </small>
              </td>
              <td className="muted">
                {m.dataset === "wisconsin"
                  ? "Wisconsin"
                  : m.dataset.toUpperCase()}
              </td>
              <td className="numeric">{number(m.metrics.roc_auc)}</td>
              <td className="numeric">{number(m.metrics.balanced_accuracy)}</td>
              <td className="numeric">{number(m.metrics.f1)}</td>
              <td className="numeric">
                {number(m.metrics.foreground_dice ?? m.metrics.dice)}
              </td>
              <td>
                <Pill tone="mint">Saved</Pill>
              </td>
            </tr>
          ))}
        </tbody>
      </table>
      {!models.length && (
        <Empty
          title="No completed training runs"
          detail="Run an experiment to create a measured comparison."
        />
      )}
    </div>
  );
}
function Classical({ data }: { data: any }) {
  const models = data.models.filter((m: any) => m.dataset === "wisconsin");
  const [selection, select] = useState("");
  const model = models.find((m: any) => m.id === selection) || models[0];
  const [samples, setSamples] = useState<any>(null);
  const [sample, setSample] = useState(0);
  const [output, setOutput] = useState<any>(null);
  const [error, setError] = useState("");
  useEffect(() => {
    api("tabular-samples")
      .then(setSamples)
      .catch((e) => setError(String(e)));
  }, []);
  if (!model)
    return (
      <Empty
        title="Wisconsin models are not trained"
        detail="Train the bundled FNA feature dataset to populate this laboratory."
        command="python -m scripts.train --architecture classical"
      />
    );
  return (
    <>
      <div className="context-bar">
        <Database size={18} />
        <strong>Wisconsin Diagnostic Breast Cancer</strong>
        <span>569 samples · 30 FNA-derived features · Malignant = 1</span>
        <Pill tone="amber">Sample-level split</Pill>
      </div>
      <Panel
        title="Model comparison"
        subtitle="Click a model to inspect its measured held-out performance."
      >
        <Leaderboard
          models={models}
          onSelect={(m) => {
            select(m.id);
            setOutput(null);
          }}
          selected={model.id}
        />
      </Panel>
      <div className="two-col">
        <Panel title="ROC curve" subtitle={model.name}>
          <Chart
            data={[
              {
                x: model.metrics.roc?.x,
                y: model.metrics.roc?.y,
                name: model.name,
                mode: "lines",
                line: { width: 2 },
              },
              {
                x: [0, 1],
                y: [0, 1],
                name: "Chance",
                line: { dash: "dot", color: "#56636a" },
              },
            ]}
            layout={{
              xaxis: {
                title: { text: "False positive rate" },
                gridcolor: "#263035",
              },
              yaxis: {
                title: { text: "True positive rate" },
                gridcolor: "#263035",
              },
            }}
          />
        </Panel>
        <Panel
          title="Feature importance"
          subtitle="Validation permutation importance · change in ROC-AUC"
        >
          <Chart
            height={300}
            data={[
              {
                type: "bar",
                orientation: "h",
                x: [...(model.features || [])]
                  .sort((a: any, b: any) => a.importance - b.importance)
                  .slice(-8)
                  .map((f: any) => f.importance),
                y: [...(model.features || [])]
                  .sort((a: any, b: any) => a.importance - b.importance)
                  .slice(-8)
                  .map((f: any) => f.name),
                marker: { color: "#9edbc7" },
              },
            ]}
            layout={{ margin: { l: 145, r: 25, t: 10, b: 35 } }}
          />
        </Panel>
      </div>
      <Panel
        title="Precision–recall curve"
        subtitle={model.name + " · Held-out source labels"}
      >
        <Chart
          data={[
            {
              x: model.metrics.pr?.x,
              y: model.metrics.pr?.y,
              mode: "lines",
              name: model.name,
            },
          ]}
          layout={{
            xaxis: { title: { text: "Recall" }, gridcolor: "#263035" },
            yaxis: { title: { text: "Precision" }, gridcolor: "#263035" },
          }}
        />
      </Panel>
      <Panel
        title="Inspect a public research row"
        subtitle="Fine-needle aspirate image measurements. These are not routine patient medical records."
      >
        <div className="form-inline">
          <label>
            Held-out source row
            <select
              value={sample}
              onChange={(e) => {
                setSample(+e.target.value);
                setOutput(null);
              }}
            >
              {samples?.samples.map((s: any, i: number) => (
                <option key={s.id} value={i}>
                  WDBC row {s.id} · Source label{" "}
                  {s.label === 1 ? "malignant" : "benign"}
                </option>
              ))}
            </select>
          </label>
          <button
            className="button primary"
            disabled={!samples}
            onClick={async () => {
              setError("");
              try {
                setOutput(
                  await api("predict/tabular", {
                    model_id: model.id,
                    values: samples.samples[sample].values,
                  }),
                );
              } catch (e) {
                setError(String(e));
              }
            }}
          >
            Run saved model
            <ArrowRight size={16} />
          </button>
        </div>
        {output && (
          <div className="prediction">
            <span>
              Raw model score<strong>{number(output.raw_score)}</strong>
            </span>
            <span>
              Calibrated research score
              <strong>{number(output.calibrated_score)}</strong>
            </span>
            <span>
              Uncertainty policy
              <strong>
                {output.uncertainty.abstain
                  ? "Abstained"
                  : "Above exploratory threshold"}
              </strong>
            </span>
            <p>{output.interpretation}</p>
          </div>
        )}
        {error && (
          <p role="alert" className="error">
            {error}
          </p>
        )}
      </Panel>
    </>
  );
}
function ImagingLab({ data, modality }: { data: any; modality: string }) {
  const source =
    modality === "ultrasound"
      ? "busi"
      : modality === "pathology"
        ? "breakhis"
        : "cbis_ddsm";
  const dataset = data.datasets.find((d: any) => d.id === source);
  const samples = data.samples.filter((s: any) => s.source === source);
  const models = data.models.filter((m: any) => m.dataset === source);
  const [sampleId, setSample] = useState("");
  const [modelId, setModel] = useState("");
  const [result, setResult] = useState<any>(null);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const sample =
    samples.find((s: any) => s.sample_id === sampleId) || samples[0];
  const model = models.find((m: any) => m.id === modelId) || models[0];
  if (!samples.length)
    return (
      <>
        <DatasetAccess dataset={dataset} />
        <Panel title="Research pipeline">
          <div className="capability-list">
            {(modality === "pathology"
              ? [
                  "Multiscale CNN and attention MIL",
                  "Patient-level aggregation",
                  "Magnification-aware evaluation",
                  "Reinhard stain normalization",
                ]
              : [
                  "BreastNet-CNN and ViT classification",
                  "Multiscale lesion patches",
                  "Custom FPN detection and FROC",
                  "Four-view fusion with missing-view masks",
                ]
            ).map((t) => (
              <div key={t}>
                <CheckCircle size={18} />
                {t}
                <span>Implementation available · cohort training pending</span>
              </div>
            ))}
          </div>
        </Panel>
      </>
    );
  async function predict() {
    setBusy(true);
    setResult(null);
    setError("");
    try {
      const endpoint =
        model.task === "segmentation"
          ? "segment"
          : model.task === "detection"
            ? "detect"
            : "predict/" +
              (modality === "pathology" ? "histopathology" : modality);
      setResult(
        await api(endpoint, {
          model_id: model.id,
          sample_id: sample.sample_id,
        }),
      );
    } catch (e) {
      setError(String(e));
    } finally {
      setBusy(false);
    }
  }
  return (
    <>
      <div className="context-bar">
        <Database size={18} />
        <strong>{dataset.name} public subset</strong>
        <span>
          {samples.length} actual source images · Patient IDs unavailable
        </span>
        <Pill tone="amber">Development experiment</Pill>
      </div>
      <div className="lab-toolbar">
        <label>
          Research sample
          <select
            value={sample.sample_id}
            onChange={(e) => {
              setSample(e.target.value);
              setResult(null);
            }}
          >
            {samples.map((s: any) => (
              <option key={s.sample_id} value={s.sample_id}>
                {s.sample_id} · {s.class_name}
              </option>
            ))}
          </select>
        </label>
        <label>
          Saved model
          <select
            value={model?.id || ""}
            onChange={(e) => {
              setModel(e.target.value);
              setResult(null);
            }}
          >
            {models.map((m: any) => (
              <option key={m.id} value={m.id}>
                {m.name} · {m.task}
              </option>
            ))}
          </select>
        </label>
        <button
          className="button primary"
          disabled={!model || busy}
          onClick={predict}
        >
          {busy ? (
            <CircleNotch className="spin" size={16} />
          ) : (
            <Play size={16} />
          )}
          Run inference
        </button>
      </div>
      {error && (
        <div className="error" role="alert">
          {error}
        </div>
      )}
      <div className="imaging-grid">
        <Panel title="Source image" subtitle={sample.sample_id}>
          <div className="medical-image">
            <img
              src={sample.image_url}
              alt={"Public research " + modality + " source image"}
            />
            <span>Source annotation: {sample.class_name}</span>
          </div>
        </Panel>
        <Panel
          title="Reference segmentation"
          subtitle="Public dataset annotation"
        >
          {sample.mask_url ? (
            <div className="medical-image">
              <img
                src={sample.mask_url}
                alt="Ground-truth dataset lesion mask"
              />
              <span>Reference mask · May be empty for normal images</span>
            </div>
          ) : (
            <Empty
              title="No reference mask"
              detail="This source record does not include a valid segmentation annotation."
            />
          )}
        </Panel>
        <Panel
          title="Model output"
          subtitle={model?.name || "No compatible model"}
        >
          {result?.output.boxes ? (
            <DetectionView sample={sample} output={result.output} />
          ) : result?.output.predicted_mask ? (
            <div className="medical-image">
              <img
                src={result.output.predicted_mask}
                alt="Actual model predicted segmentation mask"
              />
              <span>Predicted mask · threshold 0.5</span>
            </div>
          ) : result?.output.calibrated_scores ? (
            <div className="class-scores">
              <Pill tone={result.output.uncertainty.abstain ? "amber" : "mint"}>
                {result.output.uncertainty.abstain
                  ? "Model abstained"
                  : "Above exploratory threshold"}
              </Pill>
              {result.output.calibrated_scores.map(
                (score: number, i: number) => (
                  <div key={i}>
                    <div>
                      <span>{result.output.class_names[i]}</span>
                      <strong>{number(score)}</strong>
                    </div>
                    <progress max={1} value={score} />
                  </div>
                ),
              )}
              <p>
                Research class scores; these do not measure a patient's cancer
                risk.
              </p>
            </div>
          ) : (
            <Empty
              title="Ready for inference"
              detail="Choose a saved checkpoint and run it on this public source image."
            />
          )}
        </Panel>
      </div>
      {result && (
        <div className="panel-note provenance">
          <Link size={16} />
          <span>
            Model v{result.model_version} · {result.run_id} · Input not retained
          </span>
        </div>
      )}
      <Panel title="Validation boundaries">
        <div className="limit-row">
          <Info size={20} />
          <p>
            This is a small, stratified subset with no reliable patient
            identifiers. Duplicate grouping reduces one source of leakage;
            patient-level independence cannot be guaranteed. Viewer images and
            masks are JPEG derivatives of the original source.
          </p>
        </div>
      </Panel>
    </>
  );
}
function DatasetAccess({ dataset }: { dataset: any }) {
  return (
    <Panel
      title={dataset?.name || "Dataset access"}
      subtitle="Acquisition is required before research predictions are available"
    >
      <div className="access-state">
        <Database size={38} />
        <div>
          <Pill tone="amber">{dataset?.access || "Manual acquisition"}</Pill>
          <h3>
            {dataset?.actual_samples
              ? "Local cohort indexed — task review required"
              : "No verified local cohort"}
          </h3>
          <p>{dataset?.restrictions}</p>
          <p className="muted">{dataset?.license}</p>
          <a
            className="button secondary"
            href={dataset?.url}
            target="_blank"
            rel="noreferrer"
          >
            Open official collection
            <ArrowUpRight size={16} />
          </a>
        </div>
      </div>
    </Panel>
  );
}
function MRI({ data }: { data: any }) {
  return (
    <>
      <DatasetAccess
        dataset={data.datasets.find((d: any) => d.id === "duke_mri")}
      />
      <Panel
        title="Volume geometry laboratory"
        subtitle="Approved public volumes when indexed · Explicit synthetic fixture otherwise"
      >
        <Suspense
          fallback={<p className="loading">Loading local volume renderer…</p>}
        >
          <VolumeViewer />
        </Suspense>
      </Panel>
    </>
  );
}
function Fusion({ data }: { data: any }) {
  return (
    <>
      <DatasetAccess
        dataset={data.datasets.find((d: any) => d.id === "ispy2")}
      />
      <Panel
        title="BreastFusion-Mini"
        subtitle="Architectural implementation · Real-cohort training pending"
      >
        <div className="fusion-diagram">
          <div>
            <Images size={30} />
            <h3>MRI encoder</h3>
            <p>Compact shared representation</p>
          </div>
          <span>+</span>
          <div>
            <ChartBar size={30} />
            <h3>Clinical encoder</h3>
            <p>Training-fitted numerical & categorical fields</p>
          </div>
          <ArrowRight size={24} />
          <div>
            <Atom size={30} />
            <h3>Gated fusion</h3>
            <p>Missing-modality masks & explicit pairing</p>
          </div>
        </div>
        <div className="panel-note">
          <ShieldCheck size={17} />
          Imaging and clinical patient identifiers must match. No manufactured
          multimodal records.
        </div>
      </Panel>
      <div className="two-col">
        <Panel title="Ablation studies">
          <Empty
            title="Awaiting a paired cohort"
            detail="Imaging-only, clinical-only, and fusion runs must use identical patient partitions before their contributions can be compared."
          />
        </Panel>
        <Panel title="Treatment-response time point">
          <div className="prose">
            <h3>Baseline information only</h3>
            <p>
              The I-SPY2 importer requires a prediction time and feature
              availability times. Outcome-revealing fields are rejected.
            </p>
            <p>
              Retrospective pCR research does not provide treatment
              recommendations.
            </p>
          </div>
        </Panel>
      </div>
    </>
  );
}
function Training({
  data,
  refresh,
  notify,
}: {
  data: any;
  refresh: () => void;
  notify: (s: string) => void;
}) {
  const [dataset, setDataset] = useState("wisconsin");
  const [architecture, setArchitecture] = useState("classical");
  const [epochs, setEpochs] = useState(3);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [runId, setRun] = useState("");
  const histories = [
    ...data.jobs
      .filter((j: any) => j.history?.length && j.status === "running")
      .map((j: any) => ({
        ...j,
        id: "job-" + j.id,
        name: "Running " + j.architecture,
        parameters: null,
        duration_seconds: j.history.at(-1).elapsed_seconds,
        peak_rss_mb: j.history.at(-1).peak_rss_mb,
        checkpoint_bytes: null,
      })),
    ...data.models.filter((m: any) => m.history?.length),
  ];
  const run = histories.find((m: any) => m.id === runId) || histories[0];
  async function start() {
    setBusy(true);
    setError("");
    try {
      const job = await api("train", { dataset, architecture, epochs });
      notify(
        "Local training job " +
          job.id +
          " started. The ledger updates when evaluation completes.",
      );
      refresh();
    } catch (e) {
      setError(String(e));
    } finally {
      setBusy(false);
    }
  }
  return (
    <>
      <div className="two-col training-grid">
        <Panel
          title="Start a local experiment"
          subtitle="Acquired datasets only · One dashboard job at a time"
        >
          <div className="training-form">
            <label>
              Dataset
              <select
                value={dataset}
                onChange={(e) => {
                  setDataset(e.target.value);
                  setArchitecture(
                    e.target.value === "wisconsin" ? "classical" : "cnn",
                  );
                }}
              >
                <option value="wisconsin">Wisconsin · FNA measurements</option>
                <option value="busi">BUSI · Public ultrasound subset</option>
              </select>
            </label>
            <label>
              Architecture
              <select
                value={architecture}
                onChange={(e) => setArchitecture(e.target.value)}
              >
                {(dataset === "wisconsin"
                  ? [
                      ["classical", "Classical model comparison"],
                      ["mlp", "Custom tabular MLP"],
                    ]
                  : [
                      ["cnn", "BreastNet-CNN"],
                      ["unet", "Custom U-Net"],
                      ["vit", "Vision Transformer"],
                    ]
                ).map(([v, l]) => (
                  <option key={v} value={v}>
                    {l}
                  </option>
                ))}
              </select>
            </label>
            <div className="form-inline">
              <label>
                Epoch budget
                <input
                  type="number"
                  min={1}
                  max={50}
                  value={epochs}
                  disabled={architecture === "classical"}
                  onChange={(e) => setEpochs(+e.target.value)}
                />
              </label>
              <div className="training-device">
                <Pulse size={19} />
                <span>
                  {data.health.device.toUpperCase()}
                  <small>
                    {number(data.health.memory.system_available_mb / 1024, 1)}{" "}
                    GB memory available
                  </small>
                </span>
              </div>
            </div>
            <p className="muted small">
              Smoke configuration: batch 8, 224 × 224 images, seeded partitions.
              Classical runs use three-fold randomized search.
            </p>
            <button
              className="button primary"
              disabled={
                busy || data.jobs.some((j: any) => j.status === "running")
              }
              onClick={start}
            >
              <Play size={16} weight="fill" />
              Start experiment
            </button>
            {error && (
              <p role="alert" className="error">
                {error}
              </p>
            )}
          </div>
        </Panel>
        <Panel
          title="Training activity"
          subtitle="Job state comes directly from the local process"
        >
          {data.jobs.length ? (
            <div className="job-list">
              {data.jobs.map((j: any) => (
                <div key={j.id}>
                  <Pill tone={j.status === "failed" ? "amber" : "mint"}>
                    {j.status}
                  </Pill>
                  <strong>
                    {j.architecture} / {j.dataset}
                  </strong>
                  <small>{j.id}</small>
                  {j.history?.length > 0 && (
                    <small>
                      Epoch {j.history.at(-1).epoch} · Training{" "}
                      {number(j.history.at(-1).train_loss)} · Validation{" "}
                      {number(j.history.at(-1).val_loss)}
                    </small>
                  )}
                  {j.status === "failed" && <pre>{j.log_tail || j.error}</pre>}
                </div>
              ))}
            </div>
          ) : (
            <Empty
              title="No dashboard jobs yet"
              detail="Completed command-line experiments are available in the learning-curve selector below."
            />
          )}
        </Panel>
      </div>
      <Panel
        title="Learning curves"
        subtitle="Measured epoch losses from saved training histories"
        action={
          <select
            aria-label="Select experiment history"
            value={run?.id || ""}
            onChange={(e) => setRun(e.target.value)}
          >
            {histories.map((m: any) => (
              <option key={m.id} value={m.id}>
                {m.name} · {m.dataset}
              </option>
            ))}
          </select>
        }
      >
        {run ? (
          <>
            <Chart
              height={320}
              data={[
                {
                  x: run.history.map((r: any) => r.epoch),
                  y: run.history.map((r: any) => r.train_loss),
                  name: "Training loss",
                  mode: "lines+markers",
                },
                {
                  x: run.history.map((r: any) => r.epoch),
                  y: run.history.map((r: any) => r.val_loss),
                  name: "Validation loss",
                  mode: "lines+markers",
                },
              ]}
            />
            <div className="run-stats">
              <span>
                Parameters
                <strong>{run.parameters?.toLocaleString() || "—"}</strong>
              </span>
              <span>
                Training duration
                <strong>{number(run.duration_seconds, 1)} s</strong>
              </span>
              <span>
                Sampled peak process RSS
                <strong>{number(run.peak_rss_mb, 0)} MB</strong>
              </span>
              <span>
                Checkpoint size
                <strong>
                  {run.checkpoint_bytes
                    ? number(run.checkpoint_bytes / 1024 ** 2, 1) + " MB"
                    : "Pending checkpoint"}
                </strong>
              </span>
            </div>
          </>
        ) : (
          <Empty
            title="No epoch history"
            detail="Train a PyTorch architecture to inspect actual training and validation losses."
          />
        )}
      </Panel>
    </>
  );
}
function Explain({ data }: { data: any }) {
  const models = data.models.filter(
    (m: any) => m.family === "cnn" || m.family === "classical",
  );
  const [modelId, setModel] = useState("");
  const [sampleId, setSample] = useState("");
  const [method, setMethod] = useState("gradcam");
  const [output, setOutput] = useState<any>(null);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const model = models.find((m: any) => m.id === modelId) || models[0];
  const samples = data.samples.filter((s: any) => s.source === model?.dataset);
  const sample =
    samples.find((s: any) => s.sample_id === sampleId) || samples[0];
  if (!model)
    return (
      <Empty
        title="Train a compatible model first"
        detail="Explanations require a real CNN or classical checkpoint."
      />
    );
  async function explain() {
    setBusy(true);
    setOutput(null);
    setError("");
    try {
      setOutput(
        await api("explain", {
          model_id: model.id,
          sample_id: sample?.sample_id || "tabular",
          method:
            model.family === "classical"
              ? method === "shap"
                ? "shap"
                : "permutation"
              : method,
          ...(model.family === "classical" && method === "shap"
            ? { tabular_index: 0 }
            : {}),
        }),
      );
    } catch (e) {
      setError(String(e));
    } finally {
      setBusy(false);
    }
  }
  return (
    <>
      <div className="lab-toolbar">
        <label>
          Saved model
          <select
            value={model.id}
            onChange={(e) => {
              setModel(e.target.value);
              setOutput(null);
            }}
          >
            {models.map((m: any) => (
              <option key={m.id} value={m.id}>
                {m.name} · {m.dataset}
              </option>
            ))}
          </select>
        </label>
        {model.family === "classical" && (
          <label>
            Tabular attribution
            <select
              value={method === "shap" ? "shap" : "permutation"}
              onChange={(e) => setMethod(e.target.value)}
            >
              <option value="permutation">Permutation importance</option>
              <option value="shap">SHAP · public FNA row</option>
            </select>
          </label>
        )}
        {model.family === "cnn" && (
          <>
            <label>
              Source sample
              <select
                value={sample?.sample_id}
                onChange={(e) => {
                  setSample(e.target.value);
                  setOutput(null);
                }}
              >
                {samples.map((s: any) => (
                  <option key={s.sample_id}>{s.sample_id}</option>
                ))}
              </select>
            </label>
            <label>
              Attribution
              <select
                value={method}
                onChange={(e) => setMethod(e.target.value)}
              >
                <option value="gradcam">Grad-CAM</option>
                <option value="gradcam++">Grad-CAM++</option>
                <option value="integrated_gradients">
                  Integrated gradients
                </option>
                <option value="occlusion">Occlusion sensitivity</option>
              </select>
            </label>
          </>
        )}
        <button className="button primary" onClick={explain} disabled={busy}>
          {busy ? (
            <CircleNotch className="spin" size={17} />
          ) : (
            <Eye size={17} />
          )}
          Compute explanation
        </button>
      </div>
      {error && (
        <p className="error" role="alert">
          {error}
        </p>
      )}
      <Panel
        title={
          model.family === "cnn"
            ? "Model activation overlay"
            : "Permutation feature importance"
        }
        subtitle="Model behavior is evidence to investigate, not proof of a medical finding"
      >
        {output?.overlay ? (
          <div className="explanation-images">
            <figure>
              <img src={sample.image_url} alt="Source ultrasound" />
              <figcaption>Public source image</figcaption>
            </figure>
            <figure>
              <img
                src={output.overlay}
                alt="Actual model attribution overlay"
              />
              <figcaption>
                {output.method} · Target class {output.target_class}
              </figcaption>
            </figure>
          </div>
        ) : output?.features ? (
          <Chart
            height={400}
            data={[
              {
                type: "bar",
                orientation: "h",
                x: [...output.features]
                  .sort(
                    (a: any, b: any) =>
                      (a.importance ?? a.value) - (b.importance ?? b.value),
                  )
                  .slice(-12)
                  .map((f: any) => f.importance ?? f.value),
                y: [...output.features]
                  .sort(
                    (a: any, b: any) =>
                      (a.importance ?? a.value) - (b.importance ?? b.value),
                  )
                  .slice(-12)
                  .map((f: any) => f.name),
                marker: { color: "#9edbc7" },
              },
            ]}
            layout={{ margin: { l: 160, r: 25, t: 10, b: 35 } }}
          />
        ) : (
          <Empty
            title="Inspect what the model uses"
            detail="Compute an attribution from a saved checkpoint. Heatmaps are never fabricated or prefilled."
          />
        )}
        <div className="panel-note">
          <Warning size={17} />
          Heatmaps and attention weights do not establish that a model reasons
          like a radiologist.
        </div>
      </Panel>
    </>
  );
}
function Evaluation({ data }: { data: any }) {
  const [id, setId] = useState("");
  const model = data.models.find((m: any) => m.id === id) || data.models[0];
  return (
    <>
      <Panel
        title="Measured model results"
        subtitle="Scores are specific to each dataset, split, and task. Compare compatible experiments."
      >
        <Leaderboard
          models={data.models}
          selected={model?.id}
          onSelect={(m) => setId(m.id)}
        />
      </Panel>
      {model?.task === "detection" && (
        <Panel
          title="Lesion localization evaluation"
          subtitle="Source-mask-derived boxes · Not patient-level diagnosis"
        >
          <div className="run-stats">
            <span>
              mAP at IoU 0.5<strong>{number(model.metrics.map_50)}</strong>
            </span>
            <span>
              Lesion sensitivity
              <strong>{number(model.metrics.lesion_sensitivity)}</strong>
            </span>
            <span>
              False positives / image
              <strong>{number(model.metrics.false_positives_per_image)}</strong>
            </span>
          </div>
          <Chart
            title="Free-response ROC"
            data={[
              {
                x: model.metrics.froc?.x,
                y: model.metrics.froc?.y,
                mode: "lines",
                name: "Lesion FPN",
              },
            ]}
            layout={{
              xaxis: {
                title: { text: "False positives per image" },
                gridcolor: "#263035",
              },
              yaxis: {
                title: { text: "Lesion sensitivity" },
                gridcolor: "#263035",
              },
            }}
          />
        </Panel>
      )}
      {model?.task === "segmentation" && (
        <Panel
          title="Segmentation evaluation"
          subtitle="Foreground and empty reference masks reported separately"
        >
          <div className="run-stats">
            <span>
              Foreground Dice
              <strong>{number(model.metrics.foreground_dice)}</strong>
            </span>
            <span>
              Lesion test cases<strong>{model.metrics.foreground_cases}</strong>
            </span>
            <span>
              Empty-mask Dice
              <strong>{number(model.metrics.empty_mask_dice)}</strong>
            </span>
            <span>
              Empty reference cases
              <strong>{model.metrics.empty_reference_cases}</strong>
            </span>
            <span>
              All-case IoU<strong>{number(model.metrics.iou)}</strong>
            </span>
          </div>
          <div className="panel-note">
            Empty-mask overlap can inflate all-case means.{" "}
            {model.metrics.foreground_dice === 0
              ? "This checkpoint missed all foreground lesions in the small held-out subset."
              : "Assess foreground overlap separately from normal empty-mask cases."}
          </div>
        </Panel>
      )}
      {model?.task === "classification" && (
        <div className="two-col">
          <Panel
            title="Calibration"
            subtitle={model.name + " · Held-out reliability"}
          >
            {model.metrics.reliability ? (
              <Chart
                data={[
                  {
                    x: model.metrics.reliability.map((p: any) => p.predicted),
                    y: model.metrics.reliability.map((p: any) => p.observed),
                    mode: "lines+markers",
                    name: "Observed frequency",
                  },
                  {
                    x: [0, 1],
                    y: [0, 1],
                    name: "Ideal",
                    line: { dash: "dot", color: "#59696f" },
                  },
                ]}
                layout={{
                  xaxis: {
                    range: [0, 1],
                    title: { text: "Mean model score" },
                    gridcolor: "#263035",
                  },
                  yaxis: {
                    range: [0, 1],
                    title: { text: "Observed frequency / accuracy" },
                    gridcolor: "#263035",
                  },
                }}
              />
            ) : (
              <Empty
                title="Not a calibrated classifier"
                detail="Pixel and detection metrics have different evaluation requirements."
              />
            )}
            <div className="run-stats">
              <span>
                Brier score<strong>{number(model.metrics.brier)}</strong>
              </span>
              <span>
                Expected calibration error
                <strong>{number(model.metrics.ece)}</strong>
              </span>
            </div>
          </Panel>
          <Panel
            title="Confusion matrix"
            subtitle={model.name + " · Source labels vs. predictions"}
          >
            {model.metrics.confusion_matrix ? (
              <Chart
                data={[
                  {
                    type: "heatmap",
                    z: model.metrics.confusion_matrix,
                    colorscale: [
                      [0, "#17252a"],
                      [1, "#9edbc7"],
                    ],
                    showscale: false,
                    text: model.metrics.confusion_matrix.map((r: any) =>
                      r.map(String),
                    ),
                    texttemplate: "%{text}",
                    hovertemplate:
                      "True %{y}, predicted %{x}: %{z}<extra></extra>",
                  },
                ]}
                layout={{
                  xaxis: { title: { text: "Predicted class" } },
                  yaxis: {
                    title: { text: "Source class" },
                    autorange: "reversed",
                  },
                }}
              />
            ) : (
              <Empty
                title="Task-specific evaluation"
                detail="Segmentation uses overlap and boundary measures. Detection uses lesion matching and FROC."
              />
            )}
          </Panel>
        </div>
      )}
      <Panel
        title="Scientific limitations"
        subtitle="What these experiments can and cannot establish"
      >
        <div className="limitations-grid">
          <div>
            <h3>Validation unit</h3>
            <p>
              Wisconsin is split by observation. BUSI groups exact and
              near-duplicate candidates, but has no reliable patient
              identifiers.
            </p>
          </div>
          <div>
            <h3>Independent evidence</h3>
            <p>
              No external cohort, prospective study, or clinical validation has
              been completed. Scores do not transfer automatically across
              modalities.
            </p>
          </div>
          <div>
            <h3>Confidence intervals</h3>
            <p>
              {model?.ci
                ? `Selected model ROC-AUC 95% bootstrap interval: ${number(model.ci.lower)}–${number(model.ci.upper)}. Resampling unit: ${model.ci.resampling_unit}.`
                : "Patient-level intervals require reliable patient IDs and enough independent cases."}
            </p>
          </div>
          <div>
            <h3>Subgroups & domain shift</h3>
            <p>
              Demographic, scanner and institution metadata are unavailable for
              current subsets. Subgroup fairness has not been established.
            </p>
          </div>
        </div>
      </Panel>
    </>
  );
}
export default App;
