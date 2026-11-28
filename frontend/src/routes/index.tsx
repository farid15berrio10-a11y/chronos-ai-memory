import { useQuery, useQueryClient } from '@tanstack/react-query';
import { useEffect, useRef, useState } from 'react';
import {
  ArrowRight,
  ArrowUpRight,
  Check,
  ChevronDown,
  ChevronUp,
  Clock3,
  Database,
  FastForward,
  FlaskConical,
  GitBranch,
  Layers3,
  Loader2,
  LogOut,
  MessageSquare,
  Plug,
  RotateCcw,
  Save,
  Sparkles,
  Terminal,
  Unplug,
  User,
  Zap,
} from 'lucide-react';
import { AuthView } from '@/components/AuthView';
import { ConnectorsModal } from '@/components/ConnectorsModal';
import { Button } from '@/components/ui/button';
import {
  API_URL,
  UnauthorizedError,
  advanceTime,
  apiRequest,
  fetchMe,
  formatDate,
  getStoredToken,
  ingestMemory,
  queryMemory,
  resetDemo,
  score,
  seedDemo,
  setStoredToken,
  type ClockState,
  type FactsResponse,
  type Health,
  type QueryResponse,
  type ReconciliationAction,
  type TemporalFact,
  type UserPublic,
} from '@/lib/chronos-api';

const quickQuestions = [
  '¿Dónde vivo y trabajo ahora?',
  '¿Dónde vivía hace 48 días?',
  '¿Cuál es mi proyecto prioritario?',
];

function Spinner() {
  return <Loader2 size={16} className="loading-icon" aria-label="Cargando" />;
}

function StatusBadge({ status }: { status: string }) {
  return (
    <span className={`badge ${status === 'ACTIVE' ? 'active' : 'superseded'}`}>
      <span className="status-dot" />
      {status}
    </span>
  );
}

function ScoreBreakdown({ fact }: { fact: TemporalFact }) {
  const values = [
    ['Final Score', fact.final_score],
    ['Cosine (0.6)', fact.cosine_similarity],
    ['Decay (0.3)', fact.temporal_decay],
    ['Importance (0.1)', fact.importance],
  ] as const;

  return (
    <div className="score-grid">
      {values.map(([label, value]) => (
        <div key={label}>
          <div className="score-label">{label}</div>
          <div className="score-value">{score(value)}</div>
          <progress
            value={Math.max(0, Math.min(1, value))}
            max={1}
            aria-label={label}
          />
        </div>
      ))}
    </div>
  );
}

function EnginePanel({
  temporal,
  result,
  loading,
}: {
  temporal: boolean;
  result: QueryResponse | null;
  loading: boolean;
}) {
  const [expanded, setExpanded] = useState(true);
  const engine = temporal ? result?.bitemporal : result?.baseline;
  const count = engine?.retrieved.length;

  return (
    <section
      className={`engine-panel ${temporal ? 'temporal' : ''}`}
      aria-label={temporal ? 'ChronosMem Bi-Temporal' : 'RAG Vectorial Estándar'}
    >
      <div className="engine-heading">
        <div className="engine-name">
          {temporal ? (
            <GitBranch className="text-success" size={19} />
          ) : (
            <Layers3 className="text-danger" size={19} />
          )}
          <div>
            {temporal ? 'ChronosMem Bi-Temporal' : 'RAG Vectorial Estándar'}
            <div className="engine-caption">
              {temporal
                ? 'Reconciliación + Decay'
                : 'Solo INSERT · Sin reconciliación'}
            </div>
          </div>
        </div>
        <span className="engine-number">{temporal ? '02' : '01'}</span>
      </div>

      {loading ? (
        <div className="empty-answer" role="status">
          <Spinner />
          <p>Consultando el motor…</p>
        </div>
      ) : engine ? (
        <div className="engine-answer">
          {engine.answer || 'El motor no devolvió una respuesta.'}
        </div>
      ) : (
        <div className="empty-answer">
          <div className="empty-symbol">
            {temporal ? <GitBranch size={20} /> : <Layers3 size={20} />}
          </div>
          <strong>Esperando tu primera pregunta</strong>
          <p>
            {temporal
              ? 'Respuesta con contexto temporal'
              : 'Respuesta por similitud vectorial'}
          </p>
        </div>
      )}

      <div className="engine-footer">
        <span className="flex items-center gap-2">
          <Database size={12} />
          FRAGMENTOS RECUPERADOS{' '}
          <span className="text-foreground">{count ?? '—'}</span>
        </span>
        {count ? (
          <Button
            variant="ghost"
            size="icon"
            className="h-6 w-6"
            title={expanded ? 'Ocultar fragmentos' : 'Mostrar fragmentos'}
            aria-label={expanded ? 'Ocultar fragmentos' : 'Mostrar fragmentos'}
            aria-expanded={expanded}
            onClick={() => setExpanded(!expanded)}
          >
            {expanded ? <ChevronUp /> : <ChevronDown />}
          </Button>
        ) : (
          <span>{temporal ? 'TEMPORAL-AWARE' : 'COSINE SIMILARITY'}</span>
        )}
      </div>

      {!loading &&
        expanded &&
        (temporal
          ? result?.bitemporal.retrieved.map((fact) => (
              <div className="retrieved" key={fact.id}>
                <div className="retrieved-meta">
                  <StatusBadge status={fact.status} />
                  <span>
                    {formatDate(fact.valid_from)} →{' '}
                    {fact.valid_until ? formatDate(fact.valid_until) : 'Vigente'}
                  </span>
                </div>
                <p
                  className={
                    fact.status === 'SUPERSEDED' ? 'superseded-text' : ''
                  }
                >
                  {fact.fact_text}
                </p>
                <ScoreBreakdown fact={fact} />
              </div>
            ))
          : result?.baseline.retrieved.map((fact) => (
              <div className="retrieved" key={fact.id}>
                <div className="retrieved-meta">
                  <span className="text-warning">
                    COSINE {score(fact.cosine_similarity)}
                  </span>
                  <span>{formatDate(fact.created_at, true)}</span>
                </div>
                <p>{fact.fact_text}</p>
              </div>
            )))}
    </section>
  );
}

export function Index() {
  const queryClient = useQueryClient();
  const [user, setUser] = useState<UserPublic | null>(null);
  const [authChecked, setAuthChecked] = useState(false);

  const [clock, setClock] = useState<ClockState | null>(null);
  const [input, setInput] = useState('');
  const [result, setResult] = useState<QueryResponse | null>(null);
  const [actions, setActions] = useState<ReconciliationAction[]>([]);
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [connectorsOpen, setConnectorsOpen] = useState(false);
  const textareaRef = useRef<HTMLTextAreaElement | null>(null);

  useEffect(() => {
    const token = getStoredToken();
    if (!token) {
      setAuthChecked(true);
      return;
    }
    fetchMe()
      .then((profile) => setUser(profile))
      .catch(() => setStoredToken(null))
      .finally(() => setAuthChecked(true));
  }, []);

  const health = useQuery({
    queryKey: ['health'],
    queryFn: () => apiRequest<Health>('/health'),
    retry: false,
  });

  const facts = useQuery({
    queryKey: ['facts', user?.id],
    queryFn: () => apiRequest<FactsResponse>('/facts'),
    enabled: !!user,
    retry: false,
  });

  function handleLogout() {
    setStoredToken(null);
    setUser(null);
    setClock(null);
    setResult(null);
    setActions([]);
    setInput('');
    setError(null);
    setNotice(null);
    queryClient.clear();
  }

  if (!authChecked) {
    return (
      <div className="auth-shell">
        <div className="auth-loading">
          <Spinner /> Validando sesión…
        </div>
      </div>
    );
  }

  if (!user) {
    return <AuthView onAuthenticated={(loggedUser) => setUser(loggedUser)} />;
  }

  const currentClock = clock ?? facts.data;
  const connected = health.isSuccess && !health.isError;
  const disconnected = health.isError || facts.isError;

  const refresh = async () => {
    await Promise.all([
      queryClient.invalidateQueries({ queryKey: ['facts', user.id] }),
      queryClient.invalidateQueries({ queryKey: ['health'] }),
    ]);
  };

  async function run(kind: string) {
    if (busy || ((kind === 'ingest' || kind === 'query') && !input.trim()))
      return;
    if (
      kind === 'reset' &&
      !window.confirm(
        '¿Borrar toda la memoria y restablecer el reloj de la demo?',
      )
    )
      return;

    setBusy(kind);
    setError(null);
    setNotice(null);

    try {
      if (kind === 'query') {
        const data = await queryMemory(input.trim());
        setResult(data);
        setClock(data);
      } else if (kind === 'ingest') {
        const data = await ingestMemory(input.trim());
        setActions(data.bitemporal_actions);
        setClock({
          simulated_now: data.simulated_now,
          days_elapsed: data.days_elapsed,
        });
        setInput('');
        setNotice('Memoria guardada en ambos motores.');
        await refresh();
      } else {
        const data =
          kind === 'advance'
            ? await advanceTime()
            : kind === 'seed'
              ? await seedDemo()
              : await resetDemo();
        setClock(data);
        setResult(null);
        setActions([]);
        setNotice(
          kind === 'advance'
            ? 'El reloj avanzó 45 días.'
            : kind === 'seed'
              ? 'Demo cargada.'
              : 'Memoria y reloj restablecidos.',
        );
        await refresh();
      }
    } catch (e) {
      if (e instanceof UnauthorizedError) {
        handleLogout();
        return;
      }
      setError(
        e instanceof Error ? e.message : 'No se pudo completar la operación.',
      );
    } finally {
      setBusy(null);
    }
  }

  return (
    <>
      <header className="app-header">
        <div className="header-inner">
          <div className="brand">
            <div className="brand-mark">
              <Clock3 size={24} strokeWidth={1.6} />
            </div>
            <div>
              <div className="brand-title">
                ChronosMem<span className="text-primary">.</span>
              </div>
              <div className="brand-subtitle">
                Memoria Bi-Temporal con Reconciliación Automática
              </div>
            </div>
          </div>
          <div className="header-status">
            <span className="api-address mono">
              API <span className="text-foreground">{API_URL}</span>
            </span>
            <span
              className={`flex items-center gap-2 ${
                connected && !disconnected
                  ? 'text-success'
                  : 'text-muted-foreground'
              }`}
            >
              <span className="status-dot" />
              <span>
                {health.isPending
                  ? 'Conectando'
                  : disconnected
                    ? 'Sin conexión'
                    : 'Conectado'}
              </span>
            </span>
            <Button
              variant="outline"
              onClick={() => setConnectorsOpen(true)}
            >
              <Plug size={14} className="text-primary" /> Conectar a IAs
            </Button>
            <span className="user-pill">
              <User size={13} /> {user.username}
            </span>
            <Button variant="ghost" onClick={handleLogout}>
              <LogOut size={14} /> Salir
            </Button>
          </div>
        </div>
      </header>
      <ConnectorsModal
        open={connectorsOpen}
        onClose={() => setConnectorsOpen(false)}
      />

      <main className="workspace">
        <div className="page-intro">
          <div>
            <div className="eyebrow">MEMORY LAB / EXPERIMENTO 01</div>
            <h1 className="page-title">Dos motores. Una memoria.</h1>
          </div>
          <span className="lab-tag">
            <FlaskConical size={12} /> HACKATHON DEMO
          </span>
        </div>

        <section className="clock-band" aria-label="Máquina del tiempo">
          <div>
            <div className="clock-label">
              <Clock3 size={12} />
              RELOJ SIMULADO
            </div>
            <div className="clock-reading">
              <span className="clock-day">
                Día{' '}
                <span className="text-primary">
                  +{currentClock?.days_elapsed ?? '—'}
                </span>
              </span>
              <span className="clock-date">
                {formatDate(currentClock?.simulated_now, true)}
              </span>
            </div>
          </div>
          <div className="action-group">
            <Button disabled={!!busy} onClick={() => run('advance')}>
              {busy === 'advance' ? <Spinner /> : <FastForward />}+45 Días
            </Button>
            <Button
              variant="outline"
              disabled={!!busy}
              onClick={() => run('seed')}
            >
              {busy === 'seed' ? <Spinner /> : <Database />}Cargar Demo
            </Button>
            <Button
              variant="ghost"
              disabled={!!busy}
              onClick={() => run('reset')}
            >
              {busy === 'reset' ? <Spinner /> : <RotateCcw />}Reset
            </Button>
          </div>
        </section>

        {disconnected && (
          <div className="connection-banner" role="status">
            <Unplug size={15} />
            <div className="flex-1">
              <strong>Backend no conectado</strong>
              <div className="connection-detail">
                Esperando a FastAPI en {API_URL}. No hay datos disponibles.
              </div>
            </div>
            <Button
              variant="ghost"
              size="icon"
              className="h-6 w-6 text-warning"
              title="Reintentar conexión"
              aria-label="Reintentar conexión"
              onClick={refresh}
              disabled={health.isFetching || facts.isFetching}
            >
              {health.isFetching || facts.isFetching ? (
                <Spinner />
              ) : (
                <RotateCcw />
              )}
            </Button>
          </div>
        )}

        {health.data?.mock_mode && (
          <div className="connection-banner">
            <FlaskConical size={15} />
            <span>
              API conectada en modo demo local. Los resultados provienen del
              backend.
            </span>
          </div>
        )}

        <div className="composer">
          <div className="composer-input">
            <Sparkles size={18} />
            <textarea
              ref={textareaRef}
              aria-label="Mensaje o pregunta"
              placeholder="Escribe un nuevo hecho o haz una pregunta a tu memoria… (Enter para preguntar / Ctrl+Enter para guardar)"
              value={input}
              onChange={(event) => setInput(event.target.value)}
              onKeyDown={(event) => {
                if (event.key !== 'Enter' || event.shiftKey) return;
                if (event.ctrlKey || event.metaKey) {
                  event.preventDefault();
                  void run('ingest');
                } else if (
                  input.trim().includes('?') ||
                  input.trim().startsWith('¿')
                ) {
                  event.preventDefault();
                  void run('query');
                }
              }}
            />
          </div>
          <div className="composer-bottom">
            <span className="input-caption">
              <GitBranch size={12} />
              UN MENSAJE · AMBOS MOTORES
            </span>
            <div className="action-group">
              <Button
                variant="memory"
                disabled={!!busy || !input.trim()}
                onClick={() => run('ingest')}
              >
                {busy === 'ingest' ? <Spinner /> : <Save />}Guardar en Memoria
              </Button>
              <Button
                disabled={!!busy || !input.trim()}
                onClick={() => run('query')}
              >
                {busy === 'query' ? <Spinner /> : <MessageSquare />}Preguntar a
                Ambos
                <ArrowUpRight size={14} />
              </Button>
            </div>
          </div>
        </div>

        <div className="quick-questions">
          <span>Preguntas rápidas</span>
          {quickQuestions.map((question) => (
            <Button
              key={question}
              variant="quick"
              disabled={!!busy}
              onClick={() => {
                setInput(question);
                textareaRef.current?.focus();
              }}
            >
              {question}
              <ArrowUpRight size={11} />
            </Button>
          ))}
        </div>

        {error && (
          <div className="connection-banner" role="alert">
            <Unplug size={15} />
            <span>{error}</span>
          </div>
        )}

        {notice && (
          <div
            role="status"
            className="mb-4 flex items-center gap-2 text-xs text-success"
          >
            <Check size={14} />
            {notice}
          </div>
        )}

        {actions.length > 0 && (
          <div className="reconcile-log" aria-label="Acciones del reconciliador">
            {actions.map((action, i) => (
              <div className="log-item" key={i}>
                <span
                  className={
                    action.action === 'ADD'
                      ? 'text-info'
                      : action.action === 'INVALIDATE'
                        ? 'text-warning'
                        : 'text-muted-foreground'
                  }
                >
                  {action.action}
                </span>
                <div>
                  {action.superseded_fact_text ? (
                    <>
                      <s className="text-muted-foreground">
                        {action.superseded_fact_text}
                      </s>{' '}
                      <ArrowRight size={11} className="inline" />{' '}
                    </>
                  ) : null}
                  {action.new_fact}
                  <div className="mt-1 text-muted-foreground">
                    {action.reason}
                  </div>
                </div>
              </div>
            ))}
          </div>
        )}

        <div className="comparison-title">
          <h2 className="section-title">
            <Layers3 size={15} className="text-muted-foreground" />
            Comparación de respuestas
          </h2>
          <span className="comparison-meta">
            <span className="status-dot" />
            MISMA CONSULTA · 2 MOTORES
          </span>
        </div>

        {result && busy !== 'query' && (
          <div className="classification">
            <span className="badge intent">
              {result.temporal_classification.intent}
            </span>
            <span>{result.temporal_classification.reason}</span>
          </div>
        )}

        <div className="comparison-grid">
          <EnginePanel temporal={false} result={result} loading={busy === 'query'} />
          <EnginePanel temporal result={result} loading={busy === 'query'} />
        </div>

        <section className="inspector" aria-label="Inspector de base de datos">
          <div className="inspector-top">
            <div className="inspector-heading">
              <Database size={16} className="text-muted-foreground" />
              <h2>Inspector de memoria ({user.username})</h2>
              <span className="badge">facts</span>
            </div>
            <div className="table-stats">
              <span>
                <span className="status-dot text-success" />
                Activos:{' '}
                <b className="text-foreground">
                  {facts.data?.active_count ?? '—'}
                </b>
              </span>
              <span>
                <span className="status-dot" />
                Superados:{' '}
                <b className="text-foreground">
                  {facts.data?.superseded_count ?? '—'}
                </b>
              </span>
              <Button
                variant="ghost"
                size="icon"
                className="h-6 w-6"
                aria-label="Actualizar hechos"
                title="Actualizar hechos"
                disabled={!!busy || facts.isFetching}
                onClick={refresh}
              >
                {facts.isFetching ? <Spinner /> : <RotateCcw size={12} />}
              </Button>
            </div>
          </div>

          <div className="table-wrap">
            <table className="facts-table">
              <thead>
                <tr>
                  <th>ESTADO</th>
                  <th>HECHO</th>
                  <th>VIGENCIA</th>
                  <th>IMPORTANCIA</th>
                </tr>
              </thead>
              <tbody>
                {facts.data?.facts.length ? (
                  facts.data.facts.map((fact) => (
                    <tr key={fact.id}>
                      <td>
                        <StatusBadge status={fact.status} />
                      </td>
                      <td
                        className={
                          fact.status === 'SUPERSEDED' ? 'superseded-text' : ''
                        }
                      >
                        {fact.fact_text}
                      </td>
                      <td>
                        {formatDate(fact.valid_from)}{' '}
                        <span className="text-muted-foreground">→</span>{' '}
                        {fact.valid_until ? (
                          formatDate(fact.valid_until)
                        ) : (
                          <span className="text-success">Vigente</span>
                        )}
                      </td>
                      <td>{score(fact.importance)}</td>
                    </tr>
                  ))
                ) : (
                  <tr>
                    <td colSpan={4} className="table-empty">
                      {facts.isPending ? (
                        <>
                          <Loader2 size={18} className="loading-icon" />
                          Cargando memoria…
                        </>
                      ) : (
                        <>
                          <Database size={20} />
                          {facts.isError
                            ? 'Sin conexión con la base de datos'
                            : 'Todavía no hay hechos en la memoria'}
                        </>
                      )}
                    </td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>
        </section>

        <footer className="workspace-footer">
          <span className="footer-brand">
            <Terminal size={12} />
            ChronosMem <span className="text-foreground">/</span> MEMORY LAB
          </span>
          <span className="flex items-center gap-2">
            <Zap size={11} className="text-primary" />
            0.6 similitud + 0.3 decay + 0.1 importancia
          </span>
        </footer>
      </main>
    </>
  );
}
