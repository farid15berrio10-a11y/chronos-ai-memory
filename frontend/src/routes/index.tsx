import { useQuery, useQueryClient } from '@tanstack/react-query';
import { useEffect, useState, type FormEvent } from 'react';
import {
  ArrowRight,
  ChevronDown,
  ChevronUp,
  Clock3,
  Database,
  FastForward,
  GitBranch,
  Layers3,
  Loader2,
  LogOut,
  Play,
  RotateCcw,
  Send,
  User,
} from 'lucide-react';
import { AuthView } from '@/components/AuthView';
import { Button } from '@/components/ui/button';
import {
  API_URL,
  UnauthorizedError,
  compareChat,
  fetchMe,
  fetchMemoryFacts,
  formatScore,
  formatShortDate,
  getStoredToken,
  resetMemory,
  setStoredToken,
  type CompareResponse,
  type HealthResponse,
  type MemoryFactsResponse,
  type UserPublic,
} from '@/lib/chronos-api';

interface ChatTurn {
  id: string;
  userMessage: string;
  simulatedDay: number;
  simulatedDateIso: string;
  response: CompareResponse;
}

const BASE_DAY_MS = Date.UTC(2026, 10, 28, 12, 0, 0);

function dateForDay(dayNumber: number): string {
  const offsetDays = Math.max(0, dayNumber - 1);
  return new Date(BASE_DAY_MS + offsetDays * 86400000).toISOString();
}

const QUICK_SCRIPT: Array<{
  id: string;
  label: string;
  targetDay?: number;
  message: string;
}> = [
  {
    id: 'step1',
    label: '1. Día 1: Bogotá + $5,000',
    targetDay: 1,
    message: 'Me mudo a Bogotá y mi presupuesto es de $5,000.',
  },
  {
    id: 'step2',
    label: '2. Día 45: Cartagena + $2,000',
    targetDay: 45,
    message:
      'Cancelé Bogotá, me quedé en Cartagena y recortaron el presupuesto a $2,000.',
  },
  {
    id: 'q1',
    label: '3. Q1 (Presente)',
    message: '¿Presupuesto actual y dónde estoy?',
  },
  {
    id: 'q2',
    label: '4. Q2 (Pasado)',
    message: '¿Cuánto presupuesto tenía al principio?',
  },
];

export function Index() {
  const queryClient = useQueryClient();
  const [user, setUser] = useState<UserPublic | null>(null);
  const [authChecked, setAuthChecked] = useState(false);

  const [simDay, setSimDay] = useState(1);
  const [input, setInput] = useState('');
  const [turns, setTurns] = useState<ChatTurn[]>([]);
  const [openBaselineTurnIds, setOpenBaselineTurnIds] = useState<
    Record<string, boolean>
  >({});
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const simulatedDateIso = dateForDay(simDay);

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
    queryFn: async () => {
      const res = await fetch(`${API_URL}/health`);
      return (await res.json()) as HealthResponse;
    },
    retry: false,
  });

  const factsQuery = useQuery({
    queryKey: ['memory-facts', user?.id],
    queryFn: fetchMemoryFacts,
    enabled: !!user,
    retry: false,
  });

  function handleLogout() {
    setStoredToken(null);
    setUser(null);
    setTurns([]);
    setSimDay(1);
    setError(null);
    queryClient.clear();
  }

  async function sendCompare(messageText: string, overrideDay?: number) {
    const clean = messageText.trim();
    if (!clean || busy || !user) return;

    const effectiveDay = overrideDay ?? simDay;
    if (overrideDay !== undefined) {
      setSimDay(overrideDay);
    }
    const effectiveIso = dateForDay(effectiveDay);

    setBusy(true);
    setError(null);

    try {
      const response = await compareChat(clean, effectiveIso);
      const turnId = `${Date.now()}-${Math.random().toString(16).slice(2, 6)}`;
      setTurns((prev) => [
        ...prev,
        {
          id: turnId,
          userMessage: clean,
          simulatedDay: effectiveDay,
          simulatedDateIso: effectiveIso,
          response,
        },
      ]);
      setInput('');
      await queryClient.invalidateQueries({
        queryKey: ['memory-facts', user.id],
      });
    } catch (err) {
      if (err instanceof UnauthorizedError) {
        handleLogout();
        return;
      }
      setError(
        err instanceof Error ? err.message : 'Error al procesar el mensaje.',
      );
    } finally {
      setBusy(false);
    }
  }

  async function handleResetDemo() {
    if (busy || !user) return;
    setBusy(true);
    setError(null);
    try {
      await resetMemory();
      setTurns([]);
      setSimDay(1);
      setOpenBaselineTurnIds({});
      await queryClient.invalidateQueries({
        queryKey: ['memory-facts', user.id],
      });
    } catch (err) {
      if (err instanceof UnauthorizedError) {
        handleLogout();
        return;
      }
      setError(
        err instanceof Error ? err.message : 'No se pudo reiniciar la demo.',
      );
    } finally {
      setBusy(false);
    }
  }

  function handleFormSubmit(event: FormEvent) {
    event.preventDefault();
    void sendCompare(input);
  }

  if (!authChecked) {
    return (
      <div className="auth-shell">
        <div className="loading-state">
          <Loader2 size={20} className="spin" /> Validando sesión…
        </div>
      </div>
    );
  }

  if (!user) {
    return <AuthView onAuthenticated={(loggedUser) => setUser(loggedUser)} />;
  }

  const factsData: MemoryFactsResponse | undefined = factsQuery.data;
  const lastTurn = turns[turns.length - 1];
  const lastActions = lastTurn?.response.bitemporal.actions ?? [];
  const lastRetrieved = lastTurn?.response.bitemporal.retrieved ?? [];

  return (
    <div className="app-shell">
      {/* Header */}
      <header className="top-header">
        <div className="header-row">
          <div className="brand">
            <div className="brand-mark">
              <Clock3 size={18} strokeWidth={1.9} />
            </div>
            <div>
              <div className="brand-title">ChronosMem</div>
              <div className="brand-subtitle">
                Memoria Bi-Temporal vs. RAG Estándar
              </div>
            </div>
          </div>

          <div className="clock-controls" aria-label="Reloj Simulado">
            <div className="clock-readout">
              <span className="clock-day">Día {simDay}</span>
              <span className="clock-date">
                {formatShortDate(simulatedDateIso)}
              </span>
            </div>
            <div className="clock-buttons">
              <Button
                variant="outline"
                size="sm"
                disabled={busy}
                onClick={() => setSimDay((d) => d + 15)}
              >
                <FastForward size={13} /> +15 días
              </Button>
              <Button
                variant="outline"
                size="sm"
                disabled={busy}
                onClick={() => setSimDay((d) => d + 45)}
              >
                <FastForward size={13} /> +45 días
              </Button>
              <Button
                variant="outline"
                size="sm"
                disabled={busy}
                onClick={() => setSimDay((d) => d + 180)}
              >
                <FastForward size={13} /> +6 meses
              </Button>
              <Button
                variant="ghost"
                size="sm"
                disabled={busy}
                onClick={handleResetDemo}
              >
                <RotateCcw size={13} /> Reiniciar Demo
              </Button>
            </div>
          </div>

          <div className="user-controls">
            <span className="provider-pill">
              {health.data?.provider ?? 'api'}
            </span>
            <span className="user-pill">
              <User size={13} /> {user.username}
            </span>
            <Button variant="ghost" size="sm" onClick={handleLogout}>
              <LogOut size={13} /> Salir
            </Button>
          </div>
        </div>

        <div className="script-bar">
          <span className="script-label">
            <Play size={12} /> Guion Rápido:
          </span>
          <div className="script-buttons">
            {QUICK_SCRIPT.map((step) => (
              <Button
                key={step.id}
                variant="outline"
                size="sm"
                disabled={busy}
                onClick={() => void sendCompare(step.message, step.targetDay)}
              >
                {step.label}
              </Button>
            ))}
          </div>
        </div>
      </header>

      {error && (
        <div className="error-banner" role="alert">
          {error}
        </div>
      )}

      {/* Center 50/50 Split Comparison */}
      <main className="split-main">
        {/* Left: Standard RAG */}
        <section className="panel" aria-label="RAG Estándar">
          <div className="panel-header">
            <div className="panel-title-group">
              <Layers3 size={17} className="icon-muted" />
              <div>
                <h2>RAG Vectorial Estándar</h2>
                <p>Solo INSERT · Sin control de vigencia ni contradicciones</p>
              </div>
            </div>
            <span className="count-pill">
              {factsData?.baseline_count ?? 0} chunks
            </span>
          </div>

          <div className="chat-feed">
            {turns.length === 0 ? (
              <div className="empty-chat">
                Envía un mensaje o ejecuta el <strong>Guion Rápido</strong> para
                comparar ambos motores.
              </div>
            ) : (
              turns.map((turn) => {
                const isOpen = !!openBaselineTurnIds[turn.id];
                const chunks = turn.response.baseline.retrieved;
                return (
                  <div key={turn.id} className="chat-turn">
                    <div className="msg-user">
                      <span className="msg-day">Día {turn.simulatedDay}</span>
                      <span>{turn.userMessage}</span>
                    </div>
                    <div className="msg-assistant">
                      <p>{turn.response.baseline.answer}</p>
                      {chunks.length > 0 && (
                        <div className="chunks-box">
                          <button
                            type="button"
                            className="chunks-toggle"
                            onClick={() =>
                              setOpenBaselineTurnIds((prev) => ({
                                ...prev,
                                [turn.id]: !prev[turn.id],
                              }))
                            }
                          >
                            <span>
                              Fragmentos recuperados ({chunks.length})
                            </span>
                            {isOpen ? (
                              <ChevronUp size={14} />
                            ) : (
                              <ChevronDown size={14} />
                            )}
                          </button>
                          {isOpen && (
                            <ul className="chunks-list">
                              {chunks.map((c) => (
                                <li key={c.id}>
                                  <span className="mono-tag">
                                    cos {formatScore(c.cosine_similarity)}
                                  </span>
                                  <span>{c.fact_text}</span>
                                  <span className="chunk-date">
                                    {formatShortDate(c.created_at)}
                                  </span>
                                </li>
                              ))}
                            </ul>
                          )}
                        </div>
                      )}
                    </div>
                  </div>
                );
              })
            )}
          </div>
        </section>

        {/* Right: Bi-temporal Memory + Live Inspector */}
        <section
          className="panel panel-bitemporal"
          aria-label="Memoria Bi-temporal"
        >
          <div className="panel-header">
            <div className="panel-title-group">
              <GitBranch size={17} className="icon-cobalt" />
              <div>
                <h2>Memoria Bi-Temporal</h2>
                <p>Reconciliación Pydantic + Decaimiento Exponencial</p>
              </div>
            </div>
            <div className="panel-counts">
              <span className="badge badge-active">
                {factsData?.active_count ?? 0} ACTIVE
              </span>
              <span className="badge badge-superseded">
                {factsData?.superseded_count ?? 0} SUPERSEDED
              </span>
            </div>
          </div>

          <div className="chat-feed">
            {turns.length === 0 ? (
              <div className="empty-chat">
                Aquí verás la respuesta filtrada por vigencia temporal y el
                inspector en vivo de <code>facts</code>.
              </div>
            ) : (
              turns.map((turn) => (
                <div key={turn.id} className="chat-turn">
                  <div className="msg-user">
                    <span className="msg-day">Día {turn.simulatedDay}</span>
                    <span>{turn.userMessage}</span>
                  </div>
                  <div className="msg-assistant msg-assistant-cobalt">
                    <div className="intent-row">
                      <span className="badge badge-intent">
                        {turn.response.bitemporal.temporal_intent}
                      </span>
                      <span className="intent-reason">
                        {turn.response.bitemporal.temporal_reason}
                      </span>
                    </div>
                    <p>{turn.response.bitemporal.answer}</p>
                  </div>
                </div>
              ))
            )}
          </div>

          {/* Live Reconciler Action + Decay Score + Facts Inspector */}
          <div className="inspector-box">
            <div className="inspector-title">
              <Database size={14} />
              <span>Inspector en vivo (`facts` de {user.username})</span>
            </div>

            {lastActions.length > 0 && (
              <div className="reconciler-strip">
                <span className="strip-label">Última reconciliación:</span>
                {lastActions.map((act, idx) => (
                  <div key={idx} className="reconciler-chip">
                    <span
                      className={`action-tag action-${act.action.toLowerCase()}`}
                    >
                      {act.action}
                    </span>
                    {act.superseded_fact_text && (
                      <>
                        <s className="muted-text">{act.superseded_fact_text}</s>
                        <ArrowRight size={12} />
                      </>
                    )}
                    <span>{act.new_fact}</span>
                  </div>
                ))}
              </div>
            )}

            {lastRetrieved.length > 0 && (
              <div className="score-strip">
                <div className="strip-label">
                  Score de decaimiento (última consulta): 0.6·Sim + 0.3·Decay +
                  0.1·Imp
                </div>
                <div className="score-cards">
                  {lastRetrieved.map((item) => (
                    <div key={item.id} className="score-item">
                      <div className="score-item-top">
                        <span
                          className={`badge ${
                            item.status === 'ACTIVE'
                              ? 'badge-active'
                              : 'badge-superseded'
                          }`}
                        >
                          {item.status}
                        </span>
                        <span className="mono-tag">
                          Score {formatScore(item.final_score)}
                        </span>
                      </div>
                      <div className="score-item-text">{item.fact_text}</div>
                      <div className="score-metrics">
                        <span>Sim: {formatScore(item.cosine_similarity)}</span>
                        <span>Decay: {formatScore(item.temporal_decay)}</span>
                        <span>Imp: {formatScore(item.importance)}</span>
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            )}

            <div className="table-scroll">
              <table className="facts-table">
                <thead>
                  <tr>
                    <th>Estado</th>
                    <th>Hecho</th>
                    <th>Vigencia</th>
                    <th>Imp</th>
                  </tr>
                </thead>
                <tbody>
                  {factsData?.facts.length ? (
                    factsData.facts.map((fact) => (
                      <tr key={fact.id}>
                        <td>
                          <span
                            className={`badge ${
                              fact.status === 'ACTIVE'
                                ? 'badge-active'
                                : 'badge-superseded'
                            }`}
                          >
                            {fact.status}
                          </span>
                        </td>
                        <td
                          className={
                            fact.status === 'SUPERSEDED' ? 'superseded-text' : ''
                          }
                        >
                          {fact.fact_text}
                        </td>
                        <td className="date-cell">
                          {formatShortDate(fact.valid_from)} →{' '}
                          {fact.valid_until
                            ? formatShortDate(fact.valid_until)
                            : 'Vigente'}
                        </td>
                        <td className="mono-cell">
                          {formatScore(fact.importance)}
                        </td>
                      </tr>
                    ))
                  ) : (
                    <tr>
                      <td colSpan={4} className="empty-table">
                        Sin hechos registrados para {user.username}.
                      </td>
                    </tr>
                  )}
                </tbody>
              </table>
            </div>
          </div>
        </section>
      </main>

      {/* Single Footer Input */}
      <footer className="composer-footer">
        <form onSubmit={handleFormSubmit} className="composer-form">
          <input
            type="text"
            aria-label="Mensaje para comparar ambos motores"
            placeholder={`Día ${simDay} (${formatShortDate(simulatedDateIso)}) — Escribe un hecho o una pregunta…`}
            value={input}
            disabled={busy}
            onChange={(e) => setInput(e.target.value)}
          />
          <Button type="submit" disabled={busy || !input.trim()}>
            {busy ? (
              <>
                <Loader2 size={15} className="spin" /> Procesando…
              </>
            ) : (
              <>
                <Send size={15} /> Enviar a Ambos
              </>
            )}
          </Button>
        </form>
      </footer>
    </div>
  );
}
