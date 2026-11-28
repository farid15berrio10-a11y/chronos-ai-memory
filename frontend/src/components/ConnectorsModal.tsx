import { useEffect, useState } from 'react';
import { Check, Copy, KeyRound, Plug, RefreshCw, Sparkles, X } from 'lucide-react';
import { Button } from '@/components/ui/button';
import {
  API_URL,
  createOrRotateApiKey,
  exportActiveContext,
  getApiKeyMeta,
  type ApiKeyMeta,
} from '@/lib/chronos-api';

interface ConnectorsModalProps {
  open: boolean;
  onClose: () => void;
}

export function ConnectorsModal({ open, onClose }: ConnectorsModalProps) {
  const [meta, setMeta] = useState<ApiKeyMeta | null>(null);
  const [rawKey, setRawKey] = useState<string | null>(null);
  const [contextPrompt, setContextPrompt] = useState<string>('');
  const [tab, setTab] = useState<'mcp' | 'openai' | 'rest'>('mcp');
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!open) return;
    setError(null);
    Promise.all([getApiKeyMeta(), exportActiveContext()])
      .then(([keyInfo, ctx]) => {
        setMeta(keyInfo);
        setContextPrompt(ctx.system_prompt);
      })
      .catch((err) => {
        setError(err instanceof Error ? err.message : 'No se pudo cargar la configuración.');
      });
  }, [open]);

  if (!open) return null;

  const origin = typeof window !== 'undefined' ? window.location.origin : 'http://localhost:5173';
  const baseEndpoint = API_URL.startsWith('http') ? API_URL : `${origin}${API_URL}`;
  const keyPlaceholder = rawKey ?? meta?.key_preview ?? 'cm_live_GENERA_TU_KEY';

  function copyText(id: string, text: string) {
    navigator.clipboard.writeText(text).then(() => {
      setCopiedId(id);
      setTimeout(() => setCopiedId((curr) => (curr === id ? null : curr)), 2000);
    });
  }

  async function handleGenerateKey() {
    if (busy) return;
    setBusy(true);
    setError(null);
    try {
      const created = await createOrRotateApiKey();
      setRawKey(created.api_key);
      setMeta({
        has_key: true,
        key_preview: created.key_preview,
        created_at: created.created_at,
      });
    } catch (err) {
      setError(err instanceof Error ? err.message : 'No se pudo generar la API key.');
    } finally {
      setBusy(false);
    }
  }

  const mcpSnippet = JSON.stringify(
    {
      mcpServers: {
        chronosMem: {
          url: `${baseEndpoint}/mcp`,
          headers: {
            Authorization: `Bearer ${keyPlaceholder}`,
          },
        },
      },
    },
    null,
    2,
  );

  const openaiSnippet = `from openai import OpenAI

client = OpenAI(
    base_url="${baseEndpoint}/v1",
    api_key="${keyPlaceholder}",
)

# ChronosMem extrae hechos, reconcilia contradicciones e inyecta contexto automáticamente
resp = client.chat.completions.create(
    model="chronos-mem",
    messages=[{"role": "user", "content": "¿Dónde vivo y cuál es mi proyecto prioritario?"}],
)
print(resp.choices[0].message.content)`;

  const restSnippet = `# 1. Guardar hechos esenciales desde cualquier chat/webhook
curl -X POST "${baseEndpoint}/v1/memory/remember" \\
  -H "Authorization: Bearer ${keyPlaceholder}" \\
  -H "Content-Type: application/json" \\
  -d '{"message": "Me mudé a Cartagena y mi presupuesto es $2,000"}'

# 2. Recuperar memoria bi-temporal antes de responder en otro chat
curl -X POST "${baseEndpoint}/v1/memory/recall" \\
  -H "Authorization: Bearer ${keyPlaceholder}" \\
  -H "Content-Type: application/json" \\
  -d '{"question": "¿Dónde vivía hace 48 días?"}'`;

  const activeSnippet =
    tab === 'mcp' ? mcpSnippet : tab === 'openai' ? openaiSnippet : restSnippet;

  return (
    <div className="modal-backdrop" role="dialog" aria-modal="true" aria-label="Conectar a Chats de IA">
      <div className="modal-card">
        <div className="modal-header">
          <div className="flex items-center gap-2">
            <Plug size={17} className="text-primary" />
            <div>
              <h3>Conectar Memoria a Chats de IA</h3>
              <p>Usa ChronosMem como cerebro externo en ChatGPT, Claude, Cursor o agentes.</p>
            </div>
          </div>
          <Button variant="ghost" size="icon" onClick={onClose} aria-label="Cerrar">
            <X size={16} />
          </Button>
        </div>

        {error && <div className="auth-error">{error}</div>}

        <div className="connector-section">
          <div className="connector-row">
            <div>
              <strong>1. Contexto esencial listo para pegar</strong>
              <p>Inyecta solo hechos vigentes sin contradicciones en ChatGPT / Gemini / Claude web.</p>
            </div>
            <Button
              disabled={!contextPrompt}
              onClick={() => copyText('context', contextPrompt)}
            >
              {copiedId === 'context' ? <Check size={14} /> : <Sparkles size={14} />}
              {copiedId === 'context' ? 'Copiado' : 'Copiar Contexto'}
            </Button>
          </div>
          <pre className="code-box compact">{contextPrompt || 'Cargando memoria vigente…'}</pre>
        </div>

        <div className="connector-section">
          <div className="connector-row">
            <div>
              <strong>2. API Key personal para IAs externas</strong>
              <p>
                {meta?.has_key
                  ? `Clave activa: ${meta.key_preview}`
                  : 'Genera una clave privada para conectar MCP, SDK o webhooks.'}
              </p>
            </div>
            <div className="action-group">
              {rawKey && (
                <Button variant="outline" onClick={() => copyText('key', rawKey)}>
                  {copiedId === 'key' ? <Check size={14} /> : <Copy size={14} />}
                  {copiedId === 'key' ? 'Copiada' : 'Copiar Key'}
                </Button>
              )}
              <Button variant="outline" disabled={busy} onClick={handleGenerateKey}>
                {busy ? <RefreshCw size={14} className="loading-icon" /> : <KeyRound size={14} />}
                {meta?.has_key ? 'Rotar Key' : 'Generar Key'}
              </Button>
            </div>
          </div>
          {rawKey && (
            <div className="key-reveal mono">{rawKey}</div>
          )}
        </div>

        <div className="connector-section">
          <div className="connector-tabs">
            <button
              type="button"
              className={`auth-tab ${tab === 'mcp' ? 'active' : ''}`}
              onClick={() => setTab('mcp')}
            >
              MCP (Claude / Cursor)
            </button>
            <button
              type="button"
              className={`auth-tab ${tab === 'openai' ? 'active' : ''}`}
              onClick={() => setTab('openai')}
            >
              OpenAI Proxy (/v1)
            </button>
            <button
              type="button"
              className={`auth-tab ${tab === 'rest' ? 'active' : ''}`}
              onClick={() => setTab('rest')}
            >
              REST / Custom GPT
            </button>
          </div>
          <div className="code-header">
            <span className="mono text-xs text-muted-foreground">
              {tab === 'mcp'
                ? 'Tools: remember_fact, recall_memory, list_active_facts'
                : tab === 'openai'
                  ? 'Compatible con SDK OpenAI, LangChain, CrewAI y Open WebUI'
                  : 'Endpoints REST: /v1/memory/remember y /v1/memory/recall'}
            </span>
            <Button
              variant="ghost"
              onClick={() => copyText('snippet', activeSnippet)}
            >
              {copiedId === 'snippet' ? <Check size={13} /> : <Copy size={13} />}
              {copiedId === 'snippet' ? 'Copiado' : 'Copiar'}
            </Button>
          </div>
          <pre className="code-box">{activeSnippet}</pre>
        </div>
      </div>
    </div>
  );
}
