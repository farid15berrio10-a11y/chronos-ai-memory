import { useState, type FormEvent } from 'react';
import { Clock3, Lock, LogIn, Mail, User, UserPlus } from 'lucide-react';
import { Button } from '@/components/ui/button';
import {
  loginUser,
  registerUser,
  setStoredToken,
  type UserPublic,
} from '@/lib/chronos-api';

interface AuthViewProps {
  onAuthenticated: (user: UserPublic) => void;
}

export function AuthView({ onAuthenticated }: AuthViewProps) {
  const [mode, setMode] = useState<'login' | 'register'>('login');
  const [username, setUsername] = useState('');
  const [email, setEmail] = useState('');
  const [identifier, setIdentifier] = useState('');
  const [password, setPassword] = useState('');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function handleSubmit(event: FormEvent) {
    event.preventDefault();
    if (loading) return;
    setLoading(true);
    setError(null);

    try {
      const res =
        mode === 'register'
          ? await registerUser(username.trim(), email.trim(), password)
          : await loginUser(identifier.trim(), password);

      setStoredToken(res.access_token);
      onAuthenticated(res.user);
    } catch (err) {
      setError(
        err instanceof Error ? err.message : 'Error de autenticación.',
      );
    } finally {
      setLoading(false);
    }
  }

  async function handleDemoAccess() {
    if (loading) return;
    setLoading(true);
    setError(null);
    try {
      try {
        const res = await loginUser('demo_juez', 'demo1234');
        setStoredToken(res.access_token);
        onAuthenticated(res.user);
      } catch {
        const res = await registerUser(
          'demo_juez',
          'demo@chronosmem.local',
          'demo1234',
        );
        setStoredToken(res.access_token);
        onAuthenticated(res.user);
      }
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : 'No se pudo conectar con el backend.',
      );
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="auth-shell">
      <div className="auth-card">
        <div className="auth-brand">
          <div className="brand-mark">
            <Clock3 size={20} strokeWidth={1.8} />
          </div>
          <div>
            <div className="brand-title">ChronosMem</div>
            <div className="brand-subtitle">
              Memoria Bi-Temporal con Reconciliación Automática
            </div>
          </div>
        </div>

        <div className="auth-tabs" role="tablist">
          <button
            type="button"
            role="tab"
            aria-selected={mode === 'login'}
            className={`auth-tab ${mode === 'login' ? 'active' : ''}`}
            onClick={() => {
              setMode('login');
              setError(null);
            }}
          >
            <LogIn size={14} /> Iniciar Sesión
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={mode === 'register'}
            className={`auth-tab ${mode === 'register' ? 'active' : ''}`}
            onClick={() => {
              setMode('register');
              setError(null);
            }}
          >
            <UserPlus size={14} /> Crear Cuenta
          </button>
        </div>

        <form onSubmit={handleSubmit} className="auth-form">
          {mode === 'register' ? (
            <>
              <label className="field">
                <span>Usuario</span>
                <div className="field-input">
                  <User size={15} />
                  <input
                    type="text"
                    required
                    minLength={3}
                    maxLength={32}
                    placeholder="ej. farid_dev"
                    value={username}
                    onChange={(e) => setUsername(e.target.value)}
                  />
                </div>
              </label>
              <label className="field">
                <span>Correo electrónico</span>
                <div className="field-input">
                  <Mail size={15} />
                  <input
                    type="email"
                    required
                    placeholder="tu@correo.com"
                    value={email}
                    onChange={(e) => setEmail(e.target.value)}
                  />
                </div>
              </label>
            </>
          ) : (
            <label className="field">
              <span>Usuario o correo electrónico</span>
              <div className="field-input">
                <User size={15} />
                <input
                  type="text"
                  required
                  minLength={3}
                  placeholder="farid_dev o tu@correo.com"
                  value={identifier}
                  onChange={(e) => setIdentifier(e.target.value)}
                />
              </div>
            </label>
          )}

          <label className="field">
            <span>Contraseña</span>
            <div className="field-input">
              <Lock size={15} />
              <input
                type="password"
                required
                minLength={6}
                placeholder="Mínimo 6 caracteres"
                value={password}
                onChange={(e) => setPassword(e.target.value)}
              />
            </div>
          </label>

          {error && (
            <div className="auth-error" role="alert">
              {error}
            </div>
          )}

          <Button type="submit" disabled={loading} className="auth-submit">
            {loading
              ? 'Procesando…'
              : mode === 'register'
                ? 'Crear Cuenta y Entrar'
                : 'Entrar al Laboratorio'}
          </Button>
          <Button
            type="button"
            variant="outline"
            disabled={loading}
            onClick={handleDemoAccess}
            className="auth-submit"
          >
            Acceso Rápido para Jueces (demo_juez)
          </Button>
        </form>

        <p className="auth-footnote">
          Cada cuenta tiene su propia memoria aislada por <code>user_id</code>{' '}
          (JWT + bcrypt).
        </p>
      </div>
    </div>
  );
}
