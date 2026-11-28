import type { ButtonHTMLAttributes } from 'react';

export type ButtonVariant = 'default' | 'outline' | 'ghost' | 'memory' | 'quick';
export type ButtonSize = 'default' | 'icon';

interface ButtonProps extends ButtonHTMLAttributes<HTMLButtonElement> {
  variant?: ButtonVariant;
  size?: ButtonSize;
}

export function Button({
  variant = 'default',
  size = 'default',
  className = '',
  type = 'button',
  ...props
}: ButtonProps) {
  return (
    <button
      type={type}
      className={`btn btn-${variant} btn-size-${size} ${className}`.trim()}
      {...props}
    />
  );
}
