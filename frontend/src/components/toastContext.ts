import { createContext, useContext } from 'react';

export type ToastTone = 'ok' | 'warn' | 'bad' | 'info';
export type ShowToast = (title: string, body?: string, tone?: ToastTone) => void;

export const ToastContext = createContext<ShowToast>(() => {});

/** Announce a server-confirmed outcome (never an optimistic success). */
export function useToast(): ShowToast {
  return useContext(ToastContext);
}
