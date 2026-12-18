/**
 * Application context for global state management
 */

import React, { createContext, useContext, useReducer, useCallback } from 'react';
import type { Message, Session } from '../types';

// =============================================================================
// State Types
// =============================================================================

interface AppState {
  messages: Message[];
  session: Session | null;
  isLoading: boolean;
  isConnected: boolean;
  error: string | null;
  theme: 'light' | 'dark';
  sidebarCollapsed: boolean;
}

type AppAction =
  | { type: 'SET_MESSAGES'; payload: Message[] }
  | { type: 'ADD_MESSAGE'; payload: Message }
  | { type: 'UPDATE_MESSAGE'; payload: { id: string; updates: Partial<Message> } }
  | { type: 'SET_SESSION'; payload: Session | null }
  | { type: 'SET_LOADING'; payload: boolean }
  | { type: 'SET_CONNECTED'; payload: boolean }
  | { type: 'SET_ERROR'; payload: string | null }
  | { type: 'SET_THEME'; payload: 'light' | 'dark' }
  | { type: 'TOGGLE_SIDEBAR' }
  | { type: 'CLEAR_MESSAGES' }
  | { type: 'RESET' };

// =============================================================================
// Initial State
// =============================================================================

const initialState: AppState = {
  messages: [],
  session: null,
  isLoading: false,
  isConnected: false,
  error: null,
  theme: 'light',
  sidebarCollapsed: false,
};

// =============================================================================
// Reducer
// =============================================================================

function appReducer(state: AppState, action: AppAction): AppState {
  switch (action.type) {
    case 'SET_MESSAGES':
      return { ...state, messages: action.payload };

    case 'ADD_MESSAGE':
      return { ...state, messages: [...state.messages, action.payload] };

    case 'UPDATE_MESSAGE':
      return {
        ...state,
        messages: state.messages.map((msg) =>
          msg.id === action.payload.id
            ? { ...msg, ...action.payload.updates }
            : msg
        ),
      };

    case 'SET_SESSION':
      return { ...state, session: action.payload };

    case 'SET_LOADING':
      return { ...state, isLoading: action.payload };

    case 'SET_CONNECTED':
      return { ...state, isConnected: action.payload };

    case 'SET_ERROR':
      return { ...state, error: action.payload };

    case 'SET_THEME':
      return { ...state, theme: action.payload };

    case 'TOGGLE_SIDEBAR':
      return { ...state, sidebarCollapsed: !state.sidebarCollapsed };

    case 'CLEAR_MESSAGES':
      return { ...state, messages: [] };

    case 'RESET':
      return initialState;

    default:
      return state;
  }
}

// =============================================================================
// Context
// =============================================================================

interface AppContextValue {
  state: AppState;
  dispatch: React.Dispatch<AppAction>;
  actions: {
    setMessages: (messages: Message[]) => void;
    addMessage: (message: Message) => void;
    updateMessage: (id: string, updates: Partial<Message>) => void;
    setSession: (session: Session | null) => void;
    setLoading: (loading: boolean) => void;
    setConnected: (connected: boolean) => void;
    setError: (error: string | null) => void;
    setTheme: (theme: 'light' | 'dark') => void;
    toggleSidebar: () => void;
    clearMessages: () => void;
    reset: () => void;
  };
}

const AppContext = createContext<AppContextValue | null>(null);

// =============================================================================
// Provider
// =============================================================================

interface AppProviderProps {
  children: React.ReactNode;
}

export const AppProvider: React.FC<AppProviderProps> = ({ children }) => {
  const [state, dispatch] = useReducer(appReducer, initialState);

  const actions = {
    setMessages: useCallback((messages: Message[]) => {
      dispatch({ type: 'SET_MESSAGES', payload: messages });
    }, []),

    addMessage: useCallback((message: Message) => {
      dispatch({ type: 'ADD_MESSAGE', payload: message });
    }, []),

    updateMessage: useCallback((id: string, updates: Partial<Message>) => {
      dispatch({ type: 'UPDATE_MESSAGE', payload: { id, updates } });
    }, []),

    setSession: useCallback((session: Session | null) => {
      dispatch({ type: 'SET_SESSION', payload: session });
    }, []),

    setLoading: useCallback((loading: boolean) => {
      dispatch({ type: 'SET_LOADING', payload: loading });
    }, []),

    setConnected: useCallback((connected: boolean) => {
      dispatch({ type: 'SET_CONNECTED', payload: connected });
    }, []),

    setError: useCallback((error: string | null) => {
      dispatch({ type: 'SET_ERROR', payload: error });
    }, []),

    setTheme: useCallback((theme: 'light' | 'dark') => {
      dispatch({ type: 'SET_THEME', payload: theme });
    }, []),

    toggleSidebar: useCallback(() => {
      dispatch({ type: 'TOGGLE_SIDEBAR' });
    }, []),

    clearMessages: useCallback(() => {
      dispatch({ type: 'CLEAR_MESSAGES' });
    }, []),

    reset: useCallback(() => {
      dispatch({ type: 'RESET' });
    }, []),
  };

  return (
    <AppContext.Provider value={{ state, dispatch, actions }}>
      {children}
    </AppContext.Provider>
  );
};

// =============================================================================
// Hook
// =============================================================================

export function useAppContext(): AppContextValue {
  const context = useContext(AppContext);
  if (!context) {
    throw new Error('useAppContext must be used within AppProvider');
  }
  return context;
}

// =============================================================================
// Selectors
// =============================================================================

export const selectors = {
  getMessages: (state: AppState) => state.messages,
  getSession: (state: AppState) => state.session,
  isLoading: (state: AppState) => state.isLoading,
  isConnected: (state: AppState) => state.isConnected,
  getError: (state: AppState) => state.error,
  getTheme: (state: AppState) => state.theme,
  isSidebarCollapsed: (state: AppState) => state.sidebarCollapsed,
  getMessageCount: (state: AppState) => state.messages.length,
  hasSession: (state: AppState) => state.session !== null,
};
