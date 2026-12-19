/**
 * Custom hook for chat functionality
 */

import { useState, useCallback, useEffect, useRef } from 'react';
import type { Message, Session, WebSocketMessage } from '../types';
import { processQuery, processQueryWithStream, createSession, clearSession, StreamStatus } from '../services/api';
import { getWebSocketService, WebSocketService } from '../services/websocket';

interface UseChatOptions {
  useStreaming?: boolean;
  useStatusStream?: boolean;  // Use SSE for status updates
  onError?: (error: Error) => void;
}

interface ProcessingStatus {
  stage: string;
  message: string;
  progress: number;
}

interface UseChatReturn {
  messages: Message[];
  session: Session | null;
  isLoading: boolean;
  isConnected: boolean;
  error: string | null;
  processingStatus: ProcessingStatus | null;
  sendMessage: (content: string) => Promise<void>;
  startNewSession: () => Promise<void>;
  clearHistory: () => Promise<void>;
}

export function useChat(options: UseChatOptions = {}): UseChatReturn {
  const { useStreaming = false, useStatusStream = true, onError } = options;  // Default to REST API with status stream

  const [messages, setMessages] = useState<Message[]>([]);
  const [session, setSession] = useState<Session | null>(null);
  const [isLoading, setIsLoading] = useState(false);
  const [isConnected, setIsConnected] = useState(!useStreaming);  // REST API mode is always "connected" if backend is up
  const [error, setError] = useState<string | null>(null);
  const [processingStatus, setProcessingStatus] = useState<ProcessingStatus | null>(null);

  const wsRef = useRef<WebSocketService | null>(null);
  const streamingMessageRef = useRef<string>('');
  const currentQueryIdRef = useRef<string | null>(null);

  // For REST API mode, check connectivity via health endpoint
  useEffect(() => {
    if (!useStreaming) {
      // In REST mode, consider connected if we can reach the API
      const checkConnection = async () => {
        try {
          const response = await fetch(`${import.meta.env.VITE_API_URL || 'http://localhost:8000'}/health/live`);
          setIsConnected(response.ok);
        } catch {
          setIsConnected(false);
        }
      };
      checkConnection();
      const interval = setInterval(checkConnection, 30000);
      return () => clearInterval(interval);
    }
  }, [useStreaming]);

  // Initialize WebSocket connection
  useEffect(() => {
    if (useStreaming) {
      const ws = getWebSocketService();
      wsRef.current = ws;

      const unsubConnect = ws.onConnect(() => {
        setIsConnected(true);
        setError(null);
      });

      const unsubDisconnect = ws.onDisconnect(() => {
        setIsConnected(false);
      });

      const unsubError = ws.onError(() => {
        setError('Connection error');
      });

      const unsubMessage = ws.onMessage((message: WebSocketMessage) => {
        handleWebSocketMessage(message);
      });

      ws.connect().catch((err) => {
        console.error('WebSocket connection failed:', err);
        setError('Failed to connect');
      });

      return () => {
        unsubConnect();
        unsubDisconnect();
        unsubError();
        unsubMessage();
      };
    }
  }, [useStreaming]);

  // Handle incoming WebSocket messages
  const handleWebSocketMessage = useCallback((message: WebSocketMessage) => {
    switch (message.type) {
      case 'ack':
        currentQueryIdRef.current = message.query_id || null;
        streamingMessageRef.current = '';
        break;

      case 'chunk':
        if (message.content) {
          streamingMessageRef.current += message.content;
          setMessages((prev) => {
            const lastMessage = prev[prev.length - 1];
            if (lastMessage?.isStreaming) {
              return [
                ...prev.slice(0, -1),
                { ...lastMessage, content: streamingMessageRef.current },
              ];
            }
            return prev;
          });
        }
        break;

      case 'done':
        setMessages((prev) => {
          const lastMessage = prev[prev.length - 1];
          if (lastMessage?.isStreaming) {
            return [
              ...prev.slice(0, -1),
              { ...lastMessage, isStreaming: false },
            ];
          }
          return prev;
        });
        setIsLoading(false);
        currentQueryIdRef.current = null;
        break;

      case 'error':
        setError(message.error || 'An error occurred');
        setIsLoading(false);
        setMessages((prev) => {
          const lastMessage = prev[prev.length - 1];
          if (lastMessage?.isStreaming) {
            return prev.slice(0, -1);
          }
          return prev;
        });
        break;

      case 'warning':
        if (message.warning) {
          setMessages((prev) => {
            const lastMessage = prev[prev.length - 1];
            if (lastMessage?.isStreaming) {
              const warnings = lastMessage.warnings || [];
              return [
                ...prev.slice(0, -1),
                { ...lastMessage, warnings: [...warnings, message.warning!] },
              ];
            }
            return prev;
          });
        }
        break;

      case 'citation':
        if (message.citation) {
          setMessages((prev) => {
            const lastMessage = prev[prev.length - 1];
            if (lastMessage?.isStreaming) {
              const citations = lastMessage.citations || [];
              return [
                ...prev.slice(0, -1),
                { ...lastMessage, citations: [...citations, message.citation!] },
              ];
            }
            return prev;
          });
        }
        break;

      case 'pong':
        // Ping response - connection is alive
        break;
    }
  }, []);

  // Send message
  const sendMessage = useCallback(
    async (content: string) => {
      if (!content.trim()) return;

      setError(null);
      setIsLoading(true);

      // Add user message
      const userMessage: Message = {
        id: `msg-${Date.now()}`,
        role: 'user',
        content,
        timestamp: new Date(),
      };
      setMessages((prev) => [...prev, userMessage]);

      try {
        if (useStreaming && wsRef.current?.isConnected) {
          // Add placeholder for streaming response
          const assistantMessage: Message = {
            id: `msg-${Date.now()}-response`,
            role: 'assistant',
            content: '',
            timestamp: new Date(),
            isStreaming: true,
          };
          setMessages((prev) => [...prev, assistantMessage]);

          wsRef.current.sendQuery(content, session?.id);
        } else if (useStatusStream) {
          // Use SSE streaming for status updates
          const response = await processQueryWithStream(
            {
              query: content,
              session_id: session?.id,
              include_citations: true,
            },
            (status: StreamStatus) => {
              if (status.type === 'status') {
                setProcessingStatus({
                  stage: status.stage || '',
                  message: status.message || '',
                  progress: status.progress || 0,
                });
              } else if (status.type === 'error') {
                setError(status.message || 'An error occurred');
                setIsLoading(false);
                setProcessingStatus(null);
              }
            }
          );

          setProcessingStatus(null);

          if (response) {
            const assistantMessage: Message = {
              id: response.query_id,
              role: 'assistant',
              content: response.content,
              timestamp: new Date(response.timestamp),
              warnings: response.warnings,
              executionTime: response.execution_time_ms,
            };
            setMessages((prev) => [...prev, assistantMessage]);
          }
          setIsLoading(false);
        } else {
          // Use REST API (no status updates)
          const response = await processQuery({
            query: content,
            session_id: session?.id,
            include_citations: true,
          });

          const assistantMessage: Message = {
            id: response.query_id,
            role: 'assistant',
            content: response.content,
            timestamp: new Date(response.timestamp),
            route: response.route,
            citations: response.citations,
            warnings: response.warnings,
            drugNames: response.drug_names,
            executionTime: response.execution_time_ms,
          };
          setMessages((prev) => [...prev, assistantMessage]);
          setIsLoading(false);
        }
      } catch (err) {
        const errorMessage = err instanceof Error ? err.message : 'Failed to send message';
        setError(errorMessage);
        setIsLoading(false);
        onError?.(err instanceof Error ? err : new Error(errorMessage));
      }
    },
    [session, useStreaming, onError]
  );

  // Start new session
  const startNewSession = useCallback(async () => {
    try {
      setError(null);
      const response = await createSession();
      setSession({
        id: response.session_id,
        createdAt: new Date(response.created_at),
        lastAccessed: new Date(response.last_accessed),
        turnCount: response.turn_count,
        drugMentions: response.drug_mentions,
      });
      setMessages([]);
    } catch (err) {
      const errorMessage = err instanceof Error ? err.message : 'Failed to create session';
      setError(errorMessage);
      onError?.(err instanceof Error ? err : new Error(errorMessage));
    }
  }, [onError]);

  // Clear chat history
  const clearHistory = useCallback(async () => {
    if (!session?.id) return;

    try {
      setError(null);
      await clearSession(session.id);
      setMessages([]);
    } catch (err) {
      const errorMessage = err instanceof Error ? err.message : 'Failed to clear history';
      setError(errorMessage);
      onError?.(err instanceof Error ? err : new Error(errorMessage));
    }
  }, [session, onError]);

  return {
    messages,
    session,
    isLoading,
    isConnected,
    error,
    processingStatus,
    sendMessage,
    startNewSession,
    clearHistory,
  };
}
