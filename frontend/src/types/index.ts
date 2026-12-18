/**
 * Type definitions for Medical Intelligence Frontend
 */

// =============================================================================
// API Types
// =============================================================================

export interface QueryRequest {
  query: string;
  session_id?: string;
  include_citations?: boolean;
  include_debug?: boolean;
}

export interface Citation {
  source: string;
  title?: string;
  content?: string;
  url?: string;
  confidence: number;
}

export interface AgentResult {
  agent_type: string;
  content: string;
  confidence: number;
  execution_time_ms: number;
}

export type RouteType =
  | 'medical_literature'
  | 'drug_safety'
  | 'clinical_decision'
  | 'chat'
  | 'multi_agent';

export interface QueryResponse {
  query_id: string;
  content: string;
  query: string;
  route?: RouteType;
  drug_names: string[];
  citations: Citation[];
  warnings: string[];
  session_id?: string;
  agent_results?: AgentResult[];
  execution_time_ms: number;
  timestamp: string;
}

export interface SessionResponse {
  session_id: string;
  created_at: string;
  last_accessed: string;
  turn_count: number;
  drug_mentions: string[];
}

export interface ConversationTurn {
  role: 'user' | 'assistant' | 'system';
  content: string;
  timestamp: string;
}

export interface ConversationHistory {
  session_id: string;
  turns: ConversationTurn[];
  total_turns: number;
}

export interface HealthResponse {
  status: 'healthy' | 'degraded' | 'unhealthy';
  version: string;
  timestamp: string;
  components: Record<string, boolean>;
}

export interface FeedbackRequest {
  query_id: string;
  rating?: number;
  helpful?: boolean;
  comment?: string;
}

// =============================================================================
// WebSocket Types
// =============================================================================

export type WebSocketMessageType =
  | 'query'
  | 'ack'
  | 'chunk'
  | 'citation'
  | 'warning'
  | 'metadata'
  | 'done'
  | 'error'
  | 'ping'
  | 'pong';

export interface WebSocketMessage {
  type: WebSocketMessageType;
  query_id?: string;
  content?: string;
  node?: string;
  citation?: Citation;
  warning?: string;
  metadata?: Record<string, unknown>;
  error?: string;
  session_id?: string;
  message?: string;
}

export interface WebSocketQueryMessage {
  type: 'query';
  query: string;
  session_id?: string;
}

// =============================================================================
// UI Types
// =============================================================================

export interface Message {
  id: string;
  role: 'user' | 'assistant' | 'system';
  content: string;
  timestamp: Date;
  route?: RouteType;
  citations?: Citation[];
  warnings?: string[];
  drugNames?: string[];
  isStreaming?: boolean;
  executionTime?: number;
}

export interface Session {
  id: string;
  createdAt: Date;
  lastAccessed: Date;
  turnCount: number;
  drugMentions: string[];
}

export interface AppState {
  messages: Message[];
  currentSession: Session | null;
  isLoading: boolean;
  isConnected: boolean;
  error: string | null;
}

// =============================================================================
// Component Props Types
// =============================================================================

export interface ChatInputProps {
  onSend: (message: string) => void;
  disabled?: boolean;
  placeholder?: string;
}

export interface MessageProps {
  message: Message;
  onFeedback?: (queryId: string, helpful: boolean) => void;
}

export interface CitationCardProps {
  citation: Citation;
  index: number;
}

export interface WarningBannerProps {
  warnings: string[];
}

export interface DrugTagProps {
  name: string;
  onClick?: (name: string) => void;
}

export interface SessionPanelProps {
  session: Session | null;
  onNewSession: () => void;
  onClearHistory: () => void;
}
