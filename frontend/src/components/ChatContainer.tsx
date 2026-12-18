/**
 * Main chat container component
 */

import React, { useRef, useEffect } from 'react';
import { MessageBubble } from './MessageBubble';
import { ChatInput } from './ChatInput';
import { WelcomeScreen } from './WelcomeScreen';
import type { Message } from '../types';

interface ProcessingStatus {
  stage: string;
  message: string;
  progress: number;
}

interface ChatContainerProps {
  messages: Message[];
  isLoading: boolean;
  processingStatus?: ProcessingStatus | null;
  onSendMessage: (message: string) => void;
  onFeedback?: (messageId: string, helpful: boolean) => void;
  onExampleClick?: (example: string) => void;
}

const ProcessingIndicator: React.FC<{ status: ProcessingStatus }> = ({ status }) => {
  const stageIcons: Record<string, string> = {
    started: '🚀',
    safety_analysis: '🛡️',
    entity_extraction: '🔍',
    routing: '🔀',
    retrieval: '📚',
    drug_safety: '💊',
    clinical_decision: '🏥',
    synthesis: '✨',
    formatting: '📝',
    complete: '✅',
  };

  return (
    <div className="max-w-3xl mx-auto">
      <div className="bg-blue-50 border border-blue-200 rounded-lg p-4 mb-4">
        <div className="flex items-center gap-3 mb-2">
          <span className="text-2xl">{stageIcons[status.stage] || '⏳'}</span>
          <div className="flex-1">
            <div className="text-sm font-medium text-blue-900">{status.message}</div>
            <div className="text-xs text-blue-600 capitalize">{status.stage.replace('_', ' ')}</div>
          </div>
          <div className="text-sm font-bold text-blue-700">{status.progress}%</div>
        </div>
        <div className="w-full bg-blue-200 rounded-full h-2">
          <div
            className="bg-blue-600 h-2 rounded-full transition-all duration-300"
            style={{ width: `${status.progress}%` }}
          />
        </div>
      </div>
    </div>
  );
};

export const ChatContainer: React.FC<ChatContainerProps> = ({
  messages,
  isLoading,
  processingStatus,
  onSendMessage,
  onFeedback,
  onExampleClick,
}) => {
  const messagesEndRef = useRef<HTMLDivElement>(null);

  // Auto-scroll to bottom
  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages, processingStatus]);

  return (
    <div className="flex flex-col h-full">
      {/* Messages Area */}
      <div className="flex-1 overflow-y-auto scrollbar-thin px-4 py-6">
        {messages.length === 0 && !isLoading ? (
          <WelcomeScreen onExampleClick={onExampleClick} />
        ) : (
          <div className="max-w-3xl mx-auto space-y-4">
            {messages.map((message) => (
              <MessageBubble
                key={message.id}
                message={message}
                onFeedback={onFeedback}
              />
            ))}
            {/* Processing Status Indicator */}
            {isLoading && processingStatus && (
              <ProcessingIndicator status={processingStatus} />
            )}
            {/* Simple loading indicator when no status */}
            {isLoading && !processingStatus && (
              <div className="max-w-3xl mx-auto">
                <div className="bg-gray-100 rounded-lg p-4 flex items-center gap-3">
                  <div className="animate-spin h-5 w-5 border-2 border-blue-500 border-t-transparent rounded-full" />
                  <span className="text-gray-600">Processing your query...</span>
                </div>
              </div>
            )}
            <div ref={messagesEndRef} />
          </div>
        )}
      </div>

      {/* Input Area */}
      <div className="border-t border-gray-200 bg-gray-50 p-4">
        <div className="max-w-3xl mx-auto">
          <ChatInput
            onSend={onSendMessage}
            isLoading={isLoading}
            placeholder="Ask about medications, drug interactions, dosing..."
          />
        </div>
      </div>
    </div>
  );
};
