/**
 * Message bubble component
 */

import React from 'react';
import ReactMarkdown from 'react-markdown';
import rehypeRaw from 'rehype-raw';
import remarkGfm from 'remark-gfm';
import {
  User,
  Bot,
  ThumbsUp,
  ThumbsDown,
  Clock,
  AlertTriangle,
  BookOpen,
  Pill,
} from 'lucide-react';
import type { Message, Citation } from '../types';

interface MessageBubbleProps {
  message: Message;
  onFeedback?: (messageId: string, helpful: boolean) => void;
}

export const MessageBubble: React.FC<MessageBubbleProps> = ({
  message,
  onFeedback,
}) => {
  const isUser = message.role === 'user';
  const isSystem = message.role === 'system';

  if (isSystem) {
    return (
      <div className="flex justify-center my-4 animate-fade-in">
        <div className="message-system px-4 py-2 max-w-md">
          {message.content}
        </div>
      </div>
    );
  }

  return (
    <div
      className={`flex ${isUser ? 'justify-end' : 'justify-start'} mb-4 animate-fade-in`}
    >
      <div
        className={`flex ${isUser ? 'flex-row-reverse' : 'flex-row'} items-start max-w-[85%] space-x-3`}
      >
        {/* Avatar */}
        <div
          className={`flex-shrink-0 w-8 h-8 rounded-full flex items-center justify-center ${
            isUser ? 'bg-medical ml-3' : 'bg-gray-200 mr-3'
          }`}
        >
          {isUser ? (
            <User className="w-4 h-4 text-white" />
          ) : (
            <Bot className="w-4 h-4 text-gray-600" />
          )}
        </div>

        {/* Message Content */}
        <div className="flex flex-col">
          <div
            className={`px-4 py-3 ${
              isUser ? 'message-user' : 'message-assistant'
            }`}
          >
            {/* Streaming Indicator */}
            {message.isStreaming && !message.content && (
              <div className="typing-indicator">
                <span></span>
                <span></span>
                <span></span>
              </div>
            )}

            {/* Message Text */}
            {message.content && (
              <div className={`markdown-content ${isUser ? 'text-white' : 'text-gray-800'}`}>
                <ReactMarkdown
                  remarkPlugins={[remarkGfm]}
                  rehypePlugins={[rehypeRaw]}
                  components={{
                    table: ({ children }) => (
                      <table className="min-w-full border-collapse border border-gray-300 my-2">
                        {children}
                      </table>
                    ),
                    th: ({ children }) => (
                      <th className="border border-gray-300 bg-gray-100 px-3 py-2 text-left font-semibold">
                        {children}
                      </th>
                    ),
                    td: ({ children }) => (
                      <td className="border border-gray-300 px-3 py-2">
                        {children}
                      </td>
                    ),
                  }}
                >
                  {message.content}
                </ReactMarkdown>
              </div>
            )}

            {/* Streaming cursor */}
            {message.isStreaming && message.content && (
              <span className="inline-block w-2 h-4 bg-gray-400 animate-pulse ml-1" />
            )}
          </div>

          {/* Warnings */}
          {message.warnings && message.warnings.length > 0 && (
            <div className="mt-2 space-y-1">
              {message.warnings.map((warning, index) => (
                <div
                  key={index}
                  className="flex items-start space-x-2 bg-warning-light text-warning-dark px-3 py-2 rounded-lg text-sm"
                >
                  <AlertTriangle className="w-4 h-4 flex-shrink-0 mt-0.5" />
                  <span>{warning}</span>
                </div>
              ))}
            </div>
          )}

          {/* Drug Names */}
          {message.drugNames && message.drugNames.length > 0 && (
            <div className="mt-2 flex flex-wrap gap-1">
              {message.drugNames.map((drug, index) => (
                <span
                  key={index}
                  className="inline-flex items-center space-x-1 px-2 py-1 bg-primary-100 text-primary-800 rounded-full text-xs"
                >
                  <Pill className="w-3 h-3" />
                  <span>{drug}</span>
                </span>
              ))}
            </div>
          )}

          {/* Citations */}
          {message.citations && message.citations.length > 0 && (
            <div className="mt-2">
              <CitationList citations={message.citations} />
            </div>
          )}

          {/* Metadata Footer */}
          {!isUser && !message.isStreaming && (
            <div className="flex items-center justify-between mt-2 text-xs text-gray-500">
              <div className="flex items-center space-x-3">
                {message.route && (
                  <span className="badge-primary capitalize">
                    {message.route.replace('_', ' ')}
                  </span>
                )}
                {message.executionTime && (
                  <span className="flex items-center space-x-1">
                    <Clock className="w-3 h-3" />
                    <span>{Math.round(message.executionTime)}ms</span>
                  </span>
                )}
              </div>

              {/* Feedback Buttons */}
              {onFeedback && (
                <div className="flex items-center space-x-1">
                  <button
                    onClick={() => onFeedback(message.id, true)}
                    className="p-1 hover:bg-gray-100 rounded transition-colors"
                    aria-label="Helpful"
                  >
                    <ThumbsUp className="w-4 h-4" />
                  </button>
                  <button
                    onClick={() => onFeedback(message.id, false)}
                    className="p-1 hover:bg-gray-100 rounded transition-colors"
                    aria-label="Not helpful"
                  >
                    <ThumbsDown className="w-4 h-4" />
                  </button>
                </div>
              )}
            </div>
          )}
        </div>
      </div>
    </div>
  );
};

// Citation List Component
interface CitationListProps {
  citations: Citation[];
}

const CitationList: React.FC<CitationListProps> = ({ citations }) => {
  const [expanded, setExpanded] = React.useState(false);

  const displayCitations = expanded ? citations : citations.slice(0, 2);

  return (
    <div className="space-y-1">
      <div className="flex items-center space-x-1 text-xs text-gray-500">
        <BookOpen className="w-3 h-3" />
        <span>Sources ({citations.length})</span>
      </div>
      <div className="space-y-1">
        {displayCitations.map((citation, index) => (
          <div
            key={index}
            className="flex items-start space-x-2 bg-gray-50 px-2 py-1.5 rounded text-xs"
          >
            <span className="font-medium text-gray-500">[{index + 1}]</span>
            <div className="flex-1">
              <span className="font-medium text-gray-700">
                {citation.source}
              </span>
              {citation.title && (
                <span className="text-gray-500">: {citation.title}</span>
              )}
              {citation.url && (
                <a
                  href={citation.url}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="ml-1 text-medical hover:underline"
                >
                  View
                </a>
              )}
            </div>
            <span className="text-gray-400">
              {Math.round(citation.confidence * 100)}%
            </span>
          </div>
        ))}
      </div>
      {citations.length > 2 && (
        <button
          onClick={() => setExpanded(!expanded)}
          className="text-xs text-medical hover:underline"
        >
          {expanded ? 'Show less' : `Show ${citations.length - 2} more`}
        </button>
      )}
    </div>
  );
};
