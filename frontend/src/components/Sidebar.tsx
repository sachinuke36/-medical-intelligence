/**
 * Sidebar component with session info and examples
 */

import React, { useState, useEffect } from 'react';
import {
  Plus,
  Trash2,
  MessageSquare,
  Clock,
  Pill,
  ChevronDown,
  ChevronRight,
  Lightbulb,
} from 'lucide-react';
import type { Session } from '../types';
import { getQueryExamples } from '../services/api';

interface SidebarProps {
  session: Session | null;
  onNewSession: () => void;
  onClearHistory: () => void;
  onExampleClick: (example: string) => void;
  isCollapsed?: boolean;
  onToggleCollapse?: () => void;
}

export const Sidebar: React.FC<SidebarProps> = ({
  session,
  onNewSession,
  onClearHistory,
  onExampleClick,
  isCollapsed = false,
  onToggleCollapse,
}) => {
  const [examples, setExamples] = useState<Record<string, string[]>>({});
  const [expandedCategory, setExpandedCategory] = useState<string | null>(null);

  useEffect(() => {
    getQueryExamples()
      .then(setExamples)
      .catch(console.error);
  }, []);

  if (isCollapsed) {
    return (
      <div className="w-12 bg-gray-50 border-r border-gray-200 flex flex-col items-center py-4">
        <button
          onClick={onToggleCollapse}
          className="p-2 text-gray-500 hover:bg-gray-200 rounded-lg"
        >
          <ChevronRight className="w-5 h-5" />
        </button>
      </div>
    );
  }

  const categoryLabels: Record<string, string> = {
    medical_literature: 'Drug Information',
    drug_safety: 'Drug Safety',
    clinical_decision: 'Clinical Support',
    chat: 'General',
  };

  const categoryIcons: Record<string, React.ReactNode> = {
    medical_literature: <Pill className="w-4 h-4" />,
    drug_safety: <Pill className="w-4 h-4 text-warning" />,
    clinical_decision: <MessageSquare className="w-4 h-4" />,
    chat: <MessageSquare className="w-4 h-4" />,
  };

  return (
    <aside className="w-72 bg-gray-50 border-r border-gray-200 flex flex-col h-full">
      {/* Header */}
      <div className="p-4 border-b border-gray-200">
        <div className="flex items-center justify-between">
          <h2 className="font-semibold text-gray-700">Session</h2>
          {onToggleCollapse && (
            <button
              onClick={onToggleCollapse}
              className="p-1 text-gray-500 hover:bg-gray-200 rounded"
            >
              <ChevronDown className="w-4 h-4" />
            </button>
          )}
        </div>
      </div>

      {/* Session Actions */}
      <div className="p-4 space-y-2">
        <button
          onClick={onNewSession}
          className="w-full flex items-center justify-center space-x-2 btn-primary"
        >
          <Plus className="w-4 h-4" />
          <span>New Session</span>
        </button>
        {session && (
          <button
            onClick={onClearHistory}
            className="w-full flex items-center justify-center space-x-2 btn-secondary"
          >
            <Trash2 className="w-4 h-4" />
            <span>Clear History</span>
          </button>
        )}
      </div>

      {/* Session Info */}
      {session && (
        <div className="px-4 pb-4">
          <div className="bg-white rounded-lg border border-gray-200 p-3 space-y-2">
            <div className="flex items-center space-x-2 text-sm text-gray-600">
              <MessageSquare className="w-4 h-4" />
              <span>{session.turnCount} messages</span>
            </div>
            <div className="flex items-center space-x-2 text-sm text-gray-600">
              <Clock className="w-4 h-4" />
              <span>
                Started{' '}
                {new Date(session.createdAt).toLocaleTimeString([], {
                  hour: '2-digit',
                  minute: '2-digit',
                })}
              </span>
            </div>
            {session.drugMentions.length > 0 && (
              <div className="flex flex-wrap gap-1 pt-1">
                {session.drugMentions.slice(0, 5).map((drug, i) => (
                  <span
                    key={i}
                    className="px-2 py-0.5 bg-primary-100 text-primary-700 rounded-full text-xs"
                  >
                    {drug}
                  </span>
                ))}
                {session.drugMentions.length > 5 && (
                  <span className="px-2 py-0.5 bg-gray-100 text-gray-600 rounded-full text-xs">
                    +{session.drugMentions.length - 5}
                  </span>
                )}
              </div>
            )}
          </div>
        </div>
      )}

      {/* Example Queries */}
      <div className="flex-1 overflow-y-auto scrollbar-thin">
        <div className="px-4 pb-2">
          <div className="flex items-center space-x-2 text-sm font-medium text-gray-700 mb-2">
            <Lightbulb className="w-4 h-4" />
            <span>Example Queries</span>
          </div>
        </div>

        <div className="px-2 space-y-1">
          {Object.entries(examples).map(([category, queries]) => (
            <div key={category}>
              <button
                onClick={() =>
                  setExpandedCategory(
                    expandedCategory === category ? null : category
                  )
                }
                className="w-full flex items-center justify-between px-2 py-2 text-sm text-gray-600 hover:bg-gray-100 rounded-lg transition-colors"
              >
                <div className="flex items-center space-x-2">
                  {categoryIcons[category]}
                  <span>{categoryLabels[category] || category}</span>
                </div>
                <ChevronDown
                  className={`w-4 h-4 transition-transform ${
                    expandedCategory === category ? 'rotate-180' : ''
                  }`}
                />
              </button>

              {expandedCategory === category && (
                <div className="ml-4 space-y-1 py-1">
                  {queries.map((query, index) => (
                    <button
                      key={index}
                      onClick={() => onExampleClick(query)}
                      className="w-full text-left px-3 py-2 text-sm text-gray-600 hover:bg-white hover:shadow-sm rounded-lg transition-all"
                    >
                      {query}
                    </button>
                  ))}
                </div>
              )}
            </div>
          ))}
        </div>
      </div>

      {/* Disclaimer */}
      <div className="p-4 border-t border-gray-200">
        <div className="disclaimer text-xs">
          <strong>Medical Disclaimer:</strong> This tool provides information
          only. Always consult a healthcare provider for medical advice.
        </div>
      </div>
    </aside>
  );
};
