/**
 * Application header component
 */

import React from 'react';
import { Activity, Settings, HelpCircle } from 'lucide-react';

interface HeaderProps {
  isConnected: boolean;
  isHealthy: boolean;
  onSettingsClick?: () => void;
  onHelpClick?: () => void;
}

export const Header: React.FC<HeaderProps> = ({
  isConnected,
  isHealthy,
  onSettingsClick,
  onHelpClick,
}) => {
  return (
    <header className="bg-white border-b border-gray-200 px-4 py-3">
      <div className="max-w-6xl mx-auto flex items-center justify-between">
        {/* Logo and Title */}
        <div className="flex items-center space-x-3">
          <div className="w-10 h-10 bg-medical rounded-lg flex items-center justify-center">
            <svg
              className="w-6 h-6 text-white"
              viewBox="0 0 24 24"
              fill="none"
              stroke="currentColor"
              strokeWidth="2"
            >
              <path d="M12 4v16M4 12h16" strokeLinecap="round" />
            </svg>
          </div>
          <div>
            <h1 className="text-xl font-semibold text-gray-900">
              Medical Intelligence
            </h1>
            <p className="text-xs text-gray-500">
              AI-Powered Medical Information Assistant
            </p>
          </div>
        </div>

        {/* Status and Actions */}
        <div className="flex items-center space-x-4">
          {/* Connection Status */}
          <div className="flex items-center space-x-2">
            <Activity
              className={`w-4 h-4 ${
                isConnected && isHealthy
                  ? 'text-success'
                  : isConnected
                  ? 'text-warning'
                  : 'text-danger'
              }`}
            />
            <span className="text-sm text-gray-600">
              {isConnected && isHealthy
                ? 'Connected'
                : isConnected
                ? 'Degraded'
                : 'Disconnected'}
            </span>
          </div>

          {/* Action Buttons */}
          <div className="flex items-center space-x-2">
            <button
              onClick={onHelpClick}
              className="p-2 text-gray-500 hover:text-gray-700 hover:bg-gray-100 rounded-lg transition-colors"
              aria-label="Help"
            >
              <HelpCircle className="w-5 h-5" />
            </button>
            <button
              onClick={onSettingsClick}
              className="p-2 text-gray-500 hover:text-gray-700 hover:bg-gray-100 rounded-lg transition-colors"
              aria-label="Settings"
            >
              <Settings className="w-5 h-5" />
            </button>
          </div>
        </div>
      </div>
    </header>
  );
};
