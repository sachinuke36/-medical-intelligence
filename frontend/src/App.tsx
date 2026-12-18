/**
 * Main application component
 */

import React, { useState, useCallback, useEffect } from 'react';
import { Header, Sidebar, ChatContainer, HelpModal } from './components';
import { useChat, useHealth } from './hooks';
import { submitFeedback } from './services/api';

const HELP_DISMISSED_KEY = 'medical-intelligence-help-dismissed';

const App: React.FC = () => {
  // Show help modal on first visit only
  const [showHelp, setShowHelp] = useState(() => {
    return !localStorage.getItem(HELP_DISMISSED_KEY);
  });

  // Handle dismissing the help modal
  const handleCloseHelp = useCallback(() => {
    localStorage.setItem(HELP_DISMISSED_KEY, 'true');
    setShowHelp(false);
  }, []);
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);

  const { health, isHealthy } = useHealth({ pollInterval: 30000 });

  const {
    messages,
    session,
    isLoading,
    isConnected,
    error,
    processingStatus,
    sendMessage,
    startNewSession,
    clearHistory,
  } = useChat({
    useStreaming: false,  // Use REST API (WebSocket has issues)
    useStatusStream: true,  // Enable status streaming
    onError: (err) => console.error('Chat error:', err),
  });

  // Handle feedback submission
  const handleFeedback = useCallback(async (messageId: string, helpful: boolean) => {
    try {
      await submitFeedback({
        query_id: messageId,
        helpful,
      });
    } catch (err) {
      console.error('Failed to submit feedback:', err);
    }
  }, []);

  // Handle example query click
  const handleExampleClick = useCallback(
    (example: string) => {
      sendMessage(example);
    },
    [sendMessage]
  );

  return (
    <div className="h-screen flex flex-col bg-gray-50">
      {/* Header */}
      <Header
        isConnected={isConnected}
        isHealthy={isHealthy}
        onHelpClick={() => setShowHelp(true)}
      />

      {/* Error Banner */}
      {error && (
        <div className="bg-danger-light border-b border-danger px-4 py-2 text-danger-dark text-sm">
          {error}
        </div>
      )}

      {/* Main Content */}
      <div className="flex-1 flex overflow-hidden">
        {/* Sidebar */}
        <Sidebar
          session={session}
          onNewSession={startNewSession}
          onClearHistory={clearHistory}
          onExampleClick={handleExampleClick}
          isCollapsed={sidebarCollapsed}
          onToggleCollapse={() => setSidebarCollapsed(!sidebarCollapsed)}
        />

        {/* Chat Area */}
        <main className="flex-1 flex flex-col overflow-hidden bg-white">
          <ChatContainer
            messages={messages}
            isLoading={isLoading}
            processingStatus={processingStatus}
            onSendMessage={sendMessage}
            onFeedback={handleFeedback}
            onExampleClick={handleExampleClick}
          />
        </main>
      </div>

      {/* Help Modal */}
      <HelpModal isOpen={showHelp} onClose={handleCloseHelp} />
    </div>
  );
};

export default App;
