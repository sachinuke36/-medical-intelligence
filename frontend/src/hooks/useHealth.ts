/**
 * Custom hook for health status monitoring
 */

import { useState, useEffect, useCallback } from 'react';
import type { HealthResponse } from '../types';
import { checkHealth } from '../services/api';

interface UseHealthOptions {
  pollInterval?: number;
  enabled?: boolean;
}

interface UseHealthReturn {
  health: HealthResponse | null;
  isHealthy: boolean;
  isLoading: boolean;
  error: string | null;
  refetch: () => Promise<void>;
}

export function useHealth(options: UseHealthOptions = {}): UseHealthReturn {
  const { pollInterval = 30000, enabled = true } = options;

  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const fetchHealth = useCallback(async () => {
    if (!enabled) return;

    setIsLoading(true);
    setError(null);

    try {
      const response = await checkHealth();
      setHealth(response);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Health check failed');
    } finally {
      setIsLoading(false);
    }
  }, [enabled]);

  // Initial fetch and polling
  useEffect(() => {
    fetchHealth();

    if (pollInterval > 0 && enabled) {
      const interval = setInterval(fetchHealth, pollInterval);
      return () => clearInterval(interval);
    }
  }, [fetchHealth, pollInterval, enabled]);

  const isHealthy = health?.status === 'healthy';

  return {
    health,
    isHealthy,
    isLoading,
    error,
    refetch: fetchHealth,
  };
}
