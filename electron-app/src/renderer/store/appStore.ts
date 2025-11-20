import { create } from 'zustand';
import { AppConfig, SystemInfo, BackendLog } from '@shared/types';

interface AppState {
  // Config
  config: AppConfig;
  setConfig: (config: Partial<AppConfig>) => void;

  // System info
  systemInfo: SystemInfo | null;
  setSystemInfo: (info: SystemInfo) => void;

  // Backend
  backendUrl: string;
  backendLogs: BackendLog[];
  addBackendLog: (log: BackendLog) => void;

  // UI state
  sidebarCollapsed: boolean;
  toggleSidebar: () => void;

  // Initialization
  initializeApp: () => Promise<void>;
}

export const useAppStore = create<AppState>((set, get) => ({
  // Initial config
  config: {
    theme: 'dark',
    language: 'en',
    backend_url: 'http://localhost:8000',
    auto_start_backend: true,
    gpu_device: 'cuda:0',
    default_model: '',
  },

  setConfig: (config) =>
    set((state) => ({
      config: { ...state.config, ...config },
    })),

  // System info
  systemInfo: null,
  setSystemInfo: (info) => set({ systemInfo: info }),

  // Backend
  backendUrl: 'http://localhost:8000',
  backendLogs: [],
  addBackendLog: (log) =>
    set((state) => ({
      backendLogs: [...state.backendLogs.slice(-99), log], // Keep last 100 logs
    })),

  // UI
  sidebarCollapsed: false,
  toggleSidebar: () =>
    set((state) => ({
      sidebarCollapsed: !state.sidebarCollapsed,
    })),

  // Initialization
  initializeApp: async () => {
    try {
      // Get backend URL from Electron
      const backendUrl = await window.electronAPI.getBackendUrl();
      set({ backendUrl });

      // Listen to backend logs
      window.electronAPI.onBackendLog((data) => {
        get().addBackendLog({
          level: data.level as any,
          message: data.message,
          timestamp: new Date().toISOString(),
        });
      });

      // Fetch system info
      // This would call the backend API once it's running
      // For now, we'll set it to null
    } catch (error) {
      console.error('Failed to initialize app:', error);
    }
  },
}));
