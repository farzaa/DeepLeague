import { contextBridge, ipcRenderer } from 'electron';

// Expose protected methods that allow the renderer process to use
// the ipcRenderer without exposing the entire object
contextBridge.exposeInMainWorld('electronAPI', {
  // File system operations
  selectDirectory: () => ipcRenderer.invoke('select-directory'),
  selectFile: (filters?: { name: string; extensions: string[] }[]) =>
    ipcRenderer.invoke('select-file', filters),
  selectFiles: (filters?: { name: string; extensions: string[] }[]) =>
    ipcRenderer.invoke('select-files', filters),

  // App info
  getAppPath: () => ipcRenderer.invoke('get-app-path'),
  getBackendUrl: () => ipcRenderer.invoke('get-backend-url'),

  // Backend logs
  onBackendLog: (callback: (data: { level: string; message: string }) => void) => {
    ipcRenderer.on('backend-log', (_, data) => callback(data));
  },

  // Remove listeners
  removeAllListeners: (channel: string) => {
    ipcRenderer.removeAllListeners(channel);
  },
});

// Type definitions for TypeScript
export interface ElectronAPI {
  selectDirectory: () => Promise<string>;
  selectFile: (filters?: { name: string; extensions: string[] }[]) => Promise<string>;
  selectFiles: (filters?: { name: string; extensions: string[] }[]) => Promise<string[]>;
  getAppPath: () => Promise<string>;
  getBackendUrl: () => Promise<string>;
  onBackendLog: (callback: (data: { level: string; message: string }) => void) => void;
  removeAllListeners: (channel: string) => void;
}

declare global {
  interface Window {
    electronAPI: ElectronAPI;
  }
}
