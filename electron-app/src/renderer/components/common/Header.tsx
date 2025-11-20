import { Bell, Wifi, WifiOff } from 'lucide-react';
import { useAppStore } from '@renderer/store/appStore';

export default function Header() {
  const { systemInfo } = useAppStore();
  const backendOnline = systemInfo?.backend_status === 'online';

  return (
    <header className="h-16 border-b border-border bg-card/50 backdrop-blur-xl flex items-center justify-between px-6">
      <div className="flex items-center space-x-4">
        <h1 className="text-xl font-semibold">DeepLeague 2025</h1>
      </div>

      <div className="flex items-center space-x-4">
        {/* Backend Status */}
        <div className="flex items-center space-x-2 px-3 py-1.5 rounded-full bg-secondary">
          {backendOnline ? (
            <>
              <Wifi className="w-4 h-4 text-green-500" />
              <span className="text-sm text-green-500">Backend Online</span>
            </>
          ) : (
            <>
              <WifiOff className="w-4 h-4 text-red-500" />
              <span className="text-sm text-red-500">Backend Offline</span>
            </>
          )}
        </div>

        {/* GPU Info */}
        {systemInfo?.gpu_available && (
          <div className="px-3 py-1.5 rounded-full bg-secondary text-sm">
            <span className="text-muted-foreground">GPU:</span>{' '}
            <span className="text-foreground">{systemInfo.gpu_name || 'Available'}</span>
          </div>
        )}

        {/* Notifications */}
        <button className="p-2 hover:bg-secondary rounded-lg transition-colors relative">
          <Bell className="w-5 h-5" />
          <span className="absolute top-1 right-1 w-2 h-2 bg-primary rounded-full" />
        </button>
      </div>
    </header>
  );
}
